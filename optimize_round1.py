"""Compare targeted refinements and verify any gain on a second fold assignment."""

import json
import time
from math import isclose

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, __version__ as xgboost_version

from round1_bearing_refinement import extract_bearing_refinement
from round1_rotor_refinement import extract_rotor_refinement
from run_round1 import (
    LABELS,
    MODEL_PARAMS,
    ROOT,
    SEED,
    make_reference_features,
    prepare_features,
    read_inputs,
    score_predictions,
    validate_submission,
)


INCUMBENT = "incumbent"
CONFIRMATION_SEED = 2026
XGB_PARAMS = {
    "n_estimators": 220,
    "learning_rate": 0.05,
    "max_depth": 4,
    "min_child_weight": 3,
    "subsample": 0.9,
    "colsample_bytree": 0.8,
    "reg_lambda": 4,
    "tree_method": "hist",
    "n_jobs": 4,
    "random_state": 0,
}
VARIANTS = {
    INCUMBENT: ("physical", "hist"),
    "operating_hist": ("operating", "hist"),
    "rotor_hist": ("rotor", "hist"),
    "bearing_hist": ("bearing", "hist"),
    "combined_hist": ("combined", "hist"),
    "combined_xgb": ("combined", "xgb"),
}
BLEND = "combined_blend"
ALL_MODELS = (*VARIANTS, BLEND)


def prepare_split(split, machines, bearings):
    base_sets, reference, _ = prepare_features(split, machines, bearings)
    waveforms = np.load(ROOT / f"{split}_vibration.npy", mmap_mode="r", allow_pickle=False)
    rotor = extract_rotor_refinement(waveforms, machines)
    bearing = extract_bearing_refinement(waveforms, machines, bearings)
    for refinement in (rotor, bearing):
        if not refinement.index.equals(machines.index) or not np.isfinite(refinement).all().all():
            raise ValueError(f"Missing or misaligned refinement features for {split}.")
    combined = pd.concat([base_sets["physical"], rotor, bearing], axis=1)
    if not combined.columns.is_unique:
        raise ValueError("Duplicate refinement feature names.")
    print(f"{split}: {rotor.shape[1]} rotor and {bearing.shape[1]} bearing refinement features.", flush=True)
    return combined, reference, machines, list(rotor), list(bearing)


def restrict(data, rows):
    features, reference, machines, rotor, bearing = data
    return features.iloc[rows], reference.iloc[rows], machines.iloc[rows], rotor, bearing


def model_matrix(data, offsets, columns):
    features = data[0]
    return pd.concat([features[columns], offsets], axis=1)


def operating_offset(train, valid, labels):
    """Measure the 1X peak above a healthy reference at continuous speed and load."""
    train_features, _, train_machines, _, _ = train
    valid_features, _, valid_machines, _, _ = valid
    variables = ["rpm", "load_pct"]
    x_train = np.log10(train_machines[variables].to_numpy() / [1800, 60])
    x_valid = np.log10(valid_machines[variables].to_numpy() / [1800, 60])
    train_peak = train_features["ord_1x_log_peak"].to_numpy()
    valid_peak = valid_features["ord_1x_log_peak"].to_numpy()
    train_type = train_machines["machine_type"].to_numpy()
    valid_type = valid_machines["machine_type"].to_numpy()
    healthy = labels.eq("healthy").to_numpy()

    def estimate(healthy_rows, eval_x, eval_types):
        expected = np.empty(len(eval_x))
        for machine_type in np.unique(eval_types):
            select = eval_types == machine_type
            rows = healthy_rows[train_type[healthy_rows] == machine_type]
            if len(rows) < 30:
                rows = healthy_rows
            model = HuberRegressor(max_iter=200)
            model.fit(x_train[rows], train_peak[rows])
            expected[select] = model.predict(eval_x[select])
        return expected

    cross_fitted = np.empty(len(labels))
    inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    for fit, held_out in inner.split(x_train, labels):
        cross_fitted[held_out] = estimate(fit[healthy[fit]], x_train[held_out], train_type[held_out])
    expected = estimate(np.flatnonzero(healthy), x_valid, valid_type)
    name = "ref_continuous_1x"
    return (
        pd.Series(train_peak - cross_fitted, index=train_machines.index, name=name),
        pd.Series(valid_peak - expected, index=valid_machines.index, name=name),
    )


def fit_probabilities(train, valid, labels, requested):
    features, train_reference, train_machines, rotor, bearing = train
    valid_features, valid_reference, valid_machines, _, _ = valid
    if not features.index.equals(labels.index) or not features.columns.equals(valid_features.columns):
        raise ValueError("Model inputs have inconsistent features or row alignment.")
    train_offsets, valid_offsets = make_reference_features(
        train_reference, valid_reference, train_machines, valid_machines, labels, healthy_only=False,
        random_state=SEED,
    )
    base = [column for column in features if column not in rotor and column not in bearing]
    groups = {
        "physical": base,
        "operating": base,
        "rotor": base + rotor,
        "bearing": base + bearing,
        "combined": base + rotor + bearing,
    }
    required = set(requested)
    if BLEND in required:
        required.update(("combined_hist", "combined_xgb"))
    if any(VARIANTS[name][0] in ("operating", "combined") for name in required if name in VARIANTS):
        continuous_train, continuous_valid = operating_offset(train, valid, labels)

    probabilities = {}
    for name, (group, family) in VARIANTS.items():
        if name not in required:
            continue
        start = time.perf_counter()
        X = model_matrix(train, train_offsets, groups[group])
        X_eval = model_matrix(valid, valid_offsets, groups[group])
        if group in ("operating", "combined"):
            X[continuous_train.name] = continuous_train
            X_eval[continuous_valid.name] = continuous_valid
        if family == "hist":
            model = HistGradientBoostingClassifier(**MODEL_PARAMS)
            model.fit(X, labels)
            label_positions = [list(model.classes_).index(label) for label in LABELS]
            probabilities[name] = model.predict_proba(X_eval)[:, label_positions]
        else:
            codes = pd.Categorical(labels, categories=LABELS).codes
            weights = compute_sample_weight("balanced", codes)
            model = XGBClassifier(**XGB_PARAMS)
            model.fit(X, codes, sample_weight=weights)
            if not np.array_equal(model.classes_, np.arange(len(LABELS))):
                raise ValueError("The XGBoost model class order differs from the label order.")
            probabilities[name] = model.predict_proba(X_eval)
        print(f"  {name} fit and predict: {time.perf_counter() - start:.1f}s", flush=True)
    if BLEND in required:
        probabilities[BLEND] = (probabilities["combined_hist"] + probabilities["combined_xgb"]) / 2
    for name, values in probabilities.items():
        if not np.isfinite(values).all() or not np.allclose(values.sum(axis=1), 1):
            raise ValueError(f"Invalid class probabilities from {name}.")
    return probabilities


def evaluate_folds(data, labels, candidates, seed):
    split = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = {name: [] for name in candidates}
    out_of_fold = {name: np.full(len(labels), "", dtype=object) for name in candidates}
    label_array = np.asarray(LABELS)
    for fold, (train_idx, valid_idx) in enumerate(split.split(data[2], labels), start=1):
        print(f"Seed {seed}, fold {fold}/5", flush=True)
        train, valid = restrict(data, train_idx), restrict(data, valid_idx)
        prob = fit_probabilities(train, valid, labels.iloc[train_idx], candidates)
        for name in candidates:
            predicted = label_array[prob[name].argmax(axis=1)]
            out_of_fold[name][valid_idx] = predicted
            metrics = score_predictions(labels.iloc[valid_idx], predicted, valid[2])
            scores[name].append(metrics["macro_f1"])
        print("  Macro-F1 " + " | ".join(f"{name} {scores[name][-1]:.6f}" for name in candidates), flush=True)

    reports = {}
    for name, fold_scores in scores.items():
        if not np.isin(out_of_fold[name], LABELS).all():
            raise ValueError(f"Missing out-of-fold prediction for {name}.")
        differences = np.asarray(fold_scores) - scores[INCUMBENT]
        reports[name] = {
            "fold_macro_f1": fold_scores,
            "mean_macro_f1": float(np.mean(fold_scores)),
            "std_macro_f1": float(np.std(fold_scores, ddof=1)),
            "mean_gain_vs_incumbent": float(differences.mean()),
            "folds_above_incumbent": int(np.count_nonzero(differences > 0)),
            "pooled": score_predictions(labels, out_of_fold[name], data[2]),
        }
    return reports


def write_submission(probabilities, machines, sample):
    pred = np.asarray(LABELS)[probabilities.argmax(axis=1)]
    submission = pd.DataFrame({"id": machines["id"], "label": pred})
    validate_submission(submission, sample)
    path = ROOT / "submission_round1_optimized.csv"
    temporary = path.with_suffix(".csv.tmp")
    submission.to_csv(temporary, index=False, lineterminator="\n")
    persisted = pd.read_csv(temporary, dtype={"id": str, "label": str})
    validate_submission(persisted, sample)
    if not persisted.equals(submission):
        raise ValueError("The saved optimized submission differs from the predictions.")
    temporary.replace(path)
    return path.name, {label: int(persisted["label"].eq(label).sum()) for label in LABELS}


def main():
    start = time.perf_counter()
    train, test, bearings, sample = read_inputs()
    data = prepare_split("train", train, bearings)
    labels = train["label"]
    development = evaluate_folds(data, labels, ALL_MODELS, SEED)
    earlier = json.loads((ROOT / "round1_results.json").read_text(encoding="utf-8"))
    expected = earlier["five_fold_validation"][earlier["selected_stage"]]["mean_macro_f1"]
    if not isclose(development[INCUMBENT]["mean_macro_f1"], expected, rel_tol=0, abs_tol=1e-8):
        raise ValueError("The incumbent did not reproduce the published five-fold score.")

    challenger = max(
        (candidate for candidate in ALL_MODELS if candidate != INCUMBENT),
        key=lambda name: development[name]["mean_macro_f1"],
    )
    print(f"Highest-scoring challenger: {challenger}. Confirming on a second fold assignment.", flush=True)
    confirmation = evaluate_folds(data, labels, (INCUMBENT, challenger), CONFIRMATION_SEED)
    gains = [report[challenger]["mean_gain_vs_incumbent"] for report in (development, confirmation)]
    selected = challenger if min(gains) > 0 else INCUMBENT

    if selected == INCUMBENT:
        path = "submission.csv"
        current = pd.read_csv(ROOT / path, dtype={"id": str, "label": str})
        validate_submission(current, sample)
        counts = {label: int(current["label"].eq(label).sum()) for label in LABELS}
    else:
        test_data = prepare_split("test", test, bearings)
        probs = fit_probabilities(data, test_data, labels, (selected,))[selected]
        path, counts = write_submission(probs, test, sample)

    report = {
        "labels": LABELS,
        "development_seed": SEED,
        "confirmation_seed": CONFIRMATION_SEED,
        "xgboost_version": xgboost_version,
        "xgboost_parameters": XGB_PARAMS,
        "development": development,
        "confirmation": confirmation,
        "challenger": challenger,
        "selected": selected,
        "submission": path,
        "submission_label_counts": counts,
        "elapsed_seconds": round(time.perf_counter() - start, 2),
    }
    (ROOT / "round1_optimization.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Selected {selected}. Verified {path}.", flush=True)


if __name__ == "__main__":
    main()
