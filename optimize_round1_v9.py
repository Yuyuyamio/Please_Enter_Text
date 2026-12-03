"""Compare continuous motor-base bearing re-ranking with the V6 policy."""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

from optimize_round1_v5 import predict as v5_predict, write_json
from optimize_round1_v6 import CUTOFF, EVIDENCE, SEEDS, describe, changes
from optimize_round1_v8 import policy, score_case
from round4_shift import rpm_tail_thresholds


BASE, PHYSICAL, RAW = "v6_045", "continuous_physical", "continuous_transient"
WEIGHTS = (0.50, 0.75)
METHODS = (BASE, *(f"{method}_{int(100 * weight)}" for method in (PHYSICAL, RAW) for weight in WEIGHTS))
FAULT, HEALTHY = "bearing_fault", "healthy"


def add_transients(split, source, machines):
    from round9_transients import extract_transient_features

    waveforms = np.load(source / f"{split}_vibration.npy", mmap_mode="r", allow_pickle=False)
    features = extract_transient_features(waveforms, machines)
    if not features.index.equals(machines.index) or not features.columns.is_unique or not np.isfinite(features.to_numpy()).all():
        raise ValueError("Invalid transient feature rows.")
    print(f"{split}: {features.shape[1]} transient features on {len(features)} rows.", flush=True)
    return features


def load_features(cache, table):
    with np.load(cache, allow_pickle=False) as content:
        if not np.array_equal(content["ids"], table["id"].to_numpy()):
            raise ValueError("Transient rows do not match metadata IDs.")
        return pd.DataFrame(content["values"], columns=content["columns"], index=table.index)


def safe_logit(value):
    return logit(np.clip(value, 1e-6, 1 - 1e-6))


def fit_expert(train, valid, y, fit, control, bearing_prior):
    if not train.index.equals(y.index) or not train.columns.equals(valid.columns):
        raise ValueError("Binary expert rows or feature schema mismatch.")
    model = HistGradientBoostingClassifier(
        max_iter=240, learning_rate=.05, max_leaf_nodes=23, min_samples_leaf=20,
        l2_regularization=.5, random_state=0,
    )
    model.fit(train.iloc[fit], y.iloc[fit])
    calibration_scores = safe_logit(model.predict_proba(train.iloc[control])[:, 1]).reshape(-1, 1)
    calibrator = LogisticRegression(C=1.0, random_state=0)
    calibrator.fit(calibration_scores, y.iloc[control])
    held = safe_logit(model.predict_proba(valid)[:, 1]).reshape(-1, 1)
    probability = calibrator.predict_proba(held)[:, 1]
    # The existing multiclass model is class-balanced. Convert the calibrated
    # binary score from its calibration-fold prior to a five-class uniform prior.
    return expit(safe_logit(probability) + safe_logit(1 / 5) - safe_logit(bearing_prior))


def anchor_scores(trace, incumbent, labels, scope):
    probabilities = trace[[f"base_p_{label}" for label in labels]].to_numpy(copy=True)
    top = probabilities.argmax(axis=1)
    choice = pd.Categorical(incumbent, categories=labels).codes
    rows = np.arange(len(choice))
    probabilities[rows, top], probabilities[rows, choice] = (
        probabilities[rows, choice].copy(), probabilities[rows, top].copy()
    )
    routed = scope & trace["bearing_route"].to_numpy()
    b, h = labels.index(FAULT), labels.index(HEALTHY)
    mass = probabilities[routed, b] + probabilities[routed, h]
    fraction = expit(safe_logit(trace.loc[routed, "original_bearing_blend"].to_numpy()) - safe_logit(CUTOFF))
    probabilities[routed, b] = mass * fraction
    probabilities[routed, h] = mass * (1 - fraction)
    if (choice < 0).any() or not np.array_equal(np.asarray(labels)[probabilities.argmax(axis=1)], incumbent):
        raise ValueError("Anchored ranking does not reproduce the incumbent label.")
    return probabilities


def continuous_move(anchor, expert, scope, incumbent, labels, weight):
    bearing = labels.index(FAULT)
    initial = anchor[:, bearing]
    updated = expit((1 - weight) * safe_logit(initial) + weight * safe_logit(expert))
    redistributed = anchor * ((1 - updated) / (1 - initial))[:, None]
    redistributed[:, bearing] = updated
    winner = redistributed.argmax(axis=1)
    old_index = pd.Categorical(incumbent, categories=labels).codes
    strictly_wins = redistributed[np.arange(len(incumbent)), winner] > redistributed[np.arange(len(incumbent)), old_index]
    result = np.where(scope & strictly_wins, np.asarray(labels)[winner], incumbent)
    different = result != incumbent
    if np.any(different & (~scope | ((result != FAULT) & (incumbent != FAULT)))):
        raise ValueError("Re-ranking changed a protected class choice.")
    return result


def predictions(train, valid, added_train, added_valid, y, v3, old):
    train_features, _, train_meta, _, _ = train[0]
    eval_features, _, eval_meta, _, _ = valid[0]
    _, trace = v5_predict(
        train, valid, pd.DataFrame(index=y.index), pd.DataFrame(index=eval_meta.index),
        y, v3, old,
    )
    incumbent = policy(trace, eval_meta, "original_bearing_blend")
    scope = eval_meta["sensor_mount"].eq("motor_base").to_numpy()
    anchor = anchor_scores(trace, incumbent, old.LABELS, scope)
    split_groups = y.astype(str) + "|" + train_meta["sensor_mount"].astype(str)
    fit, control = train_test_split(np.arange(len(y)), test_size=.2, random_state=9311, stratify=split_groups)
    binary = y.eq(FAULT).astype(int)
    preferred = control[train_meta["sensor_mount"].iloc[control].eq("motor_base").to_numpy()]
    available = binary.iloc[preferred].value_counts()
    valid_preferred = len(available) == 2 and available.min() >= 20
    calibration = preferred if valid_preferred else control
    prior = float(binary.iloc[calibration].mean())
    physical = fit_expert(train_features, eval_features, binary, fit, calibration, prior)
    transient = fit_expert(
        pd.concat([train_features, added_train], axis=1), pd.concat([eval_features, added_valid], axis=1),
        binary, fit, calibration, prior,
    )
    scored = {BASE: incumbent}
    for method, evidence in ((PHYSICAL, physical), (RAW, transient)):
        for weight in WEIGHTS:
            scored[f"{method}_{int(100 * weight)}"] = continuous_move(
                anchor, evidence, scope, incumbent, old.LABELS, weight,
            )
    return scored, trace, {
        "fit_rows": len(fit), "calibration_rows": len(calibration),
        "calibration_scope": "motor_base" if valid_preferred else "all_available_mounts",
        "bearing_prior": prior,
    }


def transition_audit(y, incumbent, candidate, route):
    actual = y.to_numpy()
    flips = (candidate == FAULT) & (incumbent != FAULT)
    correct = flips & (actual == FAULT)
    values = {}
    for key, subset in (("original_route", route), ("outside_original_route", ~route)):
        selected = flips & subset
        values[key] = {
            "actual_bearing_rescued_from": {
                str(label): int(count) for label, count in pd.Series(incumbent[correct & subset]).value_counts().items()
            },
            "other_labels_added_as_bearing": {
                str(label): int(count) for label, count in pd.Series(actual[selected & (actual != FAULT)]).value_counts().items()
            },
        }
    return values


def evaluate(data, added, y, seed, v3, old, source):
    X, _, machines, _, _ = data[0]
    split = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    score = {name: [] for name in METHODS}
    out = {name: np.full(len(y), "", dtype=object) for name in METHODS}
    route = np.zeros(len(y), dtype=bool)
    controls = []
    for fold, (fit, held) in enumerate(split.split(machines, y), start=1):
        print(f"Re-ranking seed {seed} fold {fold}/5", flush=True)
        values, trace, audit = predictions(v3.restrict(data, fit, old), v3.restrict(data, held, old),
                                            added.iloc[fit], added.iloc[held], y.iloc[fit], v3, old)
        controls.append(audit)
        route[held] = trace["bearing_route"].to_numpy()
        for name, labels in values.items():
            out[name][held] = labels
            score[name].append(old.score_predictions(y.iloc[held], labels, machines.iloc[held])["macro_f1"])
        print(" | ".join(f"{name}: {values[-1]:.8f}" for name, values in score.items()), flush=True)

    prior = json.loads((source / "round1_v6_results.json").read_text(encoding="utf-8"))["fresh_cv"]
    historical = next(x["models"]["threshold_045"]["fold_macro_f1"] for x in prior if x["seed"] == seed)
    if not np.allclose(score[BASE], historical, rtol=0, atol=1e-8):
        raise ValueError("V6 did not reproduce its historical validation.")
    report = {}
    for name in METHODS:
        if not np.isin(out[name], old.LABELS).all():
            raise ValueError("Missing fold predictions.")
        metrics = describe(y, machines, X[EVIDENCE], out[name], score[BASE], score[name])
        metrics["gain_vs_v6"] = metrics.pop("gain_vs_v3")
        metrics["changes_from_v6"] = changes(y, out[BASE], out[name])
        metrics["new_bearing_labels_by_original_route"] = transition_audit(y, out[BASE], out[name], route)
        report[name] = metrics
    write_json(source / f"round9_seed_{seed}.json", {"seed": seed, "models": report, "calibration": controls})


def held_groups(data, added, y, v3, old, source):
    machines = data[0][2]
    motor = machines["sensor_mount"].eq("motor_base")
    compressor = machines["machine_type"].eq("compressor")
    high = rpm_tail_thresholds(machines)["compressor"]["high_inclusive"]
    groups = {
        "entire_motor_base": motor, "entire_compressor": compressor,
        "compressor_within_type_top_20pct": compressor & machines["rpm"].ge(high),
    }
    prior = json.loads((source / "round8_group_stress.json").read_text(encoding="utf-8"))
    result = {}
    for name, group in groups.items():
        fit, held = np.flatnonzero(~group.to_numpy()), np.flatnonzero(group.to_numpy())
        print(f"Re-ranking held group {name}: {len(held)} rows.", flush=True)
        values, trace, calibration = predictions(
            v3.restrict(data, fit, old), v3.restrict(data, held, old),
            added.iloc[fit], added.iloc[held], y.iloc[fit], v3, old,
        )
        evaluated = {}
        for model, labels in values.items():
            evaluated[model] = score_case(y.iloc[held], labels, machines.iloc[held], old)
            evaluated[model]["changes_from_v6"] = changes(y.iloc[held], values[BASE], labels)
        if not np.isclose(evaluated[BASE]["macro_f1"], prior[name]["models"]["v6"]["macro_f1"], rtol=0, atol=1e-8):
            raise ValueError(f"Source V6 held group failed to reproduce for {name}.")
        result[name] = {"held_rows": len(held), "training_rows": len(fit), "models": evaluated, "calibration": calibration}
    write_json(source / "round9_group_stress.json", result)


def main():
    source = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("features", "seed2043", "seed2057", "stress", "final"))
    parser.add_argument("--legacy-dir", type=Path, default=source)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--feature-cache", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.legacy_dir.resolve()))
    import optimize_round1_v3 as v3

    sys.path.insert(0, str(source))
    import optimize_round1 as old

    train, test, bearings, sample = old.read_inputs()
    y = train["label"]
    if args.stage == "features":
        matrix = add_transients("train", source, train)
        with args.feature_cache.open("wb") as stream:
            np.savez(stream, ids=train["id"].to_numpy(dtype=str),
                     values=matrix.to_numpy(), columns=matrix.columns.to_numpy(dtype=str))
        return

    if args.stage == "final":
        folds = [json.loads((source / f"round9_seed_{seed}.json").read_text(encoding="utf-8")) for seed in SEEDS]
        held = json.loads((source / "round9_group_stress.json").read_text(encoding="utf-8"))

        def missed(item, method):
            return item[method]["bearing"]["by_mount"]["motor_base"]["false_negatives"]

        def qualified(name):
            return all(
                row["models"][name]["gain_vs_v6"] > 0
                and row["models"][name]["weak_motor_base_misses"] < row["models"][BASE]["weak_motor_base_misses"]
                and missed(row["models"], name) < missed(row["models"], BASE)
                for row in folds
            ) and all(
                missed(held[group]["models"], name) <= missed(held[group]["models"], BASE)
                for group in ("entire_motor_base", "compressor_within_type_top_20pct")
            )

        eligible = [name for name in METHODS[1:] if qualified(name)]
        selected = max(eligible, key=lambda name: np.mean([row["models"][name]["gain_vs_v6"] for row in folds])) if eligible else BASE
        path = source / "submission_round1_v6.csv"
        if selected != BASE:
            data = v3.fit_inputs("train", train, bearings, old, source, args.cache_dir)
            test_data = v3.fit_inputs("test", test, bearings, old, source, args.cache_dir)
            result, _, _ = predictions(data, test_data, load_features(args.feature_cache, train),
                                        add_transients("test", source, test), y, v3, old)
            submission = pd.DataFrame({"id": test["id"], "label": result[selected]})
            old.validate_submission(submission, sample)
            path = source / "submission_round1_v9.csv"
            temp = path.with_suffix(".tmp")
            submission.to_csv(temp, index=False, lineterminator="\n")
            if not pd.read_csv(temp, dtype=str).equals(submission):
                raise ValueError("The saved output differs from the validated submission.")
            temp.replace(path)
        old.validate_submission(pd.read_csv(path, dtype=str), sample)
        write_json(source / "round1_v9_results.json", {
            "selected": selected, "submission": path.name, "expert_logit_weights": WEIGHTS,
            "selection": "Higher macro F1 and fewer total and weak motor-base misses in both CVs; no more motor-base misses in the two focus shift groups.",
            "fresh_fold_comparison": folds, "held_groups": held,
        })
        print(f"Selected {selected}; verified {path}.", flush=True)
        return
    data = v3.fit_inputs("train", train, bearings, old, source, args.cache_dir)
    features = load_features(args.feature_cache, train)
    if args.stage == "stress":
        held_groups(data, features, y, v3, old, source)
    else:
        evaluate(data, features, y, int(args.stage.removeprefix("seed")), v3, old, source)


if __name__ == "__main__":
    main()
