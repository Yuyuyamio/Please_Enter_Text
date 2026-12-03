"""Test support-aware carrier scores, bear-vs-rest rescue and V6 shift behavior."""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split

from optimize_round1_v5 import predict as v5_predict, write_json
from optimize_round1_v6 import CUTOFF, EVIDENCE, SEEDS, changes, describe
from round4_shift import bearing_diagnostics, rpm_tail_thresholds
from round8_cyclic import extract_supported_cyclic


BASE, MASKED, RESCUE = "v6_045", "supported_cyclic", "one_vs_rest_rescue"
METHODS = (BASE, MASKED, RESCUE)
FAULT, HEALTHY = "bearing_fault", "healthy"
HEALTHY_CALIBRATION_RATE = 0.01


def spectral(split, source, machines, bearings):
    waveforms = np.load(source / f"{split}_vibration.npy", mmap_mode="r", allow_pickle=False)
    matrix, support = extract_supported_cyclic(waveforms, machines, bearings)
    if not matrix.index.equals(machines.index) or not support.index.equals(machines.index):
        raise ValueError("Spectral features are misaligned.")
    return matrix, support


def candidates(train, valid, cols_train, cols_eval, y, v3, old):
    _, trace = v5_predict(train, valid, cols_train, cols_eval, y, v3, old)
    v6 = policy(trace, valid[0][2], "original_bearing_blend")
    alternative = policy(trace, valid[0][2], "enhanced_bearing_blend")
    override, calibration = rescue_model(train[0], valid[0], y, v6)
    rescued_inside = override & trace["bearing_route"].to_numpy()
    return {
        BASE: v6, MASKED: alternative, RESCUE: np.where(override, FAULT, v6),
    }, {
        "override": override, "routed": rescued_inside, "calibration": calibration,
    }


def policy(trace, machines, score_column):
    area = (machines["sensor_mount"].eq("motor_base") & trace["bearing_route"]).to_numpy()
    changed = np.where(trace[score_column].to_numpy() > CUTOFF, FAULT, HEALTHY)
    return np.where(area, changed, trace["v3_both"].to_numpy())


def rescue_model(outer_train, outer_eval, y, original):
    X, _, train_meta, _, _ = outer_train
    evaluation, _, eval_meta, _, _ = outer_eval
    if not X.index.equals(y.index) or not evaluation.columns.equals(X.columns):
        raise ValueError("Rescue classifier input mismatch.")
    # Use an independent subdivision of the outer training fold for threshold fitting.
    strata = y.astype(str) + "|" + train_meta["sensor_mount"].astype(str)
    fit, calibration = train_test_split(np.arange(len(y)), test_size=.2, random_state=8321, stratify=strata)
    binary = y.eq(FAULT).astype(int).to_numpy()
    model = HistGradientBoostingClassifier(
        max_iter=240, learning_rate=.05, max_leaf_nodes=23, min_samples_leaf=20,
        l2_regularization=.5, class_weight="balanced", random_state=0,
    )
    groups = train_meta.iloc[calibration]
    healthy_rows = calibration[(y.iloc[calibration].eq(HEALTHY) & groups["sensor_mount"].eq("motor_base")).to_numpy()]
    if len(healthy_rows) < 99:
        return np.zeros(len(evaluation), dtype=bool), {
            "calibration_healthy": len(healthy_rows), "threshold": None, "above_threshold": 0,
        }
    model.fit(X.iloc[fit], binary[fit])
    observed = np.sort(model.predict_proba(X.iloc[healthy_rows])[:, 1])
    order = int(np.ceil((len(observed) + 1) * (1 - HEALTHY_CALIBRATION_RATE)))
    threshold = float(observed[order - 1]) if order <= len(observed) else 1.0
    scope = eval_meta["sensor_mount"].eq("motor_base").to_numpy() & (original == HEALTHY)
    eligible = np.zeros(len(evaluation), dtype=bool)
    if scope.any():
        eligible[scope] = model.predict_proba(evaluation.loc[scope])[:, 1] > threshold
    return eligible, {
        "calibration_healthy": len(observed), "threshold": threshold,
        "above_threshold": int((observed > threshold).sum()),
    }


def geometry_report(matrix, support, machines, output):
    high = support["cyc8_900_1024_supported_geometry"]
    unavailable = high.eq(0)
    if not matrix["cyc8_900_1024_observed"].isna().equals(unavailable):
        raise ValueError("Unavailable high-band measurements must be NaN.")
    rows = machines.loc[unavailable]
    write_json(output / "round8_support.json", {
        "training_rows": len(machines),
        "unavailable_high_band": int(unavailable.sum()),
        "available_high_band": int((~unavailable).sum()),
        "upper_band_rows_by_supported_geometries": {
            str(k): int(v) for k, v in high.value_counts().sort_index().items()
        },
        "unavailable_by_type": {str(k): int(v) for k, v in rows["machine_type"].value_counts().items()},
        "unavailable_by_mount": {str(k): int(v) for k, v in rows["sensor_mount"].value_counts().items()},
        "unavailable_by_label": {str(k): int(v) for k, v in rows["label"].value_counts().items()},
        "variant": "Require at least eight usable sideband pairs per trial and two usable control windows for contrast.",
        "scoring": "Masked measurements are NaN; support counts are diagnostic, not included as numeric model inputs.",
    })


def read_matrix(cache, machines):
    with np.load(cache, allow_pickle=False) as saved:
        if not np.array_equal(saved["ids"], machines["id"].to_numpy()):
            raise ValueError("Cached supplemental features have a different row order.")
        return pd.DataFrame(saved["values"], columns=saved["columns"], index=machines.index)


def run_folds(data, spectral_columns, y, seed, v3, old, source):
    features, _, machines, _, _ = data[0]
    split = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    all_pred = {name: np.full(len(y), "", dtype=object) for name in METHODS}
    all_metrics = {name: [] for name in METHODS}
    outside, inside, controls = np.zeros(len(y), dtype=bool), np.zeros(len(y), dtype=bool), []
    for fold, (fit, hold) in enumerate(split.split(machines, y), start=1):
        print(f"V8 seed {seed} fold {fold}/5", flush=True)
        predictions, audit = candidates(
            v3.restrict(data, fit, old), v3.restrict(data, hold, old),
            spectral_columns.iloc[fit], spectral_columns.iloc[hold], y.iloc[fit], v3, old,
        )
        outside[hold] = audit["override"] & ~audit["routed"]
        inside[hold] = audit["routed"]
        controls.append(audit["calibration"])
        for name, values in predictions.items():
            all_pred[name][hold] = values
            all_metrics[name].append(old.score_predictions(y.iloc[hold], values, machines.iloc[hold])["macro_f1"])
        print(" | ".join(f"{name}: {values[-1]:.8f}" for name, values in all_metrics.items()), flush=True)

    published = json.loads((source / "round1_v6_results.json").read_text(encoding="utf-8"))["fresh_cv"]
    reference = next(result["models"]["threshold_045"]["fold_macro_f1"] for result in published if result["seed"] == seed)
    if not np.allclose(all_metrics[BASE], reference, rtol=0, atol=1e-8):
        raise ValueError("The source V6 model did not reproduce its prior folds.")
    result = {}
    for name in METHODS:
        if not np.isin(all_pred[name], old.LABELS).all():
            raise ValueError("Incomplete V8 OOF predictions.")
        metrics = describe(y, machines, features[EVIDENCE], all_pred[name], all_metrics[BASE], all_metrics[name])
        metrics["gain_vs_v6"] = metrics.pop("gain_vs_v3")
        metrics["changes_from_v6"] = changes(y, all_pred[BASE], all_pred[name])
        result[name] = metrics
    write_json(source / f"round8_seed_{seed}.json", {
        "seed": seed, "models": result, "rescue_calibration_folds": controls,
        "rescue_inside_original_route_by_label": {str(k): int(v) for k, v in y.loc[inside].value_counts().items()},
        "rescue_outside_original_route_by_label": {str(k): int(v) for k, v in y.loc[outside].value_counts().items()},
    })


def score_case(labels, prediction, machines, old):
    score = old.score_predictions(labels, prediction, machines)
    bearing = bearing_diagnostics(labels, prediction, machines)
    return {
        "macro_f1": score["macro_f1"], "per_label_f1": score["per_label_f1"],
        "bearing": bearing, "healthy_as_misalignment": score["confusion_matrix"][0][2],
    }


def stress(data, y, v3, old, source):
    machines = data[0][2]
    is_comp = machines["machine_type"].eq("compressor").to_numpy()
    is_motor = machines["sensor_mount"].eq("motor_base").to_numpy()
    rpm = machines["rpm"].to_numpy()
    noncomp_upper = rpm[~is_comp].max()
    high = is_comp & (rpm > noncomp_upper)
    highest = is_comp & (rpm >= rpm_tail_thresholds(machines)["compressor"]["high_inclusive"])
    controls = {
        "entire_motor_base": is_motor, "entire_compressor": is_comp,
        "compressor_above_2988": high, "compressor_within_type_top_20pct": highest,
    }
    expected = {
        "entire_motor_base": 0.9435743566179744, "entire_compressor": 0.9352735539325184,
        "compressor_above_2988": 0.9498583152917071,
    }
    result = {}
    for name, mask in controls.items():
        fit, hold = np.flatnonzero(~mask), np.flatnonzero(mask)
        pred_table = machines.iloc[hold]
        print(f"V6 held group {name}: {len(fit)} train, {len(hold)} validation.", flush=True)
        _, trace = v5_predict(
            v3.restrict(data, fit, old), v3.restrict(data, hold, old),
            pd.DataFrame(index=machines.iloc[fit].index), pd.DataFrame(index=pred_table.index),
            y.iloc[fit], v3, old,
        )
        predicted = {"v3": trace["v3_both"].to_numpy(), "v6": policy(trace, pred_table, "original_bearing_blend")}
        values = {model: score_case(y.iloc[hold], p, pred_table, old) for model, p in predicted.items()}
        if name in expected and not np.isclose(values["v3"]["macro_f1"], expected[name], rtol=0, atol=1e-8):
            raise ValueError(f"V3 reference model failed to reproduce {name}.")
        row = {
            "training_rows": len(fit), "held_rows": len(hold),
            "training_rpm_max": int(rpm[fit].max()),
            "held_rpm": [int(rpm[hold].min()), int(rpm[hold].max())],
            "training_compressors": int(is_comp[fit].sum()),
            "training_motor_base": int(is_motor[fit].sum()),
            "changed_v6_vs_v3": changes(y.iloc[hold], predicted["v3"], predicted["v6"]),
            "models": values,
        }
        if name == "entire_compressor":
            segments = {
                "same_rpm_occurs_in_training": np.isin(rpm[hold], rpm[fit]),
                "above_training_rpm_max": rpm[hold] > noncomp_upper,
            }
            row["segments"] = {
                key: {"held_rows": int(use.sum()), "models": {
                    model: score_case(y.iloc[hold[use]], pred[use], pred_table.iloc[np.flatnonzero(use)], old)
                    for model, pred in predicted.items()
                }}
                for key, use in segments.items()
            }
        result[name] = row
    write_json(source / "round8_group_stress.json", result)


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

    train, test, bearing_models, sample = old.read_inputs()
    y = train["label"]
    if args.stage == "features":
        matrix, support = spectral("train", source, train, bearing_models)
        geometry_report(matrix, support, train, source)
        with args.feature_cache.open("wb") as handle:
            np.savez(handle, ids=train["id"].to_numpy(dtype=str),
                     columns=matrix.columns.to_numpy(dtype=str), values=matrix.to_numpy())
        print("Masked spectral features and geometric audit completed.", flush=True)
        return

    if args.stage == "final":
        reports = [json.loads((source / f"round8_seed_{seed}.json").read_text(encoding="utf-8")) for seed in SEEDS]
        comparison = [entry["models"] for entry in reports]

        def improves(case, name):
            base, variant = case[BASE], case[name]
            return (
                variant["gain_vs_v6"] > 0
                and variant["weak_motor_base_misses"] < base["weak_motor_base_misses"]
                and variant["bearing"]["by_mount"]["motor_base"]["false_negatives"]
                < base["bearing"]["by_mount"]["motor_base"]["false_negatives"]
            )

        accepted = [name for name in METHODS[1:] if all(improves(case, name) for case in comparison)]
        selected = max(accepted, key=lambda name: np.mean([case[name]["gain_vs_v6"] for case in comparison])) if accepted else BASE
        submission_file = source / "submission_round1_v6.csv"
        if selected != BASE:
            train_data = v3.fit_inputs("train", train, bearing_models, old, source, args.cache_dir)
            test_data = v3.fit_inputs("test", test, bearing_models, old, source, args.cache_dir)
            test_features, _ = spectral("test", source, test, bearing_models)
            result, _ = candidates(train_data, test_data, read_matrix(args.feature_cache, train), test_features, y, v3, old)
            submission = pd.DataFrame({"id": test["id"], "label": result[selected]})
            old.validate_submission(submission, sample)
            submission_file = source / "submission_round1_v8.csv"
            temporary = submission_file.with_suffix(".tmp")
            submission.to_csv(temporary, index=False, lineterminator="\n")
            if not pd.read_csv(temporary, dtype=str).equals(submission):
                raise ValueError("Serialized rows differ.")
            temporary.replace(submission_file)
        old.validate_submission(pd.read_csv(submission_file, dtype=str), sample)
        write_json(source / "round1_v8_results.json", {
            "selected": selected, "submission": submission_file.name,
            "cv_requirement": "Both fold assignments must show improved Macro-F1 and fewer overall and weakest-subgroup motor-base bearing misses.",
            "v7_mask_audit": json.loads((source / "round8_support.json").read_text(encoding="utf-8")),
            "fold_comparison": reports,
            "direct_v6_shift": json.loads((source / "round8_group_stress.json").read_text(encoding="utf-8")),
        })
        print(f"Selected {selected}; verified {submission_file}", flush=True)
    else:
        data = v3.fit_inputs("train", train, bearing_models, old, source, args.cache_dir)
        if args.stage == "stress":
            stress(data, y, v3, old, source)
        else:
            run_folds(data, read_matrix(args.feature_cache, train), y, int(args.stage.removeprefix("seed")), v3, old, source)


if __name__ == "__main__":
    main()
