"""Validate motor-base cutoff and weak-bearing reweighting on new fold assignments."""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import StratifiedKFold
from round4_shift import bearing_diagnostics
from optimize_round1_v5 import write_json, predict as v5_predict


FAULT, HEALTHY = "bearing_fault", "healthy"
BASE = "v3_both"
MODELS = (BASE, "threshold_045", "weighted_050", "weighted_045")
SEEDS = (2043, 2057)
EVIDENCE = "env_strongest_fault_log_peak_over_floor"
CUTOFF = 0.45
WEAK_WEIGHT = 2.0


def weights_for_bearings(table, features, labels):
    """Emphasize the weakest positive motor-base rows and preserve total positive weight."""
    bearing = labels.eq(FAULT)
    positive_motor = bearing & table["sensor_mount"].eq("motor_base")
    evidence = features[EVIDENCE]
    if not evidence.index.equals(labels.index) or not labels.index.equals(table.index):
        raise ValueError("Bearing weight inputs are misaligned.")
    threshold = evidence.loc[positive_motor].quantile(0.25)
    weak = positive_motor & evidence.le(threshold)
    weights = pd.Series(1.0, index=labels.index)
    weights.loc[weak] = WEAK_WEIGHT
    weights.loc[bearing] /= weights.loc[bearing].mean()
    if not np.isclose(weights.loc[bearing].sum(), bearing.sum()) or not weights.loc[~bearing].eq(1).all():
        raise ValueError("Specialist reweighting must preserve class totals.")
    return weights, int(weak.sum())


def predict(train, valid, labels, v3, previous):
    train_v2 = train[0]
    valid_v2 = valid[0]
    weighting, weak_support = weights_for_bearings(train_v2[2], train_v2[0], labels)
    _, trace = v5_predict(
        train, valid, pd.DataFrame(index=labels.index), pd.DataFrame(index=valid_v2[2].index),
        labels, v3, previous, bearing_fit_weights=weighting,
    )
    base = trace[BASE].to_numpy()
    scope = (valid_v2[2]["sensor_mount"].eq("motor_base") & trace["bearing_route"]).to_numpy()
    original = trace["original_bearing_blend"].to_numpy()
    weighted = trace["enhanced_bearing_blend"].to_numpy()
    output = {BASE: base}
    for key, score, cutoff in (
        ("threshold_045", original, CUTOFF), ("weighted_050", weighted, 0.5),
        ("weighted_045", weighted, CUTOFF),
    ):
        output[key] = np.where(scope, np.where(score > cutoff, FAULT, HEALTHY), base)
        changed = output[key] != base
        if np.any(changed & (~scope | ~np.isin(base, (FAULT, HEALTHY)))):
            raise ValueError("Specialist variant altered a protected prediction.")
    return output, weak_support


def changes(actual, baseline, variant):
    a, b, c = np.asarray(actual), np.asarray(baseline), np.asarray(variant)
    to_bearing = (b != FAULT) & (c == FAULT)
    from_bearing = (b == FAULT) & (c != FAULT)
    return {
        "bearing_rescued": int((to_bearing & (a == FAULT)).sum()),
        "bearing_new_misses": int((from_bearing & (a == FAULT)).sum()),
        "false_alarms_added": int((to_bearing & (a != FAULT)).sum()),
        "false_alarms_removed": int((from_bearing & (a != FAULT)).sum()),
        "healthy_false_alarms_added": int((to_bearing & (a == HEALTHY)).sum()),
    }


def describe(y, machines, raw_evidence, predictions, baselines, scores):
    delta = np.asarray(scores) - np.asarray(baselines)
    bearing = bearing_diagnostics(y, predictions, machines)
    motor_positive = y.eq(FAULT) & machines["sensor_mount"].eq("motor_base")
    weakest = pd.qcut(raw_evidence.loc[motor_positive].rank(method="first"), 4, labels=False).eq(0)
    weak_scope = weakest.reindex(y.index, fill_value=False).to_numpy(dtype=bool)
    return {
        "fold_macro_f1": scores, "mean_macro_f1": float(np.mean(scores)),
        "gain_vs_v3": float(delta.mean()), "fold_wins": int(np.count_nonzero(delta > 0)),
        "bearing": bearing, "weak_motor_base_support": int(weak_scope.sum()),
        "weak_motor_base_misses": int(np.count_nonzero(weak_scope & (predictions != FAULT))),
    }


def fresh_folds(data, y, seed, v3, previous, output):
    frame, _, machines, _, _ = data[0]
    splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = {model: np.full(len(y), "", dtype=object) for model in MODELS}
    scores = {model: [] for model in MODELS}
    reweighted = []
    for fold, (fit, held) in enumerate(splits.split(machines, y), start=1):
        print(f"Fresh fold seed {seed}, fold {fold}/5", flush=True)
        predictions, support = predict(
            v3.restrict(data, fit, previous), v3.restrict(data, held, previous),
            y.iloc[fit], v3, previous,
        )
        reweighted.append(support)
        for model, estimated in predictions.items():
            oof[model][held] = estimated
            scores[model].append(previous.score_predictions(
                y.iloc[held], estimated, machines.iloc[held]
            )["macro_f1"])
        print(" | ".join(f"{model}: {values[-1]:.8f}" for model, values in scores.items()), flush=True)
    models = {}
    for model in MODELS:
        if not np.isin(oof[model], previous.LABELS).all():
            raise ValueError("Incomplete fresh OOF coverage.")
        models[model] = describe(y, machines, frame[EVIDENCE], oof[model], scores[BASE], scores[model])
        models[model]["changes_from_v3"] = changes(y, oof[BASE], oof[model])
        if models[model]["bearing"]["by_mount"]["bearing_housing"] != models[BASE]["bearing"]["by_mount"]["bearing_housing"]:
            raise ValueError("A motor-base-only variant changed housing performance.")
    write_json(output / f"round6_seed_{seed}.json", {
        "seed": seed, "reweighted_motor_base_positives_by_fold": reweighted, "models": models,
    })


def historical_threshold(source, machines, y, previous):
    trace = pd.read_csv(source / "round1_v5_oof_trace.csv")
    if not trace["id"].equals(machines["id"]) or not trace["true_label"].equals(y.rename("true_label")):
        raise ValueError("Historical confirmation trace does not align with training rows.")
    scope = (machines["sensor_mount"].eq("motor_base") & trace["bearing_route"]).to_numpy()
    base = trace[BASE].to_numpy()
    variant = np.where(scope, np.where(trace["original_bearing_blend"].gt(CUTOFF), FAULT, HEALTHY), base)
    scores = {}
    for label, predictions in ((BASE, base), ("threshold_045", variant)):
        scores[label] = [
            previous.score_predictions(y.loc[mask], predictions[mask], machines.loc[mask])["macro_f1"]
            for fold in range(1, 6) for mask in [trace["validation_fold"].eq(fold)]
        ]
    baseline = json.loads((source / "round1_v3_results.json").read_text(encoding="utf-8"))
    if not np.allclose(scores[BASE], baseline["confirmation"]["both_pairs"]["fold_macro_f1"], rtol=0, atol=1e-8):
        raise ValueError("Retrospective scorer does not reproduce historical V3.")
    outputs = {}
    for model, predictions in ((BASE, base), ("threshold_045", variant)):
        outputs[model] = describe(y, machines, trace["envelope_evidence"], predictions, scores[BASE], scores[model])
        outputs[model]["changes_from_v3"] = changes(y, base, predictions)
    return outputs


def compressor(data, y, v3, previous, source, output):
    machines = data[0][2]
    speeds = machines["rpm"].to_numpy()
    is_compressor = machines["machine_type"].eq("compressor").to_numpy()
    original = np.flatnonzero(~is_compressor)
    max_speed = int(speeds[original].max())
    low = np.flatnonzero(is_compressor & (speeds <= max_speed))
    held = np.flatnonzero(is_compressor & (speeds > max_speed))
    pump = machines["machine_type"].eq("pump").to_numpy()
    avoided_pump = []
    matched_comp = []
    for label, mount in machines.iloc[low].assign(target=y.iloc[low]).groupby(["target", "sensor_mount"]).groups:
        group = y.eq(label).to_numpy() & machines["sensor_mount"].eq(mount).to_numpy()
        c = low[group[low]]
        p = np.flatnonzero(pump & group)
        distances = np.abs(speeds[c, None] - speeds[p])
        c_index, p_index = linear_sum_assignment(np.square(distances))
        if len(c_index) != len(c):
            raise ValueError("Not enough comparable pump rows.")
        avoided_pump.extend(p[p_index])
        matched_comp.extend(c[c_index])
    removed, added = np.asarray(avoided_pump), np.asarray(matched_comp)
    metadata = list(zip(y.iloc[removed], machines["sensor_mount"].iloc[removed]))
    if metadata != list(zip(y.iloc[added], machines["sensor_mount"].iloc[added])):
        raise ValueError("Compressor replacement changed labels or mounts in matched pairs.")
    if len(removed) != len(set(removed)) or not np.array_equal(np.sort(added), low):
        raise ValueError("Compressor pairing overlapped or skipped rows.")
    train = np.sort(np.r_[np.setdiff1d(original, removed), added])
    if len(train) != len(original) or speeds[train].max() != max_speed or np.intersect1d(train, held).size:
        raise ValueError("Matched comparison changed size, RPM ceiling or holdout independence.")
    gap = np.abs(speeds[added] - speeds[removed])
    print(f"Compressor matched replacement: {len(removed)} swaps and {len(held)} held-out high-RPM rows.", flush=True)
    print(f"RPM absolute gap median {np.median(gap):.1f}, p90 {np.quantile(gap, 0.9):.1f}.", flush=True)
    estimated = v3.predict_candidates(
        v3.restrict(data, train, previous), v3.restrict(data, held, previous),
        y.iloc[train], previous, ("both_pairs",),
    )["both_pairs"]
    measured = previous.score_predictions(y.iloc[held], estimated, machines.iloc[held])
    review = json.loads((source / "round5_compressor.json").read_text(encoding="utf-8"))
    case = review["fixed_high_rpm_group"]
    if any(entry["samples"] != len(held) for entry in case.values()):
        raise ValueError("Reported and new matched experiments evaluate different-sized sets.")
    write_json(output / "round6_compressor.json", {
        "train_rows_equal_size": len(train), "held_out_high_rpm_rows": len(held), "max_train_rpm": max_speed,
        "replacement_pairs": len(removed),
        "matching": "Minimum total squared RPM difference within exact recorded label and sensor mount.",
        "matched_rpm_gap": {
            "exact": int(np.count_nonzero(gap == 0)), "median": float(np.median(gap)),
            "mean": float(gap.mean()), "p90": float(np.quantile(gap, 0.9)), "max": int(gap.max()),
        },
        "train_without_compressors": case["train_without_compressor"],
        "train_with_116_exact_matches": case["train_with_equal_size_matched_swap"],
        "train_with_518_approximate_matches": {
            "samples": len(held), "macro_f1": measured["macro_f1"],
            "healthy_f1": measured["per_label_f1"][HEALTHY],
            "healthy_as_misalignment": int((y.iloc[held].eq(HEALTHY).to_numpy() & (estimated == "misalignment")).sum()),
        },
        "train_with_518_added": case["train_with_all_in_range_compressors_added"],
    })


def main():
    source = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seed2043", "seed2057", "compressor", "final"))
    parser.add_argument("--legacy-dir", type=Path, default=source)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=source)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    sys.path.insert(0, str(args.legacy_dir.resolve()))
    import optimize_round1_v3 as v3

    sys.path.insert(0, str(source))
    import optimize_round1 as previous

    train, test, bearings, sample = previous.read_inputs()
    y = train["label"]
    if args.stage == "final":
        repetitions = [json.loads((output / f"round6_seed_{seed}.json").read_text(encoding="utf-8")) for seed in SEEDS]
        independent_cases = [result["models"] for result in repetitions]
        candidates = [
            model for model in MODELS[1:]
            if all(
                case[model]["gain_vs_v3"] > 0
                and case[model]["bearing"]["by_mount"]["motor_base"]["false_negatives"]
                < case[BASE]["bearing"]["by_mount"]["motor_base"]["false_negatives"]
                for case in independent_cases
            )
        ]
        selected = max(candidates, key=lambda model: np.mean([case[model]["gain_vs_v3"] for case in independent_cases])) if candidates else BASE
        if selected != BASE:
            data = v3.fit_inputs("train", train, bearings, previous, source, args.cache_dir)
            test_data = v3.fit_inputs("test", test, bearings, previous, source, args.cache_dir)
            estimated, _ = predict(data, test_data, y, v3, previous)
            path = output / "submission_round1_v6.csv"
            submission = pd.DataFrame({"id": test["id"], "label": estimated[selected]})
            previous.validate_submission(submission, sample)
            tmp = path.with_suffix(".tmp")
            submission.to_csv(tmp, index=False, lineterminator="\n")
            if not pd.read_csv(tmp, dtype=str).equals(submission):
                raise ValueError("CSV serialization changed predictions.")
            tmp.replace(path)
        else:
            path = source / "submission_round1_v3.csv"
        saved = pd.read_csv(path, dtype=str)
        previous.validate_submission(saved, sample)
        write_json(output / "round1_v6_results.json", {
            "selected": selected, "submission": path.name,
            "submission_label_counts": {label: int(saved["label"].eq(label).sum()) for label in previous.LABELS},
            "threshold": CUTOFF, "boost": WEAK_WEIGHT,
            "selection": "Candidate must improve Macro-F1 and reduce motor-base bearing misses on both fresh fold assignments.",
            "validation": "Both new fold assignments use the same supplied records and labels.",
            "historical_confirmation_replay": historical_threshold(source, train, y, previous),
            "fresh_cv": repetitions,
            "compressor": json.loads((output / "round6_compressor.json").read_text(encoding="utf-8")),
        })
        print(f"Selected {selected}; verified {path}.", flush=True)
        return
    data = v3.fit_inputs("train", train, bearings, previous, source, args.cache_dir)
    if args.stage == "compressor":
        compressor(data, y, v3, previous, source, output)
    else:
        fresh_folds(data, y, int(args.stage.removeprefix("seed")), v3, previous, output)


if __name__ == "__main__":
    main()
