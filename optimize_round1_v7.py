"""Audit alternative carrier bands and validate a bearing-only feature change."""

import argparse
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedKFold
from optimize_round1_v5 import predict as v5_predict, write_json
from optimize_round1_v6 import describe, changes, CUTOFF, EVIDENCE, SEEDS


BASE = "v6_045"
NEW = "cyclic_carriers"
FAULT, HEALTHY = "bearing_fault", "healthy"


def extract(split, source, machines, bearings):
    from round7_cyclic import extract_cyclic_features

    waves = np.load(source / f"{split}_vibration.npy", mmap_mode="r", allow_pickle=False)
    frame = extract_cyclic_features(waves, machines, bearings)
    if not frame.index.equals(machines.index) or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Carrier feature extraction returned invalid rows.")
    print(f"{split}: {frame.shape[1]} cycle features on {len(frame)} rows.", flush=True)
    return frame


def diagnostics(source, added, out):
    trace = pd.read_csv(source / "round1_v5_oof_trace.csv")
    machines = pd.read_csv(source / "train_machines.csv", dtype={"bearing_model": str})
    if not trace["id"].equals(machines["id"]):
        raise ValueError("Previous OOF rows do not match the training table.")
    motor = machines["sensor_mount"].eq("motor_base")
    pred = np.where(
        motor & trace["bearing_route"] & trace["original_bearing_blend"].gt(CUTOFF),
        FAULT, trace["v3_both"],
    )
    weak = trace["motor_base_bearing_evidence_quartile"].eq(1)
    missed = np.flatnonzero(weak & (pred != FAULT))
    detected = np.flatnonzero(weak & (pred == FAULT))
    healthy = motor & machines["label"].eq(HEALTHY)
    match_left, match_right = [], []
    for (kind, part), group in machines.iloc[missed].groupby(["machine_type", "bearing_model"]):
        m = group.index.to_numpy()
        h = np.flatnonzero(healthy & machines["machine_type"].eq(kind) & machines["bearing_model"].eq(part))
        kind_rpm = machines.loc[healthy & machines["machine_type"].eq(kind), "rpm"]
        iqr = max(float(kind_rpm.quantile(.75) - kind_rpm.quantile(.25)), 1.0)
        speed = np.abs(machines["rpm"].to_numpy()[m, None] - machines["rpm"].to_numpy()[h])
        load = np.abs(machines["load_pct"].to_numpy()[m, None] - machines["load_pct"].to_numpy()[h])
        row, col = linear_sum_assignment((speed / iqr) ** 2 + (load / 40.0) ** 2)
        if len(row) != len(m):
            raise ValueError("Insufficient matched healthy controls.")
        match_left.extend(m[row])
        match_right.extend(h[col])
    left, right = np.asarray(match_left), np.asarray(match_right)
    if len(set(right)) != len(missed) or not np.array_equal(np.sort(left), missed):
        raise ValueError("Healthy controls must be unique and cover all misses.")

    bands = [name for name in added if re.fullmatch(r"cyc_\d+_\d+_contrast", name)]
    if len(bands) != 5:
        raise ValueError(f"Unexpected diagnostic carrier columns: {bands}")
    fields = added[bands].to_numpy()
    flags = np.zeros((len(added), len(bands) + 1), dtype=bool)
    for fold in sorted(trace["validation_fold"].unique()):
        for kind in sorted(machines["machine_type"].unique()):
            machine = machines["machine_type"].eq(kind)
            learn = healthy & machine & trace["validation_fold"].ne(fold)
            held = motor & machine & trace["validation_fold"].eq(fold)
            control = fields[learn.to_numpy()]
            actual = fields[held.to_numpy()]
            flags[held.to_numpy(), :-1] = actual > np.quantile(control, .95, axis=0)
            median = np.median(control, axis=0)
            spread = np.maximum(np.quantile(control, .75, axis=0) - np.quantile(control, .25, axis=0), 1e-8)
            cutoff = np.quantile(((control - median) / spread).max(axis=1), .95)
            flags[held.to_numpy(), -1] = ((actual - median) / spread).max(axis=1) > cutoff

    summaries = {}
    for i, band in enumerate(bands):
        difference = fields[left, i] - fields[right, i]
        nonzero = np.count_nonzero(difference)
        wins = np.count_nonzero(difference > 0)
        p = binomtest(wins, nonzero).pvalue if nonzero else 1.0
        summaries[band] = {
            "missed_median": float(np.median(fields[missed, i])),
            "detected_weak_median": float(np.median(fields[detected, i])),
            "matched_healthy_median": float(np.median(fields[right, i])),
            "matched_miss_wins": int(wins), "non_tied_pairs": int(nonzero),
            "paired_sign_p_bonferroni": min(float(p) * len(bands), 1.0),
            "missed_above_healthy_p95": int(flags[missed, i].sum()),
            "matched_healthy_above_healthy_p95": int(flags[right, i].sum()),
        }
    speeds = abs(machines.loc[left, "rpm"].to_numpy() - machines.loc[right, "rpm"].to_numpy())
    loads = abs(machines.loc[left, "load_pct"].to_numpy() - machines.loc[right, "load_pct"].to_numpy())
    write_json(out / "round7_carrier_diagnostic.json", {
        "reference": "Historical confirmation OOF replay with v6 cutoff.",
        "weak_missed": len(missed), "weak_detected": len(detected), "matched_healthy": len(right),
        "median_match_rpm_gap": float(np.median(speeds)), "median_match_load_percentage_points": float(np.median(loads)),
        "carrier_bands": summaries,
        "any_carrier_with_joint_healthy_p95": {
            "missed": int(flags[missed, -1].sum()), "detected_weak": int(flags[detected, -1].sum()),
            "matched_healthy": int(flags[right, -1].sum()),
        },
        "threshold": "Separate by machine type. Estimate from recorded motor-base healthy rows outside each scored fold.",
    })


def outcomes(train, valid, train_extra, valid_extra, y, v3, previous):
    _, trace = v5_predict(train, valid, train_extra, valid_extra, y, v3, previous)
    motor_route = (valid[0][2]["sensor_mount"].eq("motor_base") & trace["bearing_route"]).to_numpy()
    original = trace["v3_both"].to_numpy()

    def apply(column):
        fault = trace[column].to_numpy() > CUTOFF
        return np.where(motor_route, np.where(fault, FAULT, HEALTHY), original)

    return {BASE: apply("original_bearing_blend"), NEW: apply("enhanced_bearing_blend")}


def folds(data, added, y, seed, v3, previous, source, out):
    fields, _, machines, _, _ = data[0]
    policies = (BASE, NEW)
    oof = {name: np.full(len(y), "", dtype=object) for name in policies}
    scores = {name: [] for name in policies}
    split = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for number, (fit, held) in enumerate(split.split(machines, y), start=1):
        print(f"Carrier ablation seed {seed} fold {number}/5", flush=True)
        result = outcomes(
            v3.restrict(data, fit, previous), v3.restrict(data, held, previous),
            added.iloc[fit], added.iloc[held], y.iloc[fit], v3, previous,
        )
        for name, values in result.items():
            oof[name][held] = values
            scores[name].append(previous.score_predictions(y.iloc[held], values, machines.iloc[held])["macro_f1"])
        print(" | ".join(f"{name}: {value[-1]:.8f}" for name, value in scores.items()), flush=True)

    prior = json.loads((source / "round1_v6_results.json").read_text(encoding="utf-8"))["fresh_cv"]
    historical = next(report["models"]["threshold_045"]["fold_macro_f1"] for report in prior if report["seed"] == seed)
    if not np.allclose(scores[BASE], historical, rtol=0, atol=1e-8):
        raise ValueError("Carrier ablation must reproduce the V6 fold scores.")
    summary = {}
    for name in policies:
        if not np.isin(oof[name], previous.LABELS).all():
            raise ValueError("Carrier ablation has incomplete OOF coverage.")
        summary[name] = describe(y, machines, fields[EVIDENCE], oof[name], scores[BASE], scores[name])
        summary[name]["gain_vs_v6"] = summary[name].pop("gain_vs_v3")
        summary[name]["changes_from_v6"] = changes(y, oof[BASE], oof[name])
    write_json(out / f"round7_seed_{seed}.json", {"seed": seed, "models": summary})


def read_features(cache, table):
    with np.load(cache, allow_pickle=False) as matrix:
        if not np.array_equal(matrix["ids"], table["id"].to_numpy()):
            raise ValueError("Carrier feature cache IDs do not match.")
        return pd.DataFrame(matrix["values"], columns=matrix["columns"], index=table.index)


def main():
    source = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("features", "seed2043", "seed2057", "factorial", "final"))
    parser.add_argument("--legacy-dir", type=Path, default=source)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--feature-cache", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.legacy_dir.resolve()))
    import optimize_round1_v3 as v3

    sys.path.insert(0, str(source))
    import optimize_round1 as previous

    train, test, bearings, sample = previous.read_inputs()
    y = train["label"]
    if args.stage == "features":
        matrix = extract("train", source, train, bearings)
        with args.feature_cache.open("wb") as stream:
            np.savez(stream, ids=train["id"].to_numpy(dtype=str),
                     values=matrix.to_numpy(), columns=matrix.columns.to_numpy(dtype=str))
        diagnostics(source, matrix, source)
    elif args.stage == "factorial":
        from round7_factorial import evaluate_factorial

        data = v3.fit_inputs("train", train, bearings, previous, source, args.cache_dir)
        write_json(source / "round7_factorial.json", evaluate_factorial(data, y, v3, previous))
    elif args.stage == "final":
        repetitions = [json.loads((source / f"round7_seed_{seed}.json").read_text(encoding="utf-8")) for seed in SEEDS]

        def improved(case):
            previous_score, candidate = (case["models"][name] for name in (BASE, NEW))
            return (
                candidate["gain_vs_v6"] > 0
                and candidate["weak_motor_base_misses"] < previous_score["weak_motor_base_misses"]
                and candidate["bearing"]["by_mount"]["motor_base"]["false_negatives"]
                < previous_score["bearing"]["by_mount"]["motor_base"]["false_negatives"]
            )

        selected = NEW if all(improved(case) for case in repetitions) else BASE
        path = source / "submission_round1_v6.csv"
        if selected == NEW:
            train_data = v3.fit_inputs("train", train, bearings, previous, source, args.cache_dir)
            test_data = v3.fit_inputs("test", test, bearings, previous, source, args.cache_dir)
            predicted = outcomes(train_data, test_data, read_features(args.feature_cache, train),
                                 extract("test", source, test, bearings), y, v3, previous)[NEW]
            submission = pd.DataFrame({"id": test["id"], "label": predicted})
            previous.validate_submission(submission, sample)
            path = source / "submission_round1_v7.csv"
            temporary = path.with_suffix(".tmp")
            submission.to_csv(temporary, index=False, lineterminator="\n")
            if not submission.equals(pd.read_csv(temporary, dtype=str)):
                raise ValueError("Saved predictions differ.")
            temporary.replace(path)
        previous.validate_submission(pd.read_csv(path, dtype=str), sample)
        write_json(source / "round1_v7_results.json", {
            "selected": selected, "submission": path.name,
            "selection": "Positive score gain and fewer total and weakest-quartile motor-base bearing misses on both splits.",
            "diagnostic": json.loads((source / "round7_carrier_diagnostic.json").read_text(encoding="utf-8")),
            "fresh_ablation": repetitions,
            "compressor_factorial": json.loads((source / "round7_factorial.json").read_text(encoding="utf-8")),
        })
        print(f"Selected {selected}; verified {path}.", flush=True)
    else:
        data = v3.fit_inputs("train", train, bearings, previous, source, args.cache_dir)
        folds(data, read_features(args.feature_cache, train), y, int(args.stage.removeprefix("seed")),
              v3, previous, source, source)


if __name__ == "__main__":
    main()
