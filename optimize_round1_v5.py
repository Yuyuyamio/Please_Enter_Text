"""Audit bearing routing and test weak-signal features and compressor shift."""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from round4_shift import bearing_diagnostics
from round5_weak import extract_weak_bearing


FAULT, HEALTHY = "bearing_fault", "healthy"
BASE = "v3_both"
CANDIDATES = (BASE, "weak_features", "weak_rescue")
EVIDENCE = "env_strongest_fault_log_peak_over_floor"
MISS_STAGES = (
    "bearing_below_top_two", "top_two_without_healthy", "route_flipped_correct_base",
    "specialist_favors_healthy", "specialist_favors_bearing_blend_favors_healthy",
)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def supplemental(split, source, machines, bearings):
    waveforms = np.load(source / f"{split}_vibration.npy", mmap_mode="r", allow_pickle=False)
    added = extract_weak_bearing(waveforms, machines, bearings)
    if not added.index.equals(machines.index) or not np.isfinite(added.to_numpy()).all():
        raise ValueError("Non-finite or misaligned supplemental features.")
    print(f"{split}: {added.shape[1]} weak-bearing features extracted.", flush=True)
    return added


def predict(train, valid, added_train, added_eval, y, v3, old, *, bearing_fit_weights=None):
    train_v2, train_new, strength, pulse = train
    valid_v2, valid_new, _, _ = valid
    features, references, machines, rotor, bearing = train_v2
    valid_features, valid_refs, eval_machines, _, _ = valid_v2
    order = np.asarray(old.LABELS)
    base = old.fit_probabilities(train_v2, valid_v2, y, (old.BLEND,))[old.BLEND]
    top, second = base.argmax(axis=1), np.argsort(base, axis=1)[:, -2]
    first = order[top]
    offsets, eval_offsets = old.make_reference_features(
        references, valid_refs, machines, eval_machines, y, healthy_only=False,
        random_state=old.SEED,
    )
    X = pd.concat([features, train_new, offsets, added_train], axis=1)
    V = pd.concat([valid_features, valid_new, eval_offsets, added_eval], axis=1)
    if not X.index.equals(y.index) or not X.columns.equals(V.columns) or not X.columns.is_unique:
        raise ValueError("Model rows or columns are misaligned.")
    core = [col for col in features if not col.startswith(("ord_", "env_", "rot_", "br_"))]
    rotor_cols = core + [
        col for col in features
        if col.startswith(("ord_1x_", "ord_2x_", "ord_3x_", "ord_high_", "ord_hum_", "ord_half_"))
    ] + rotor + strength + [col for col in offsets if not col.startswith("ref_env_")]
    bearing_cols = core + [
        col for col in features if col.startswith(("env_", "ord_1x_", "ord_hum_"))
    ] + bearing + pulse + [col for col in offsets if col.startswith("ref_env_")]

    def specialist(fault, columns, apply, *, sample_weights=None):
        fitting = y.isin((HEALTHY, fault))
        model = v3.classifier(separate=True)
        weights = None if sample_weights is None else sample_weights.loc[fitting]
        model.fit(X.loc[fitting, columns], y.loc[fitting].eq(fault).astype(int), sample_weight=weights)
        return model.predict_proba(V.loc[apply, columns])[:, 1]

    healthy = old.LABELS.index(HEALTHY)
    bearing_code = old.LABELS.index(FAULT)
    rotor_code = old.LABELS.index("imbalance")

    def route(code):
        return ((top == healthy) & (second == code)) | ((top == code) & (second == healthy))

    rotor_route, bearing_route = route(rotor_code), route(bearing_code)
    rotor_choice = first.copy()
    if rotor_route.any():
        rotor_p = specialist("imbalance", rotor_cols, rotor_route)
        rotor_q = base[rotor_route, rotor_code] / (base[rotor_route, healthy] + base[rotor_route, rotor_code])
        rotor_choice[rotor_route] = np.where((rotor_p + rotor_q) / 2 > 0.5, "imbalance", HEALTHY)

    score_rows = np.ones(len(V), dtype=bool)
    before = specialist(FAULT, bearing_cols, score_rows)
    after = specialist(FAULT, bearing_cols + list(added_train.columns), score_rows, sample_weights=bearing_fit_weights)
    pair = base[:, healthy] + base[:, bearing_code]
    within = base[:, bearing_code] / pair
    before_mix, after_mix = (within + before) / 2, (within + after) / 2

    def apply(mix):
        predictions = first.copy()
        predictions[bearing_route] = np.where(mix[bearing_route] > 0.5, FAULT, HEALTHY)
        return np.where(rotor_route, rotor_choice, predictions)

    previous, enhanced = apply(before_mix), apply(after_mix)
    strongest_other = base[:, [i for i in range(len(order)) if i not in (healthy, bearing_code)]].max(axis=1)
    rescue_scope = (
        (~bearing_route) & (previous == HEALTHY) & (enhanced == HEALTHY) & (top == healthy)
        & eval_machines["sensor_mount"].eq("motor_base").to_numpy()
    )
    rescued = rescue_scope & (after_mix > 0.5) & (pair * after_mix > strongest_other)
    outputs = {BASE: previous, "weak_features": enhanced, "weak_rescue": np.where(rescued, FAULT, enhanced)}
    trace = pd.DataFrame(
        {f"base_p_{label}": base[:, i] for i, label in enumerate(order)}, index=V.index
    ).assign(
        base_prediction=first, base_runner_up=order[second],
        base_bearing_rank=1 + (base > base[:, bearing_code, None]).sum(axis=1),
        bearing_route=bearing_route, rotor_route=rotor_route,
        base_bearing_within_pair=within, pair_mass=pair, strongest_other_probability=strongest_other,
        bearing_specialist_original=before, bearing_specialist_enhanced=after,
        original_bearing_blend=before_mix, enhanced_bearing_blend=after_mix,
        off_route_rescue_allowed=rescue_scope, off_route_rescued=rescued,
        envelope_evidence=valid_features[EVIDENCE], **outputs,
    )
    return outputs, trace


def audit_route(trace):
    bearing = trace["true_label"].eq(FAULT) & trace["sensor_mount"].eq("motor_base")
    evidence_rank = pd.qcut(trace.loc[bearing, "envelope_evidence"].rank(method="first"), 4, labels=False) + 1
    trace["motor_base_bearing_evidence_quartile"] = evidence_rank.astype("Int64")
    missed = bearing & trace[BASE].ne(FAULT)
    routed = trace["bearing_route"]
    conditions = [
        ~routed & trace["base_bearing_rank"].gt(2), ~routed,
        routed & trace["base_prediction"].eq(FAULT),
        routed & trace["bearing_specialist_original"].le(0.5), routed,
    ]
    stages = np.select(conditions, MISS_STAGES, default="unclassified")
    trace["v3_motor_base_bearing_miss_stage"] = np.where(missed, stages, "")
    if (missed & trace["v3_motor_base_bearing_miss_stage"].eq("unclassified")).any():
        raise ValueError("Unclassified motor-base bearing misses.")
    findings = {}
    for name, scope in (
        ("motor_base", bearing), ("weakest_quartile", bearing & evidence_rank.reindex(trace.index).eq(1)),
    ):
        findings[name] = {
            "bearing_support": int(scope.sum()),
            "v3_misses_by_stage": {
                reason: int((scope & trace["v3_motor_base_bearing_miss_stage"].eq(reason)).sum())
                for reason in MISS_STAGES
            },
            "missed_as_healthy": int((scope & trace[BASE].eq(HEALTHY)).sum()),
            "counterfactual_original_off_route_rescues": int(
                (scope & missed & ~routed & trace["base_prediction"].eq(HEALTHY)
                 & trace["original_bearing_blend"].gt(0.5)
                 & (trace["pair_mass"] * trace["original_bearing_blend"] > trace["strongest_other_probability"])).sum()
            ),
            "candidate_misses": {model: int((scope & trace[model].ne(FAULT)).sum()) for model in CANDIDATES},
        }
    return findings


def fold_run(stage, data, added, y, v3, old, source, output):
    machines = data[0][2]
    seed = v3.DEV_SEED if stage == "development" else v3.CONFIRM_SEED
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = {model: [] for model in CANDIDATES}
    traces = []
    for number, (train, valid) in enumerate(folds.split(machines, y), start=1):
        print(f"{stage}: fold {number}/5", flush=True)
        predictions, trace = predict(
            v3.restrict(data, train, old), v3.restrict(data, valid, old),
            added.iloc[train], added.iloc[valid], y.iloc[train], v3, old,
        )
        metadata = machines.iloc[valid][["id", "sensor_mount", "machine_type", "rpm"]]
        traces.append(pd.concat([metadata, trace], axis=1).assign(validation_fold=number, true_label=y.iloc[valid]))
        for model, labels in predictions.items():
            scores[model].append(old.score_predictions(y.iloc[valid], labels, machines.iloc[valid])["macro_f1"])
        print(" | ".join(f"{model}: {values[-1]:.7f}" for model, values in scores.items()), flush=True)
    historical = json.loads((source / "round1_v3_results.json").read_text(encoding="utf-8"))[stage]["both_pairs"]
    if not np.allclose(scores[BASE], historical["fold_macro_f1"], rtol=0, atol=1e-8):
        raise ValueError("Could not reproduce historical V3 folds.")
    trace = pd.concat(traces).sort_index()
    if not trace.index.equals(y.index) or not trace["id"].is_unique:
        raise ValueError("OOF traces must cover all rows exactly once.")
    route_report = audit_route(trace)
    models = {}
    for model, values in scores.items():
        delta = np.asarray(values) - scores[BASE]
        models[model] = {
            "fold_macro_f1": values, "mean_macro_f1": float(np.mean(values)),
            "gain_vs_v3": float(delta.mean()), "folds_above_v3": int((delta > 0).sum()),
            "bearing": bearing_diagnostics(y, trace[model].to_numpy(), machines),
        }
    observed = models[BASE]["bearing"]["by_mount"]["motor_base"]["false_negatives"]
    if sum(route_report["motor_base"]["v3_misses_by_stage"].values()) != observed:
        raise ValueError("Bearing route counts differ from the confusion matrix.")
    if stage == "confirmation":
        trace.to_csv(output / "round1_v5_oof_trace.csv", index=False, lineterminator="\n")
    write_json(output / f"round5_{stage}.json", {"seed": seed, "models": models, "bearing_route": route_report})


def compressor_run(data, y, v3, old, output):
    machines = data[0][2]
    rpm = machines["rpm"].to_numpy()
    is_comp = machines["machine_type"].eq("compressor").to_numpy()
    other, all_comp = np.flatnonzero(~is_comp), np.flatnonzero(is_comp)
    lower, upper = int(rpm[other].min()), int(rpm[other].max())
    high = np.flatnonzero(is_comp & (rpm > upper))
    overlap = np.flatnonzero(is_comp & (rpm >= lower) & (rpm <= upper))
    if len(high) + len(overlap) != len(all_comp):
        raise ValueError("Unexpected compression rows below noncompressor RPM support.")
    exact = overlap[np.isin(rpm[overlap], rpm[other])]

    by_key = {}
    min_comp_rpm = int(rpm[overlap].min())
    for i in np.flatnonzero((rpm >= min_comp_rpm) & (rpm <= upper)):
        kind = machines["machine_type"].iat[i]
        if kind in ("compressor", "pump"):
            key = int(rpm[i]), y.iat[i], machines["sensor_mount"].iat[i]
            by_key.setdefault(key, {"pump": [], "compressor": []})[kind].append(i)
    removed, added = [], []
    pair_support = {}
    for key in sorted(by_key):
        pair = by_key[key]
        for pump, compressor in zip(pair["pump"], pair["compressor"]):
            removed.append(pump)
            added.append(compressor)
            pair_support[key[1]] = pair_support.get(key[1], 0) + 1
    swap = np.sort(np.r_[np.setdiff1d(other, removed), added])
    all_in_range = np.sort(np.r_[other, overlap])

    def predict_group(train, valid, name):
        if np.intersect1d(train, valid).size or rpm[train].max() != upper:
            raise ValueError("Training RPM ceiling or holdout independence changed.")
        print(f"Compressor {name}: {len(train)} train, {len(valid)} validation.", flush=True)
        prediction = v3.predict_candidates(
            v3.restrict(data, train, old), v3.restrict(data, valid, old),
            y.iloc[train], old, ("both_pairs",),
        )["both_pairs"]
        return pd.Series(prediction, index=machines.iloc[valid].index)

    reference = predict_group(other, all_comp, "leave entire type out")
    matched = predict_group(swap, high, "replace matched pump rows")
    expanded = predict_group(all_in_range, high, "add all in-range compressors")

    def metric(rows, prediction):
        observed = y.iloc[rows]
        labels = prediction.reindex(observed.index).to_numpy()
        scores = old.score_predictions(observed, labels, machines.iloc[rows])
        healthy = observed.eq(HEALTHY).to_numpy()
        return {
            "samples": len(rows), "healthy_support": int(healthy.sum()),
            "macro_f1": scores["macro_f1"], "healthy_f1": scores["per_label_f1"][HEALTHY],
            "healthy_as_misalignment": int((healthy & (labels == "misalignment")).sum()),
        }

    segments = {"all": all_comp, "within_range": overlap, "exact_rpm": exact,
                "within_range_no_exact_rpm": np.setdiff1d(overlap, exact), "above_training_max": high}
    write_json(output / "round5_compressor.json", {
        "noncompressor_rpm_max": upper, "compressor_overlap_rpm_min": min_comp_rpm,
        "matched_pump_compressor_row_pairs": len(added), "matched_labels": pair_support,
        "matched_controls": ["training row count", "exact RPM", "label", "sensor mount"],
        "leave_compressor_out": {key: metric(rows, reference) for key, rows in segments.items()},
        "fixed_high_rpm_group": {
            "train_without_compressor": metric(high, reference),
            "train_with_equal_size_matched_swap": metric(high, matched),
            "train_with_all_in_range_compressors_added": metric(high, expanded),
        },
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "confirmation", "compressor", "final"))
    source = Path(__file__).resolve().parent
    parser.add_argument("--legacy-dir", type=Path, default=source)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=source)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    sys.path.insert(0, str(args.legacy_dir.resolve()))
    import optimize_round1_v3 as v3

    sys.path.insert(0, str(source))
    import optimize_round1 as old

    train, test, bearings, sample = old.read_inputs()
    if args.stage == "final":
        results = {
            phase: json.loads((output / f"round5_{phase}.json").read_text(encoding="utf-8"))
            for phase in ("development", "confirmation", "compressor")
        }
        development, confirm = (results[phase]["models"] for phase in ("development", "confirmation"))
        candidate = max(CANDIDATES[1:], key=lambda model: development[model]["mean_macro_f1"])
        def misses(model):
            return confirm[model]["bearing"]["by_mount"]["motor_base"]["false_negatives"]
        promoted = (
            min(development[candidate]["gain_vs_v3"], confirm[candidate]["gain_vs_v3"]) > 0
            and misses(candidate) < misses(BASE)
        )
        selected = candidate if promoted else BASE
        if promoted:
            train3 = v3.fit_inputs("train", train, bearings, old, source, args.cache_dir)
            test3 = v3.fit_inputs("test", test, bearings, old, source, args.cache_dir)
            train_extra = supplemental("train", source, train, bearings)
            test_extra = supplemental("test", source, test, bearings)
            labels, _ = predict(train3, test3, train_extra, test_extra, train["label"], v3, old)
            submission = pd.DataFrame({"id": test["id"], "label": labels[selected]})
            path = output / "submission_round1_v5.csv"
            temporary = path.with_suffix(".tmp")
            old.validate_submission(submission, sample)
            submission.to_csv(temporary, index=False, lineterminator="\n")
            if not pd.read_csv(temporary, dtype=str).equals(submission):
                raise ValueError("Saved predictions differ from memory.")
            temporary.replace(path)
        else:
            path = source / "submission_round1_v3.csv"
        old.validate_submission(pd.read_csv(path, dtype=str), sample)
        write_json(output / "round1_v5_results.json", {
            "selected": selected, "development_challenger": candidate, "submission": path.name,
            "notes": {
                "selection": "Promote if the best development challenger beats v3 on both split means and reduces motor-base misses during confirmation.",
                "scores": "OOF classifier scores are not calibrated probabilities; labels are unchanged.",
                "compressor": "Matched swap controls training size, exact RPM, label and mount. Other type-correlated conditions can differ.",
            },
            **results,
        })
        print(f"Selected {selected}: verified {path}.", flush=True)
        return

    data = v3.fit_inputs("train", train, bearings, old, source, args.cache_dir)
    if args.stage == "compressor":
        compressor_run(data, train["label"], v3, old, output)
    else:
        added = supplemental("train", source, train, bearings)
        fold_run(args.stage, data, added, train["label"], v3, old, source, output)


if __name__ == "__main__":
    main()
