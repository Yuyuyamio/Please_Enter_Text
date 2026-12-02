"""Ablate the rotor specialist and test bearing routing under operating shifts."""

import argparse
import json
import os
import sys
from pathlib import Path

# The historical folds use four threads for both math runtimes.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")


import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import optimize_round1_v3 as v3
from round4_gate import apply_bearing_gate
from round4_shift import bearing_diagnostics, shift_splits


INCUMBENT = "v3_both"
BASE = "v2_blend"
POLICIES = ("bearing_pair", "bearing_base_pair", "soft", "soft_base", "soft_base_focus")
NAMES = (BASE, INCUMBENT, *POLICIES)


def predict(train, valid, labels, previous, candidates=NAMES):
    train_v2, train_new, strength, pulse = train
    valid_v2, valid_new, _, _ = valid
    feature, reference, machine, rotor, bearing = train_v2
    eval_feature, eval_reference, eval_machine, _, _ = valid_v2
    order = np.asarray(previous.LABELS)
    base = previous.fit_probabilities(train_v2, valid_v2, labels, (previous.BLEND,))[previous.BLEND]
    top = base.argmax(axis=1)
    runnerup = np.argsort(base, axis=1)[:, -2]
    direct = order[top]
    outputs = {BASE: direct}
    train_ref, eval_ref = previous.make_reference_features(
        reference, eval_reference, machine, eval_machine, labels,
        healthy_only=False, random_state=previous.SEED,
    )
    X = pd.concat([feature, train_new, train_ref], axis=1)
    V = pd.concat([eval_feature, valid_new, eval_ref], axis=1)
    if not X.index.equals(labels.index) or not X.columns.equals(V.columns) or not X.columns.is_unique:
        raise ValueError("Model rows or columns are misaligned.")
    core = [name for name in feature if not name.startswith(("ord_", "env_", "rot_", "br_"))]
    rotor_cols = core + [
        name for name in feature
        if name.startswith(("ord_1x_", "ord_2x_", "ord_3x_", "ord_high_", "ord_hum_", "ord_half_"))
    ] + rotor + strength + [name for name in train_ref if not name.startswith("ref_env_")]
    bearing_cols = core + [
        name for name in feature if name.startswith(("env_", "ord_1x_", "ord_hum_"))
    ] + bearing + pulse + [name for name in train_ref if name.startswith("ref_env_")]

    def specialist(fault, columns, fit_rows, apply_rows):
        classifier = v3.classifier(separate=True)
        classifier.fit(X.loc[fit_rows, columns], labels.loc[fit_rows].eq(fault).astype(int))
        return classifier.predict_proba(V.loc[apply_rows, columns])[:, 1]

    healthy = previous.LABELS.index("healthy")
    base_mount = eval_machine["sensor_mount"].eq("motor_base").to_numpy()

    def routes(fault):
        code = previous.LABELS.index(fault)
        eligible = ((top == healthy) & (runnerup == code)) | ((top == code) & (runnerup == healthy))
        fit_rows = labels.isin(("healthy", fault))
        return code, eligible, fit_rows

    def hard_update(fault, code, eligible, probability):
        result = direct.copy()
        pair_mass = base[eligible, code] + base[eligible, healthy]
        original = base[eligible, code] / pair_mass
        result[eligible] = np.where(0.5 * original + 0.5 * probability > 0.5, fault, "healthy")
        return result

    bearing_fault = "bearing_fault"
    code, eligible, fit_rows = routes(bearing_fault)
    bearing_probability = np.full(len(V), 0.5, dtype=float)
    # The soft gate can also reach a plausible third-ranked bearing fault.
    support = (
        (top == healthy) | (top == code)
    ) & (base[:, healthy] + base[:, code] > 0.55) & (np.minimum(base[:, healthy], base[:, code]) > 0.03)
    relevant = eligible | support
    if relevant.any():
        bearing_probability[relevant] = specialist(bearing_fault, bearing_cols, fit_rows, relevant)

    hard_bearing = hard_update(bearing_fault, code, eligible, bearing_probability[eligible])
    outputs["bearing_pair"] = hard_bearing
    outputs["bearing_base_pair"] = np.where(base_mount, hard_bearing, direct)
    if INCUMBENT in candidates:
        fault = "imbalance"
        rotor_code, rotor_eligible, rotor_train = routes(fault)
        rotor_result = direct
        if rotor_eligible.any():
            probs = specialist(fault, rotor_cols, rotor_train, rotor_eligible)
            rotor_result = hard_update(fault, rotor_code, rotor_eligible, probs)
        outputs[INCUMBENT] = np.where(rotor_eligible, rotor_result, hard_bearing)

    mounts = eval_machine["sensor_mount"].to_numpy()
    for policy in ("soft", "soft_base"):
        if policy in candidates:
            outputs[policy] = apply_bearing_gate(base, bearing_probability, mounts, order, policy)

    if "soft_base_focus" in candidates:
        local_train = fit_rows & machine["sensor_mount"].eq("motor_base")
        local_eval = support & base_mount
        focused = bearing_probability.copy()
        # A missing mount in a held-group fit falls back to the all-mount specialist.
        if local_eval.any() and labels.loc[local_train].value_counts().reindex(
            ["healthy", bearing_fault], fill_value=0
        ).min() >= 30:
            probability = specialist(bearing_fault, bearing_cols, local_train, local_eval)
            focused[local_eval] = 0.5 * (focused[local_eval] + probability)
        outputs["soft_base_focus"] = apply_bearing_gate(base, focused, mounts, order, "soft_base")
    return {name: outputs[name] for name in candidates}


def targeted_evidence(labels, predicted, data):
    features, _, machines, _, _ = data[0]
    positive = labels.eq("bearing_fault") & machines["sensor_mount"].eq("motor_base")
    evidence = features.loc[positive, "env_strongest_fault_log_peak_over_floor"]
    quartiles = pd.qcut(evidence.rank(method="first"), 4, labels=False).to_numpy()
    outcomes = predicted[positive.to_numpy()]
    return [
        {
            "quartile": q + 1,
            "support": int(np.count_nonzero(quartiles == q)),
            "any_bearing_miss": int(np.count_nonzero(outcomes[quartiles == q] != "bearing_fault")),
            "bearing_as_healthy": int(np.count_nonzero(outcomes[quartiles == q] == "healthy")),
        }
        for q in range(4)
    ]


def metrics(labels, predicted, machines, previous):
    result = previous.score_predictions(labels, predicted, machines)
    result["bearing"] = bearing_diagnostics(labels, predicted, machines)
    return result


def fold_evaluation(data, labels, previous, stage, source):
    seed = v3.DEV_SEED if stage == "development" else v3.CONFIRM_SEED
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    machines = data[0][2]
    oof = {name: np.full(len(labels), "", dtype=object) for name in NAMES}
    scores = {name: [] for name in NAMES}
    for number, (train, valid) in enumerate(splitter.split(machines, labels), start=1):
        print(f"{stage} seed {seed}, fold {number}/5", flush=True)
        predicted = predict(v3.restrict(data, train, previous), v3.restrict(data, valid, previous),
                            labels.iloc[train], previous)
        for name, values in predicted.items():
            oof[name][valid] = values
            result = previous.score_predictions(labels.iloc[valid], values, machines.iloc[valid])
            scores[name].append(result["macro_f1"])
        print(" | ".join(f"{name}: {values[-1]:.6f}" for name, values in scores.items()), flush=True)

    old = json.loads((source / "round1_v3_results.json").read_text(encoding="utf-8"))[stage]
    historical = {BASE: "v2_blend", INCUMBENT: "both_pairs"}
    if stage == "development":
        historical.update({"bearing_pair": "bearing_pair", "bearing_base_pair": "bearing_base_pair"})
    for current_name, old_name in historical.items():
        if not np.allclose(scores[current_name], old[old_name]["fold_macro_f1"], rtol=0, atol=1e-8):
            raise ValueError(f"Failed to reproduce historical {stage} scores for {current_name}.")

    result = {}
    for name in NAMES:
        if not np.isin(oof[name], previous.LABELS).all():
            raise ValueError(f"Incomplete OOF prediction coverage for {name}.")
        delta = np.asarray(scores[name]) - scores[INCUMBENT]
        result[name] = {
            "mean_macro_f1": float(np.mean(scores[name])),
            "fold_macro_f1": scores[name],
            "gain_vs_v3": float(delta.mean()),
            "folds_above_v3": int((delta > 0).sum()),
            "pooled": metrics(labels, oof[name], machines, previous),
            "motor_base_bearing_evidence_quartiles": targeted_evidence(labels, oof[name], data),
        }
    return {"seed": seed, "models": result}


def shifted_evaluation(data, labels, previous, component):
    machines = data[0][2]
    evaluations = []
    for axis, group, train, valid in shift_splits(machines, labels):
        if (component == "machine") != (axis == "machine_type"):
            continue
        print(f"Shift {axis} {group} ({len(train)} train / {len(valid)} validation)", flush=True)
        predicted = predict(v3.restrict(data, train, previous), v3.restrict(data, valid, previous),
                            labels.iloc[train], previous)
        observed = labels.iloc[valid]
        result = {name: metrics(observed, values, machines.iloc[valid], previous)
                  for name, values in predicted.items()}
        evaluations.append({
            "axis": axis, "group": group, "training_rows": len(train), "held_out_rows": len(valid),
            "label_support": {str(label): int(count) for label, count in observed.value_counts().items()},
            "observed_rpm_by_machine": {
                str(kind): {"min": int(rows["rpm"].min()), "max": int(rows["rpm"].max()), "n": len(rows)}
                for kind, rows in machines.iloc[valid].groupby("machine_type")
            },
            "models": result,
        })
        print(" | ".join(f"{name}: {value['macro_f1']:.6f}" for name, value in result.items()), flush=True)
    return evaluations


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def finalize(args, previous, source, output, train, test, bearings, sample):
    parts = {}
    for stage in ("development", "confirmation", "shift_machine", "shift_other"):
        parts[stage] = json.loads((output / f"round4_{stage}.json").read_text(encoding="utf-8"))
    development, confirmation = (parts[stage]["models"] for stage in ("development", "confirmation"))
    challenger = max(POLICIES, key=lambda name: development[name]["mean_macro_f1"])
    respective_gains = [part[challenger]["gain_vs_v3"] for part in (development, confirmation)]
    confirmed_motor = confirmation[challenger]["pooled"]["bearing"]["by_mount"]["motor_base"]
    existing_motor = confirmation[INCUMBENT]["pooled"]["bearing"]["by_mount"]["motor_base"]
    selected = challenger if (
        respective_gains[1] > 0 and sum(respective_gains) > 0
        and confirmed_motor["false_negatives"] <= existing_motor["false_negatives"]
    ) else INCUMBENT
    if selected != INCUMBENT:
        train_data = v3.fit_inputs("train", train, bearings, previous, source, args.cache_dir)
        test_data = v3.fit_inputs("test", test, bearings, previous, source, args.cache_dir)
        prediction = predict(train_data, test_data, train["label"], previous, (selected,))[selected]
        path = output / "submission_round1_v4.csv"
        temporary = path.with_suffix(".csv.tmp")
        submission = pd.DataFrame({"id": test["id"], "label": prediction})
        previous.validate_submission(submission, sample)
        submission.to_csv(temporary, index=False, lineterminator="\n")
        check = pd.read_csv(temporary, dtype={"id": str, "label": str})
        previous.validate_submission(check, sample)
        if not check.equals(submission):
            raise ValueError("The persisted file differs from model predictions.")
        temporary.replace(path)
    else:
        path = source / "submission_round1_v3.csv"
    saved = pd.read_csv(path, dtype={"id": str, "label": str})
    previous.validate_submission(saved, sample)
    result = {
        "labels": previous.LABELS,
        "development_challenger": challenger,
        "selected": selected,
        "selection_rule": (
            "Best bearing-only policy on development; require positive confirmation gain, "
            "positive mean gain across both repeated folds, and no more motor-base bearing misses "
            "on confirmation than v3."
        ),
        "submission": path.name,
        "submission_label_counts": {label: int(saved["label"].eq(label).sum()) for label in previous.LABELS},
        "development": parts["development"],
        "confirmation": parts["confirmation"],
        "held_group_stress": parts["shift_machine"] + parts["shift_other"],
        "notes": {
            "labels": "All supplied labels kept. OOF misses are against recorded labels.",
            "rpm": "Tail holdouts are defined within each machine type.",
            "pair_ablation": "Seed 2037 comparison is a retrospective ablation on the previous confirmation folds.",
            "weak_evidence": (
                "Descriptive diagnosis ranks labeled motor-base bearings by their original "
                "envelope peak over local background; it is not a fault-severity or label-quality annotation."
            ),
        },
    }
    write_json(output / "round1_v4_results.json", result)
    print(f"Selected {selected}; verified {path}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "confirmation", "shift_machine", "shift_other", "final", "all"))
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    source, output = args.data_dir.resolve(), args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(source))
    import optimize_round1 as previous

    train, test, bearings, sample = previous.read_inputs()
    if args.stage == "final":
        finalize(args, previous, source, output, train, test, bearings, sample)
        return
    data = v3.fit_inputs("train", train, bearings, previous, source, args.cache_dir)
    stages = ("development", "confirmation", "shift_machine", "shift_other") if args.stage == "all" else (args.stage,)
    for stage in stages:
        if stage in ("development", "confirmation"):
            result = fold_evaluation(data, train["label"], previous, stage, source)
        else:
            result = shifted_evaluation(data, train["label"], previous, stage.removeprefix("shift_"))
        write_json(output / f"round4_{stage}.json", result)
        print(f"Completed {stage}.", flush=True)
    if args.stage == "all":
        finalize(args, previous, source, output, train, test, bearings, sample)


if __name__ == "__main__":
    main()
