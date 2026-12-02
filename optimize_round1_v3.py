"""Evaluate focused Round 1 classifiers against the previous verified ensemble."""

import argparse
import json
import pickle
import sys
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold


DEV_SEED = 2026
CONFIRM_SEED = 2037
BASE = "v2_blend"
CANDIDATES = (BASE, "rotor_pair", "bearing_pair", "bearing_base_pair", "both_pairs", "v3_blend")
PAIRS = {"rotor_pair": "imbalance", "bearing_pair": "bearing_fault"}
FIT_PARAMS = {
    "learning_rate": 0.05,
    "max_iter": 240,
    "max_leaf_nodes": 23,
    "min_samples_leaf": 20,
    "l2_regularization": 0.5,
    "class_weight": "balanced",
    "random_state": 0,
}


def file_fingerprint(paths):
    return tuple((str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in paths)


def fit_inputs(split, machines, bearings, previous, data_dir, cache_dir):
    from round3_pulse import extract_v3_bearing
    from round3_strength import extract_v3_rotor

    wave_path = data_dir / f"{split}_vibration.npy"
    script_dir = Path(__file__).resolve().parent
    sources = [
        script_dir / "round3_pulse.py",
        script_dir / "round3_strength.py",
        *(data_dir / name for name in (
            "optimize_round1.py", "run_round1.py", "round1_signal.py", "round1_reference.py",
            "round1_rotor_refinement.py", "round1_bearing_refinement.py", "starter_notebook.ipynb",
        )),
    ]
    signature = file_fingerprint(
        [wave_path, data_dir / f"{split}_machines.csv", data_dir / "bearings.csv", *sources]
    )
    cache = None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
        stamp = sha256(repr(signature).encode()).hexdigest()[:20]
        cache = cache_dir / f"round3_{split}_{stamp}.pkl"
        if cache.is_file():
            checksum = cache.with_suffix(".sha256")
            blob = cache.read_bytes()
            if checksum.is_file() and sha256(blob).hexdigest() == checksum.read_text(encoding="ascii"):
                print(f"Reusing local {split} feature cache.", flush=True)
                return pickle.loads(blob)

    v2 = previous.prepare_split(split, machines, bearings)
    waveforms = np.load(wave_path, mmap_mode="r", allow_pickle=False)
    strength = extract_v3_rotor(waveforms, machines)
    pulse = extract_v3_bearing(waveforms, machines, bearings)
    added = pd.concat([strength, pulse], axis=1)
    if (not strength.index.equals(machines.index) or not pulse.index.equals(machines.index)
            or not added.columns.is_unique or not np.isfinite(added.to_numpy()).all()):
        raise ValueError(f"Invalid third-round input features for {split}.")
    print(f"{split}: {strength.shape[1]} extra rotor and {pulse.shape[1]} extra bearing features.", flush=True)
    if cache:
        blob = pickle.dumps((v2, added, list(strength), list(pulse)), protocol=pickle.HIGHEST_PROTOCOL)
        temporary = cache.with_suffix(".tmp")
        temporary.write_bytes(blob)
        temporary.replace(cache)
        cache.with_suffix(".sha256").write_text(sha256(blob).hexdigest(), encoding="ascii")
    return v2, added, list(strength), list(pulse)


def restrict(data, rows, previous):
    v2, added, strength, pulse = data
    return previous.restrict(v2, rows), added.iloc[rows], strength, pulse


def classifier(separate=False):
    params = dict(FIT_PARAMS)
    if separate:
        params["max_leaf_nodes"] = 15
    return HistGradientBoostingClassifier(**params)


def predict_candidates(train, valid, labels, previous, candidates):
    train_v2, train_new, strength, pulse = train
    valid_v2, valid_new, _, _ = valid
    labels_order = np.asarray(previous.LABELS)
    base = previous.fit_probabilities(train_v2, valid_v2, labels, (previous.BLEND,))[previous.BLEND]
    p1 = base.argmax(axis=1)
    p2 = np.argsort(base, axis=1)[:, -2]
    base_predictions = labels_order[p1]
    predictions = {BASE: base_predictions}
    if set(candidates) == {BASE}:
        return predictions

    features, train_reference, train_machines, rotor_names, bearing_names = train_v2
    eval_features, eval_reference, eval_machines, _, _ = valid_v2
    if not features.index.equals(labels.index) or not features.columns.equals(eval_features.columns):
        raise ValueError("Feature and target alignment mismatch.")
    train_offsets, valid_offsets = previous.make_reference_features(
        train_reference, eval_reference, train_machines, eval_machines, labels,
        healthy_only=False, random_state=previous.SEED,
    )
    all_train = pd.concat([features, train_new, train_offsets], axis=1)
    all_eval = pd.concat([eval_features, valid_new, valid_offsets], axis=1)
    if not all_train.columns.is_unique or not all_train.columns.equals(all_eval.columns):
        raise ValueError("Third-round model matrices have incompatible columns.")

    if "v3_blend" in candidates:
        start = time.perf_counter()
        conditional_train, conditional_eval = previous.operating_offset(train_v2, valid_v2, labels)
        augmented_train = all_train.assign(ref_continuous_1x=conditional_train)
        augmented_eval = all_eval.assign(ref_continuous_1x=conditional_eval)
        model = classifier()
        model.fit(augmented_train, labels)
        order = [list(model.classes_).index(label) for label in labels_order]
        p_augmented = model.predict_proba(augmented_eval)[:, order]
        predictions["v3_blend"] = labels_order[(0.6 * base + 0.4 * p_augmented).argmax(axis=1)]
        print(f"  supplemental multiclass model: {time.perf_counter() - start:.1f}s", flush=True)

    metadata_and_core = [
        name for name in features
        if not name.startswith(("ord_", "env_", "rot_", "br_"))
    ]
    rotor_core = [
        name for name in features
        if name.startswith(("ord_1x_", "ord_2x_", "ord_3x_", "ord_high_", "ord_hum_", "ord_half_"))
    ]
    bearing_core = [
        name for name in features if name.startswith(("env_", "ord_1x_", "ord_hum_"))
    ]
    rotor_reference = [name for name in train_offsets if not name.startswith("ref_env_")]
    bearing_reference = [name for name in train_offsets if name.startswith("ref_env_")]
    pair_columns = {
        "rotor_pair": metadata_and_core + rotor_core + rotor_names + strength + rotor_reference,
        "bearing_pair": metadata_and_core + bearing_core + bearing_names + pulse + bearing_reference,
    }
    need = set(candidates)
    if "both_pairs" in need:
        need.update(PAIRS)
    if "bearing_base_pair" in need:
        need.add("bearing_pair")

    healthy_code = previous.LABELS.index("healthy")
    adjustments = {}
    for name, fault in PAIRS.items():
        if name not in need:
            continue
        start = time.perf_counter()
        fault_code = previous.LABELS.index(fault)
        rows = labels.isin(("healthy", fault))
        eligible = ((p1 == healthy_code) & (p2 == fault_code)) | ((p1 == fault_code) & (p2 == healthy_code))
        paired = base_predictions.copy()
        if eligible.any():
            columns = pair_columns[name]
            model = classifier(separate=True)
            model.fit(all_train.loc[rows, columns], labels.loc[rows].eq(fault).astype(int))
            specialist = model.predict_proba(all_eval.loc[eligible, columns])[:, 1]
            original = base[eligible, fault_code] / (base[eligible, fault_code] + base[eligible, healthy_code])
            updated = 0.5 * original + 0.5 * specialist
            paired[eligible] = np.where(updated > 0.5, fault, "healthy")
        adjustments[name] = eligible
        predictions[name] = paired
        print(
            f"  {name}: {int(eligible.sum())} eligible, "
            f"{int(np.count_nonzero(paired != base_predictions))} changed "
            f"in {time.perf_counter() - start:.1f}s", flush=True,
        )

    if "bearing_base_pair" in candidates:
        motor_base = eval_machines["sensor_mount"].eq("motor_base").to_numpy()
        predictions["bearing_base_pair"] = np.where(motor_base, predictions["bearing_pair"], base_predictions)
    if "both_pairs" in candidates:
        predictions["both_pairs"] = np.where(
            adjustments["rotor_pair"], predictions["rotor_pair"], predictions["bearing_pair"]
        )
    return {candidate: predictions[candidate] for candidate in candidates}


def evaluate(data, labels, seed, candidates, previous):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = {name: [] for name in candidates}
    oof = {name: np.full(len(labels), "", dtype=object) for name in candidates}
    machines = data[0][2]
    for fold, (train_idx, valid_idx) in enumerate(folds.split(machines, labels), start=1):
        print(f"Round 3 seed {seed}, fold {fold}/5", flush=True)
        train, valid = restrict(data, train_idx, previous), restrict(data, valid_idx, previous)
        results = predict_candidates(train, valid, labels.iloc[train_idx], previous, candidates)
        for name, prediction in results.items():
            oof[name][valid_idx] = prediction
            metrics = previous.score_predictions(labels.iloc[valid_idx], prediction, machines.iloc[valid_idx])
            scores[name].append(metrics["macro_f1"])
        print("  " + " | ".join(f"{name}: {scores[name][-1]:.6f}" for name in candidates), flush=True)

    report = {}
    for name in candidates:
        if not np.isin(oof[name], previous.LABELS).all():
            raise ValueError(f"Out-of-fold prediction missing for {name}.")
        diff = np.asarray(scores[name]) - scores[BASE]
        report[name] = {
            "fold_macro_f1": scores[name],
            "mean_macro_f1": float(np.mean(scores[name])),
            "mean_gain_vs_v2": float(diff.mean()),
            "folds_above_v2": int(np.count_nonzero(diff > 0)),
            "pooled": previous.score_predictions(labels, oof[name], machines),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    source, output = args.data_dir.resolve(), args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(source))
    import optimize_round1 as previous

    train, test, bearings, sample = previous.read_inputs()
    labels = train["label"]
    start = time.perf_counter()
    data = fit_inputs("train", train, bearings, previous, source, args.cache_dir)
    development = evaluate(data, labels, DEV_SEED, CANDIDATES, previous)
    old_report = json.loads((source / "round1_optimization.json").read_text(encoding="utf-8"))
    known = old_report["confirmation"]["combined_blend"]["fold_macro_f1"]
    if not np.allclose(development[BASE]["fold_macro_f1"], known, rtol=0, atol=1e-8):
        raise ValueError("Third-round benchmark did not reproduce the verified second-round model.")
    challenger = max(CANDIDATES[1:], key=lambda candidate: development[candidate]["mean_macro_f1"])
    print(f"Challenger {challenger} selected for the second split.", flush=True)
    confirmation = evaluate(data, labels, CONFIRM_SEED, (BASE, challenger), previous)
    selected = challenger if min(
        development[challenger]["mean_gain_vs_v2"], confirmation[challenger]["mean_gain_vs_v2"]
    ) > 0 else BASE
    if selected == BASE:
        path = source / "submission_round1_optimized.csv"
    else:
        print(f"Confirmed {selected}; fitting all rows.", flush=True)
        test_data = fit_inputs("test", test, bearings, previous, source, args.cache_dir)
        results = predict_candidates(data, test_data, labels, previous, (selected,))
        submission = pd.DataFrame({"id": test["id"], "label": results[selected]})
        previous.validate_submission(submission, sample)
        path = output / "submission_round1_v3.csv"
        temporary = path.with_suffix(".csv.tmp")
        submission.to_csv(temporary, index=False, lineterminator="\n")
        readback = pd.read_csv(temporary, dtype={"id": str, "label": str})
        previous.validate_submission(readback, sample)
        if not readback.equals(submission):
            raise ValueError("Third-round CSV readback differs from the predictions.")
        temporary.replace(path)

    submission = pd.read_csv(path, dtype={"id": str, "label": str})
    previous.validate_submission(submission, sample)
    report = {
        "labels": previous.LABELS,
        "challenger": challenger,
        "selected": selected,
        "development_seed": DEV_SEED,
        "confirmation_seed": CONFIRM_SEED,
        "development": development,
        "confirmation": confirmation,
        "submission": path.name,
        "submission_label_counts": {
            label: int(submission["label"].eq(label).sum()) for label in previous.LABELS
        },
        "elapsed_seconds": round(time.perf_counter() - start, 2),
    }
    (output / "round1_v3_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {path}; selected {selected}.", flush=True)


if __name__ == "__main__":
    main()
