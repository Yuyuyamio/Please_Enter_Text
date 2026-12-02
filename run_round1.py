"""Reproduce the Round 1 ablations and generate the validated submission."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from round1_reference import make_reference_features
from round1_signal import extract_signal_features


ROOT = Path(__file__).resolve().parent
LABELS = ["healthy", "imbalance", "misalignment", "bearing_fault", "looseness"]
STAGES = ("official", "order", "physical", "all_reference", "healthy_reference")
REFERENCE_STRENGTHS = [
    "ord_1x_log_peak",
    "ord_2x_log_peak",
    "ord_3x_log_peak",
    "ord_high_harmonics_log_energy",
    "ord_half_orders_log_energy",
    "env_bpfo_log_peak",
    "env_bpfi_log_peak",
    "env_ball_log_peak",
]
SEED = 42
MODEL_PARAMS = {
    "max_iter": 300,
    "learning_rate": 0.06,
    "class_weight": "balanced",
    "random_state": 0,
}


def read_inputs():
    table_types = {"id": str, "bearing_model": str}
    train = pd.read_csv(ROOT / "train_machines.csv", dtype=table_types)
    test = pd.read_csv(ROOT / "test_machines.csv", dtype=table_types)
    bearings = pd.read_csv(ROOT / "bearings.csv", dtype={"bearing_model": str})
    sample = pd.read_csv(ROOT / "sample_submission.csv", dtype={"id": str})

    if set(train["label"]) != set(LABELS) or len(train) != 20_000:
        raise ValueError("Unexpected training labels or number of rows.")
    if len(test) != 10_000 or list(sample.columns) != ["id", "label"]:
        raise ValueError("Unexpected test size or sample submission header.")
    if not test["id"].equals(sample["id"]):
        raise ValueError("The test IDs and sample submission IDs differ.")
    if train.columns.drop("label").tolist() != test.columns.tolist():
        raise ValueError("Training and test machine schemas differ.")
    if set(train["id"]) & set(test["id"]):
        raise ValueError("The training and test sets contain overlapping IDs.")
    if bearings.isna().any().any() or not bearings["bearing_model"].is_unique:
        raise ValueError("Bearing lookup has missing or duplicate entries.")
    for machines in (train, test):
        if machines.isna().any().any() or not machines["id"].is_unique:
            raise ValueError("The machine metadata has missing or duplicate entries.")
        if not machines["bearing_model"].isin(bearings["bearing_model"]).all():
            raise ValueError("The machine metadata contains an unknown bearing model.")
        numeric = machines.select_dtypes(include="number")
        if not np.isfinite(numeric.to_numpy()).all():
            raise ValueError("The machine metadata contains non-finite values.")
        if (machines["rpm"] <= 0).any() or not machines["load_pct"].between(20, 100).all():
            raise ValueError("The machine speed or load is out of range.")
    return train, test, bearings, sample


def starter_feature_function():
    notebook = json.loads((ROOT / "starter_notebook.ipynb").read_text(encoding="utf-8-sig"))
    sources = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]
    feature_cell, = (source for source in sources if "def simple_features(" in source)
    definitions, separator, _ = feature_cell.partition("\nX = simple_features(X_train, train)")
    if not separator:
        raise ValueError("Could not isolate the official notebook's feature definitions.")
    namespace = {"np": np, "pd": pd, "stats": stats}
    exec(compile(definitions, "starter_notebook.ipynb[features]", "exec"), namespace)
    return namespace["simple_features"]


def prepare_features(split, machines, bearings):
    waveforms = np.load(ROOT / f"{split}_vibration.npy", mmap_mode="r", allow_pickle=False)
    if waveforms.shape != (len(machines), 2048) or waveforms.dtype != np.float16:
        raise ValueError(f"Unexpected {split} vibration shape or dtype.")

    simple_features = starter_feature_function()
    batches = []
    flat_rows = 0
    for first in range(0, len(machines), 512):
        end = min(first + 512, len(machines))
        batch = waveforms[first:end].astype(np.float32)
        if not np.isfinite(batch).all():
            raise ValueError(f"Non-finite vibration samples in {split} rows {first}:{end}.")
        flat_rows += int(np.count_nonzero(np.ptp(batch, axis=1) == 0))
        batches.append(simple_features(batch, machines.iloc[first:end]))
    starter = pd.concat(batches, ignore_index=True)
    starter = starter.replace([np.inf, -np.inf], np.nan)
    order, envelope = extract_signal_features(waveforms, machines, bearings)
    for frame in (starter, order, envelope):
        if not frame.index.equals(machines.index) or not frame.columns.is_unique:
            raise ValueError(f"Feature row or column mismatch in {split}.")
    if set(starter) & set(order) or set(starter) & set(envelope) or set(order) & set(envelope):
        raise ValueError("Feature groups contain overlapping column names.")
    ordered = pd.concat([starter, order], axis=1)
    physical = pd.concat([ordered, envelope], axis=1)
    amplitude = np.log(starter[["rms", "peak"]].clip(lower=1e-12)).add_prefix("log_")
    reference = pd.concat([amplitude, physical[REFERENCE_STRENGTHS]], axis=1)
    quality = {
        "rows": len(machines),
        "samples_per_row": waveforms.shape[1],
        "flat_rows": flat_rows,
        "starter_features": starter.shape[1],
        "order_features": order.shape[1],
        "envelope_features": envelope.shape[1],
        "reference_features": reference.shape[1],
    }
    print(f"{split} data ready: {quality}", flush=True)
    return {"official": starter, "order": ordered, "physical": physical}, reference, quality


def fit_model(stage, train_data, eval_data, labels):
    train_sets, train_reference, train_machines = train_data
    eval_sets, eval_reference, eval_machines = eval_data
    if stage in ("all_reference", "healthy_reference"):
        train_offsets, eval_offsets = make_reference_features(
            train_reference,
            eval_reference,
            train_machines,
            eval_machines,
            labels,
            healthy_only=(stage == "healthy_reference"),
            random_state=SEED,
        )
        train_features = pd.concat([train_sets["physical"], train_offsets], axis=1)
        eval_features = pd.concat([eval_sets["physical"], eval_offsets], axis=1)
    else:
        train_features = train_sets[stage]
        eval_features = eval_sets[stage]

    if not train_features.index.equals(labels.index):
        raise ValueError("Training features and labels are misaligned.")
    model = HistGradientBoostingClassifier(**MODEL_PARAMS)
    model.fit(train_features, labels)
    return model.predict(eval_features), int(model.n_iter_)


def score_predictions(y, pred, machines):
    if not y.index.equals(machines.index) or len(y) != len(pred):
        raise ValueError("Predictions, labels and metadata are misaligned.")
    actual = y.to_numpy()
    matrix = confusion_matrix(actual, pred, labels=LABELS)
    per_label = f1_score(actual, pred, labels=LABELS, average=None, zero_division=0)
    bearing_by_mount = {}
    for mount in sorted(machines["sensor_mount"].unique()):
        rows = machines["sensor_mount"].eq(mount).to_numpy()
        bearing_by_mount[mount] = {
            "support": int(np.count_nonzero(actual[rows] == "bearing_fault")),
            "f1": float(f1_score(
                actual[rows], pred[rows], labels=["bearing_fault"], average="macro", zero_division=0
            )),
        }
    healthy_total = int(matrix[0].sum())
    healthy_errors = healthy_total - int(matrix[0, 0])
    return {
        "macro_f1": float(per_label.mean()),
        "per_label_f1": dict(zip(LABELS, map(float, per_label))),
        "confusion_matrix": matrix.tolist(),
        "healthy_total": healthy_total,
        "healthy_false_alarms": healthy_errors,
        "healthy_false_alarm_rate": healthy_errors / healthy_total,
        "healthy_looseness_confusions": int(matrix[0, 4] + matrix[4, 0]),
        "bearing_f1_by_mount": bearing_by_mount,
    }


def restrict_data(data, positions):
    feature_sets, reference, machines = data
    return (
        {name: frame.iloc[positions] for name, frame in feature_sets.items()},
        reference.iloc[positions],
        machines.iloc[positions],
    )


def evaluate_split(data, y, train_idx, valid_idx, description):
    train_data = restrict_data(data, train_idx)
    valid_data = restrict_data(data, valid_idx)
    scores = {}
    predictions = {}
    for stage in STAGES:
        start = time.perf_counter()
        pred, iterations = fit_model(stage, train_data, valid_data, y.iloc[train_idx])
        metrics = score_predictions(y.iloc[valid_idx], pred, valid_data[2])
        metrics["iterations"] = iterations
        scores[stage] = metrics
        predictions[stage] = pred
        sec = time.perf_counter() - start
        print(
            f"{description} {stage}: Macro-F1 {metrics['macro_f1']:.6f}, "
            f"iterations {iterations}, {sec:.1f}s",
            flush=True,
        )
    return scores, predictions


def validate_submission(submission, sample):
    if list(submission.columns) != ["id", "label"]:
        raise ValueError("Invalid submission header.")
    if len(submission) != 10_000 or not submission["id"].is_unique:
        raise ValueError("Invalid submission row count or duplicate test IDs.")
    if not submission["id"].equals(sample["id"]):
        raise ValueError("Submission IDs differ from the official sample.")
    if not submission["label"].isin(LABELS).all():
        raise ValueError("Submission contains a missing or unknown label.")


def main():
    start = time.perf_counter()
    train, test, bearings, sample = read_inputs()
    print("Input metadata and submission template validated.", flush=True)
    train_sets, train_reference, train_quality = prepare_features("train", train, bearings)
    train_data = train_sets, train_reference, train
    y = train["label"]
    train_idx, valid_idx = train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED
    )
    holdout, _ = evaluate_split(train_data, y, train_idx, valid_idx, "Holdout")

    fold_scores = {stage: [] for stage in STAGES}
    out_of_fold = {stage: np.full(len(y), "", dtype=object) for stage in STAGES}
    split = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for number, (train_idx, valid_idx) in enumerate(split.split(train, y), start=1):
        scores, predictions = evaluate_split(
            train_data, y, train_idx, valid_idx, f"CV {number}/5"
        )
        for stage in STAGES:
            fold_scores[stage].append(scores[stage]["macro_f1"])
            out_of_fold[stage][valid_idx] = predictions[stage]

    cross_validation = {}
    for stage in STAGES:
        scores = fold_scores[stage]
        pred = out_of_fold[stage]
        if not np.isin(pred, LABELS).all():
            raise ValueError(f"Incomplete out-of-fold predictions for {stage}.")
        cross_validation[stage] = {
            "fold_macro_f1": scores,
            "mean_macro_f1": float(np.mean(scores)),
            "std_macro_f1": float(np.std(scores, ddof=1)),
            "pooled": score_predictions(y, pred, train),
        }
    selected = max(STAGES, key=lambda stage: cross_validation[stage]["mean_macro_f1"])
    print(f"Selected by mean CV Macro-F1: {selected}", flush=True)

    test_sets, test_reference, test_quality = prepare_features("test", test, bearings)
    predictions, iterations = fit_model(selected, train_data, (test_sets, test_reference, test), y)
    submission = pd.DataFrame({"id": test["id"], "label": predictions})
    validate_submission(submission, sample)
    candidate_file = ROOT / "submission.csv.tmp"
    submission.to_csv(candidate_file, index=False, lineterminator="\n")
    persisted = pd.read_csv(candidate_file, dtype={"id": str, "label": str})
    validate_submission(persisted, sample)
    if not persisted.equals(submission):
        raise ValueError("The saved submission differs from the predictions.")
    candidate_file.replace(ROOT / "submission.csv")

    results = {
        "labels": LABELS,
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "split_seed": SEED,
        "classifier_parameters": MODEL_PARAMS,
        "quality": {"train": train_quality, "test": test_quality},
        "holdout_validation": holdout,
        "five_fold_validation": cross_validation,
        "selected_stage": selected,
        "final_model_iterations": iterations,
        "submission_rows": len(persisted),
        "submission_label_counts": {
            label: int(persisted["label"].eq(label).sum()) for label in LABELS
        },
        "elapsed_seconds": round(time.perf_counter() - start, 2),
    }
    (ROOT / "round1_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Verified submission.csv with {len(persisted):,} rows. Wrote round1_results.json.", flush=True)


if __name__ == "__main__":
    main()
