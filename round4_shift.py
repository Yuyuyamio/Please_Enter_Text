"""Whole-group shift splits and bearing error diagnostics for Round 1."""

from collections import Counter

import numpy as np
import pandas as pd


BEARING = "bearing_fault"
HEALTHY = "healthy"


def _aligned_labels(values, machines, name):
    if isinstance(values, pd.Series) and not values.index.equals(machines.index):
        raise ValueError(f"{name} must have the same index as machines.")
    aligned = np.asarray(values)
    if aligned.shape != (len(machines),) or pd.isna(aligned).any():
        raise ValueError(f"{name} must have one nonmissing value per machine.")
    return aligned


def shift_splits(machines, labels):
    """Yield positional train/validation indices for each complete group.

    The RPM tails use the empirical 20th and 80th percentile endpoints
    within each machine type, so both training and evaluation contain every
    type. The endpoints include ties. Only metadata defines the endpoints.
    """
    actual = _aligned_labels(labels, machines, "Labels")
    classes = sorted(set(actual))
    if len(classes) < 2:
        raise ValueError("Shift evaluation requires at least two classes.")
    for axis in ("machine_type", "sensor_mount"):
        group_ids = machines[axis]
        if group_ids.isna().any() or group_ids.nunique() < 2:
            raise ValueError(f"Expected at least two complete {axis} groups.")
        for group in sorted(group_ids.unique()):
            yield _holdout(axis, str(group), group_ids.eq(group).to_numpy(), actual, classes)

    thresholds = rpm_tail_thresholds(machines)
    rpm = machines["rpm"].to_numpy(dtype=float)
    low_by_row = machines["machine_type"].map({key: value["low_inclusive"] for key, value in thresholds.items()})
    high_by_row = machines["machine_type"].map({key: value["high_inclusive"] for key, value in thresholds.items()})
    print(f"  Within-type RPM thresholds: {thresholds}", flush=True)
    yield _holdout("rpm", "within_type_low_20pct", rpm <= low_by_row.to_numpy(), actual, classes)
    yield _holdout("rpm", "within_type_high_20pct", rpm >= high_by_row.to_numpy(), actual, classes)


def rpm_tail_thresholds(machines):
    """Return the inclusive, metadata-only RPM cutoffs for each machine type."""
    thresholds = {}
    for machine_type, rows in machines.groupby("machine_type", sort=True, observed=True):
        rpm = rows["rpm"].to_numpy(dtype=float)
        if not np.isfinite(rpm).all() or len(np.unique(rpm)) < 3:
            raise ValueError(f"Expected at least three distinct finite RPM values for {machine_type}.")
        low = float(np.quantile(rpm, 0.2, method="lower"))
        high = float(np.quantile(rpm, 0.8, method="higher"))
        if low >= high:
            raise ValueError(f"RPM holdout tails overlap for {machine_type}.")
        thresholds[str(machine_type)] = {"low_inclusive": low, "high_inclusive": high}
    return thresholds


def _holdout(axis, group, held_out, actual, classes):
    train_idx = np.flatnonzero(~held_out)
    valid_idx = np.flatnonzero(held_out)
    if len(train_idx) + len(valid_idx) != len(actual) or np.intersect1d(train_idx, valid_idx).size:
        raise ValueError(f"{axis} {group} does not partition the machine rows.")
    train_support = Counter(actual[train_idx])
    valid_support = Counter(actual[valid_idx])
    missing = [label for label in classes if not train_support[label] or not valid_support[label]]
    if missing:
        raise ValueError(f"Missing class support in {axis} {group}: {missing}.")
    print(
        f"  Shift {axis}={group}: train={len(train_idx)} valid={len(valid_idx)}; "
        f"train classes {dict(sorted(train_support.items()))}; "
        f"valid classes {dict(sorted(valid_support.items()))}",
        flush=True,
    )
    return axis, group, train_idx, valid_idx


def _bearing_counts(actual, predicted):
    is_bearing = actual == BEARING
    predicts_bearing = predicted == BEARING
    true_positives = int(np.count_nonzero(is_bearing & predicts_bearing))
    false_negatives = int(np.count_nonzero(is_bearing & ~predicts_bearing))
    false_positives = int(np.count_nonzero(~is_bearing & predicts_bearing))
    bearing_to_healthy = int(np.count_nonzero(is_bearing & (predicted == HEALTHY)))
    healthy_to_bearing = int(np.count_nonzero((actual == HEALTHY) & predicts_bearing))
    support = true_positives + false_negatives
    predicted_support = true_positives + false_positives
    f1_denominator = support + predicted_support
    return {
        "rows": len(actual),
        "bearing_support": support,
        "predicted_bearing": predicted_support,
        "true_positives": true_positives,
        "false_negatives": false_negatives,
        "false_positives": false_positives,
        "bearing_to_healthy": bearing_to_healthy,
        "healthy_to_bearing": healthy_to_bearing,
        "healthy_bearing_pair_errors": bearing_to_healthy + healthy_to_bearing,
        "f1": 2 * true_positives / f1_denominator if f1_denominator else 0.0,
        "precision": true_positives / predicted_support if predicted_support else 0.0,
        "recall": true_positives / support if support else 0.0,
    }


def bearing_diagnostics(labels, predictions, machines):
    """Count bearing misses and false alarms globally and per observed mount."""
    actual = _aligned_labels(labels, machines, "Labels")
    predicted = _aligned_labels(predictions, machines, "Predictions")
    mounts = machines["sensor_mount"]
    if mounts.isna().any():
        raise ValueError("Bearing diagnostics require a mount for every row.")
    by_mount = {}
    for mount in sorted(mounts.unique()):
        selected = mounts.eq(mount).to_numpy()
        by_mount[str(mount)] = _bearing_counts(actual[selected], predicted[selected])
    return {**_bearing_counts(actual, predicted), "by_mount": by_mount}
