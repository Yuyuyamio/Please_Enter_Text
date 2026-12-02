"""Cross-fitted vibration features relative to comparable machine references."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


MIN_GROUP_SIZE = 30
MACHINE_GROUP = ["machine_type", "sensor_mount"]
OPERATING_GROUP = [*MACHINE_GROUP, "load_bin"]


def _operating_conditions(machines: pd.DataFrame) -> pd.DataFrame:
    load = machines["load_pct"].to_numpy(dtype=float, na_value=np.nan)
    load_bin = np.searchsorted([40, 60, 80], load, side="right")
    load_bin[~((20 <= load) & (load <= 100))] = -1
    conditions = machines[MACHINE_GROUP].astype("string").fillna("")
    return conditions.assign(load_bin=load_bin)


def _robust_statistics(
    values: np.ndarray, fallback_scale: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    lower, median, upper = np.quantile(values, [0.25, 0.5, 0.75], axis=0)
    spread = upper - lower
    magnitude = np.maximum(1.0, np.abs(median))
    if fallback_scale is None:
        fallback_scale = magnitude
    # A constant quantile band can still have informative outliers. Borrow a
    # wider group's scale in those dimensions while preserving the local center.
    usable = spread > np.maximum(magnitude * 1e-8, fallback_scale * 0.01)
    return median, np.where(usable, spread, fallback_scale)


def _standardize(
    reference: np.ndarray,
    reference_conditions: pd.DataFrame,
    values: np.ndarray,
    conditions: pd.DataFrame,
) -> np.ndarray:
    global_stats = _robust_statistics(reference)
    machine_stats = {
        key: _robust_statistics(reference[rows], global_stats[1])
        for key, rows in reference_conditions.groupby(MACHINE_GROUP, sort=False).indices.items()
        if len(rows) >= MIN_GROUP_SIZE
    }
    operating_stats = {
        key: _robust_statistics(reference[rows], machine_stats.get(key[:2], global_stats)[1])
        for key, rows in reference_conditions.groupby(OPERATING_GROUP, sort=False).indices.items()
        if key[2] >= 0 and len(rows) >= MIN_GROUP_SIZE
    }

    standardized = np.empty_like(values)
    for key, rows in conditions.groupby(OPERATING_GROUP, sort=False).indices.items():
        median, spread = operating_stats.get(key, machine_stats.get(key[:2], global_stats))
        standardized[rows] = (values[rows] - median) / spread
    return standardized


def make_reference_features(
    signal_train: pd.DataFrame,
    signal_eval: pd.DataFrame,
    machines_train: pd.DataFrame,
    machines_eval: pd.DataFrame,
    y_train: pd.Series,
    *,
    healthy_only: bool,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build robust deviations with the same stratified splits for both controls.

    An inner fold supplies each training row's reference without that row.
    Evaluation rows use the full supplied training split, with no access to
    evaluation labels or evaluation feature distributions.
    """
    if not signal_train.index.equals(machines_train.index) or not signal_train.index.equals(y_train.index):
        raise ValueError("Training signals, machine rows and labels must share the same index order.")
    if not signal_eval.index.equals(machines_eval.index):
        raise ValueError("Evaluation signals and machine rows must share the same index order.")
    if not signal_train.columns.equals(signal_eval.columns) or not signal_train.columns.is_unique:
        raise ValueError("Training and evaluation signals must share unique columns in the same order.")

    train_values = signal_train.to_numpy(dtype=np.float64)
    eval_values = signal_eval.to_numpy(dtype=np.float64)
    if not np.isfinite(train_values).all() or not np.isfinite(eval_values).all():
        raise ValueError("Reference features require finite input signals.")

    train_conditions = _operating_conditions(machines_train)
    eval_conditions = _operating_conditions(machines_eval)
    if healthy_only:
        reference_mask = y_train.eq("healthy").to_numpy()
        if reference_mask.sum() < 4:
            raise ValueError("Healthy reference fitting requires at least four healthy training rows.")
    else:
        reference_mask = np.ones(len(y_train), dtype=bool)

    standardized_train = np.empty_like(train_values)
    inner_cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=random_state)
    for fit_rows, held_out_rows in inner_cv.split(train_values, y_train):
        reference_rows = fit_rows[reference_mask[fit_rows]]
        standardized_train[held_out_rows] = _standardize(
            train_values[reference_rows],
            train_conditions.iloc[reference_rows],
            train_values[held_out_rows],
            train_conditions.iloc[held_out_rows],
        )

    standardized_eval = _standardize(
        train_values[reference_mask],
        train_conditions.iloc[reference_mask],
        eval_values,
        eval_conditions,
    )
    columns = [f"ref_{name}" for name in signal_train.columns]
    return (
        pd.DataFrame(standardized_train, index=signal_train.index, columns=columns),
        pd.DataFrame(standardized_eval, index=signal_eval.index, columns=columns),
    )
