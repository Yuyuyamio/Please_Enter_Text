"""Factorial test of compressor type and RPM-range exposure within shared support."""

from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment


def evaluate_factorial(data, y, v3, previous):
    machines = data[0][2]
    speeds = machines["rpm"].to_numpy()
    label = y.to_numpy()
    mount = machines["sensor_mount"].to_numpy()
    pump = machines["machine_type"].eq("pump").to_numpy()
    compressor = machines["machine_type"].eq("compressor").to_numpy()
    ceiling = int(speeds[~compressor].max())
    lower = int(speeds[compressor].min())
    cut = (lower + ceiling) // 2 + 1
    target = (speeds >= cut) & (speeds <= ceiling)
    common_low = (speeds >= lower) & (speeds < cut)
    core = np.flatnonzero(~compressor & (speeds < cut))
    held = np.flatnonzero(compressor & target)
    target_pumps = np.flatnonzero(pump & target)
    low_pairs = {}
    for row in np.flatnonzero(common_low & (pump | compressor)):
        key = (speeds[row], label[row], mount[row])
        low_pairs.setdefault(key, [[], []])[int(compressor[row])].append(row)
    remove_type, add_type = [], []
    for pump_rows, comp_rows in low_pairs.values():
        for pump_row, comp_row in zip(pump_rows, comp_rows):
            remove_type.append(pump_row)
            add_type.append(comp_row)

    can_remove = pump & (speeds < cut) & ~np.isin(np.arange(len(y)), remove_type)
    remove_speed, add_speed = [], []
    for class_name, install in sorted(set(zip(label[target_pumps], mount[target_pumps]))):
        same = (label == class_name) & (mount == install)
        below = np.flatnonzero(can_remove & same)
        above = target_pumps[same[target_pumps]]
        cost = (speeds[above, None] - speeds[below]) ** 2
        a, b = linear_sum_assignment(cost)
        if len(a) != len(above):
            raise ValueError("Not enough disjoint control rows for the RPM swap.")
        remove_speed.extend(below[b])
        add_speed.extend(above[a])

    def swap(remove, add):
        return np.sort(np.r_[np.setdiff1d(core, remove), add])

    splits = {
        "neither": core,
        "target_rpm_only": swap(remove_speed, add_speed),
        "compressor_only": swap(remove_type, add_type),
        "both": swap(remove_type + remove_speed, add_type + add_speed),
    }

    def rpm_label_mount(rows):
        return Counter(zip(speeds[rows], label[rows], mount[rows]))

    histogram = Counter(zip(label[core], mount[core]))
    if set(remove_speed) & set(remove_type) or len(remove_speed) != len(target_pumps):
        raise ValueError("Type and RPM interventions must use disjoint replacements.")
    for name, rows in splits.items():
        if (len(rows) != len(core) or len(np.unique(rows)) != len(core)
                or np.intersect1d(rows, held).size or Counter(zip(label[rows], mount[rows])) != histogram):
            raise ValueError(f"Unbalanced factorial cell {name}.")
    if (rpm_label_mount(splits["neither"]) != rpm_label_mount(splits["compressor_only"])
            or rpm_label_mount(splits["target_rpm_only"]) != rpm_label_mount(splits["both"])):
        raise ValueError("Type interventions must preserve exact RPM × label × mount counts.")

    levels = {}
    predictions = {}
    actual = y.iloc[held]
    for name, rows in splits.items():
        print(f"Compressor factorial {name}: {len(rows)} training, {len(held)} held-out.", flush=True)
        prediction = v3.predict_candidates(
            v3.restrict(data, rows, previous), v3.restrict(data, held, previous),
            y.iloc[rows], previous, ("both_pairs",),
        )["both_pairs"]
        predictions[name] = prediction
        score = previous.score_predictions(actual, prediction, machines.iloc[held])
        levels[name] = {
            "macro_f1": score["macro_f1"], "healthy_f1": score["per_label_f1"]["healthy"],
            "healthy_as_misalignment": int(np.count_nonzero(actual.eq("healthy") & (prediction == "misalignment"))),
            "training_max_rpm": int(speeds[rows].max()),
            "training_compressors": int(compressor[rows].sum()),
            "train_rows_with_target_rpm": int(target[rows].sum()),
            "held_rows_with_exact_rpm_in_train": int(np.isin(speeds[held], speeds[rows]).sum()),
        }

    names = {key: idx for idx, key in enumerate(previous.LABELS)}
    observed = np.array([names[key] for key in actual])
    codes = {key: np.array([names[lab] for lab in pred]) for key, pred in predictions.items()}
    by_label = [np.flatnonzero(observed == i) for i in range(len(names))]

    def macro(code, ids):
        table = np.bincount(len(names) * observed[ids] + code[ids], minlength=len(names)**2)
        table = table.reshape(len(names), len(names))
        return float((2 * table.diagonal() / (table.sum(1) + table.sum(0))).mean())

    def effects(values):
        a, b, c, d = (values[key] for key in ("neither", "target_rpm_only", "compressor_only", "both"))
        return {
            "type_effect_without_target_rpm": c - a, "type_effect_with_target_rpm": d - b,
            "rpm_effect_without_type": b - a, "rpm_effect_with_type": d - c,
            "interaction": d - c - b + a,
        }

    observed_effects = effects({key: value["macro_f1"] for key, value in levels.items()})
    draws = {key: [] for key in observed_effects}
    random = np.random.default_rng(2077)
    for _ in range(2000):
        boot = np.concatenate([random.choice(group, len(group), replace=True) for group in by_label])
        for key, value in effects({name: macro(pred, boot) for name, pred in codes.items()}).items():
            draws[key].append(value)
    gaps = np.abs(speeds[add_speed] - speeds[remove_speed])
    return {
        "rpm_band": [cut, ceiling], "held_out_rows": len(held), "training_rows_each": len(core),
        "held_label_counts": {str(key): int(value) for key, value in actual.value_counts().items()},
        "type_swaps_exact_rpm_label_mount": len(add_type), "target_rpm_pump_swaps": len(add_speed),
        "rpm_swap_median_gap": float(np.median(gaps)), "rpm_swap_max_gap": int(gaps.max()),
        "cells": levels,
        "paired_effects": {
            key: {"macro_f1_delta": value, "paired_row_bootstrap_95pct": list(map(float, np.quantile(draws[key], [.025, .975])))}
            for key, value in observed_effects.items()
        },
        "limits": "Bootstrap resamples held-out rows only. Effects apply within shared RPM support; other type-associated covariates can move.",
    }
