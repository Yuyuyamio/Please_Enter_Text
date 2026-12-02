"""Soft bearing-specialist routing with frozen operating-point safeguards."""

import numpy as np


def _ramp(values, lower, upper):
    return np.clip((values - lower) / (upper - lower), 0.0, 1.0)


def apply_bearing_gate(base_prob, specialist_prob, mounts, label_order, policy):
    """Adjust healthy versus bearing_fault decisions and preserve other decisions.

    specialist_prob is a vector of conditional bearing_fault probabilities
    from a binary model trained on healthy and bearing_fault. A stronger
    specialist is allowed on motor_base to target weak bearing signatures.
    All thresholds and weights are fixed before held-out scoring.
    """
    if policy not in ("soft", "soft_base"):
        raise ValueError(f"Unknown bearing policy: {policy}")

    labels = np.asarray(label_order)
    base = np.asarray(base_prob, dtype=float)
    specialist = np.asarray(specialist_prob, dtype=float)
    mounts = np.asarray(mounts)
    if labels.ndim != 1 or len(set(labels.tolist())) != len(labels):
        raise ValueError("Label order must be a one-dimensional list of unique labels.")
    if not {"healthy", "bearing_fault"}.issubset(labels.tolist()):
        raise ValueError("Label order must contain healthy and bearing_fault.")
    if base.ndim != 2 or base.shape[1] != len(labels):
        raise ValueError("Base probabilities must have one column per label.")
    if specialist.shape != (len(base),) or mounts.shape != (len(base),):
        raise ValueError("Specialist probabilities and mounts must match the base rows.")
    if (not np.isfinite(base).all() or not np.isfinite(specialist).all()
            or np.any((base < 0) | (base > 1))
            or np.any((specialist < 0) | (specialist > 1))
            or not np.allclose(base.sum(axis=1), 1.0, rtol=0, atol=1e-5)):
        raise ValueError("Inputs must be valid probabilities.")

    healthy_index = np.flatnonzero(labels == "healthy").item()
    bearing_index = np.flatnonzero(labels == "bearing_fault").item()
    healthy = base[:, healthy_index]
    bearing = base[:, bearing_index]
    pair_mass = healthy + bearing
    weaker_support = np.minimum(healthy, bearing)
    conditional = np.divide(bearing, pair_mass, out=np.zeros_like(bearing), where=pair_mass > 0)

    base_choice = base.argmax(axis=1)
    inside_pair = (base_choice == healthy_index) | (base_choice == bearing_index)
    motor_base = mounts == "motor_base"
    mount_weight = np.where(motor_base, 0.82, 0.55 if policy == "soft" else 0.0)
    ambiguity = 1.0 - np.abs(conditional - 0.5)
    weight = mount_weight * ambiguity * _ramp(pair_mass, 0.55, 0.80)
    weight *= _ramp(weaker_support, 0.03, 0.12)

    adjusted = conditional + weight * (specialist - conditional)
    winner = np.where(adjusted > 0.5, bearing_index, healthy_index)
    other_classes = np.ones(len(labels), dtype=bool)
    other_classes[[healthy_index, bearing_index]] = False
    outside = base[:, other_classes].max(axis=1, initial=0.0)
    winner_probability = pair_mass * np.maximum(adjusted, 1.0 - adjusted)
    can_use_specialist = inside_pair & (weight > 0) & (adjusted != 0.5) & (winner_probability > outside)
    return labels[np.where(can_use_specialist, winner, base_choice)]
