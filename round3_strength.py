"""Separate synchronous rotor strength from mains interference and impulses."""

import numpy as np
import pandas as pd
from scipy import fft
from scipy.signal.windows import hann

from round1_rotor_refinement import MAINS_HZ, ORDERS, _shared_shaft_frequency
from round1_signal import POWER_FLOOR, SAMPLE_RATE, _log_power, _spectrum


BATCH_SIZE = 128


def _ridge_fit(design, centered, weights, regularization):
    transpose = design.swapaxes(1, 2)
    weighted_transpose = transpose * weights[:, None, :]
    gram = weighted_transpose @ design
    diagonal = np.arange(gram.shape[-1])
    gram[:, diagonal, diagonal] += regularization
    rhs = weighted_transpose @ centered[:, :, None]
    return np.linalg.solve(gram, rhs)[:, :, 0]


def _harmonic_projection(samples, refined, time):
    targets = refined[:, None] * ORDERS
    mains = np.broadcast_to(MAINS_HZ, (len(samples), len(MAINS_HZ)))
    separation = np.min(np.abs(targets[:, :, None] - mains[:, None, :]), axis=1)
    frequencies = np.concatenate([targets, mains], axis=1)
    angle = (2 * np.pi * frequencies.astype(np.float32))[:, None, :] * time[None, :, None]
    design = np.concatenate([np.cos(angle), np.sin(angle)], axis=2)
    # Peaks below the separation limit cannot reliably be attributed to two
    # sources in a one-second record. Leave the synchronous term identifiable.
    active = np.concatenate([np.ones_like(targets), separation >= 0.25], axis=1)
    design *= np.tile(active, (1, 2))[:, None, :]
    design -= design.mean(axis=1, keepdims=True)
    centered = samples - samples.mean(axis=1, keepdims=True)

    # Nearby stationary tones are estimable but get a small stabilizing penalty.
    penalty = np.concatenate(
        [np.full(targets.shape, 1e-5), 1e-5 + 0.015 * np.clip(1 - separation, 0, 1)], axis=1
    )
    regularization = np.tile(penalty, (1, 2)).astype(np.float32) * len(time)
    ordinary = _ridge_fit(design, centered, np.ones_like(centered), regularization)
    residual = centered - (design @ ordinary[:, :, None])[:, :, 0]
    scale = np.median(np.abs(residual - np.median(residual, axis=1, keepdims=True)), axis=1)
    cap = np.maximum(2.5 * 1.4826 * scale, 1e-6)
    huber = np.minimum(1, cap[:, None] / np.maximum(np.abs(residual), 1e-6))
    robust = _ridge_fit(design, centered, huber, regularization)
    residual = centered - (design @ robust[:, :, None])[:, :, 0]
    n_frequencies = frequencies.shape[-1]
    ordinary_power = ordinary[:, :n_frequencies] ** 2 + ordinary[:, n_frequencies:] ** 2
    robust_power = robust[:, :n_frequencies] ** 2 + robust[:, n_frequencies:] ** 2
    return ordinary_power, robust_power, residual


def _batch_features(samples, shaft_hz, window, time):
    power = _spectrum(samples, window)
    refined, _, _ = _shared_shaft_frequency(power, shaft_hz)
    ordinary, robust, residual = _harmonic_projection(samples, refined, time)
    spectrum = fft.rfft(residual * window, axis=1)
    residual_power = (2 * np.abs(spectrum) / window.sum()) ** 2
    # Measure the floor near 1X after subtracting the coherent components.
    center = np.rint(refined).astype(np.int32)
    nearby = center[:, None] + np.r_[np.arange(-9, -2), np.arange(3, 10)]
    nearby = nearby.clip(1, residual_power.shape[-1] - 1)
    local_floor = np.median(residual_power[np.arange(len(samples))[:, None], nearby], axis=1)
    low = residual_power[:, 5:115].sum(axis=1) / 1.5
    mid = residual_power[:, 115:380].sum(axis=1) / 1.5
    one_x = _log_power(robust[:, 0])
    harmonics = _log_power(robust[:, 1:3].sum(axis=1))
    mains = _log_power(robust[:, 3:].sum(axis=1))
    return pd.DataFrame({
        "strength_1x_robust_log_power": one_x,
        "strength_1x_robust_over_local_floor": one_x - _log_power(local_floor),
        "strength_1x_robust_over_2x_3x": one_x - harmonics,
        "strength_1x_robust_over_low_residual": one_x - _log_power(low),
        "strength_1x_robust_over_mid_residual": one_x - _log_power(mid),
        "strength_1x_robust_over_mains": one_x - mains,
        "strength_1x_robust_adjustment": one_x - _log_power(ordinary[:, 0]),
        "strength_residual_low_over_mid": _log_power(low) - _log_power(mid),
        "strength_residual_log_power": _log_power(np.maximum(np.square(residual).mean(axis=1), POWER_FLOOR)),
    }, dtype=np.float32)


def extract_v3_rotor(waveforms: np.ndarray, machines: pd.DataFrame) -> pd.DataFrame:
    """Return deconfounded per-record rotor measurements in machine row order."""
    if waveforms.shape != (len(machines), SAMPLE_RATE) or len(machines) == 0:
        raise ValueError("Expected one 2048-point waveform per machine.")
    shaft_hz = machines["rpm"].to_numpy(dtype=np.float32) / 60
    if not (np.isfinite(shaft_hz) & (shaft_hz >= 2) & (shaft_hz * 3 < SAMPLE_RATE / 2 - 10)).all():
        raise ValueError("Shaft frequencies must allow extraction of the first three orders.")
    window = hann(SAMPLE_RATE, sym=False).astype(np.float32)
    time = (np.arange(SAMPLE_RATE, dtype=np.float32) - (SAMPLE_RATE - 1) / 2) / SAMPLE_RATE
    frames = []
    for start in range(0, len(machines), BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        samples = np.asarray(waveforms[batch], dtype=np.float32)
        if not np.isfinite(samples).all():
            raise ValueError(f"Non-finite waveform beginning at row {start}.")
        frames.append(_batch_features(samples, shaft_hz[batch], window, time))
    return pd.concat(frames, ignore_index=True)
