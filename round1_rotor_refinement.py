"""Measure coherent shaft vibration and the signal that remains after removing it."""

import numpy as np
import pandas as pd
from scipy.signal.windows import hann

from round1_signal import BIN_HZ, POWER_FLOOR, SAMPLE_RATE, _log_power, _spectral_lines, _spectrum


ORDERS = np.array([1, 2, 3], dtype=np.float32)
MAINS_HZ = np.array([50.0, 100.0], dtype=np.float32)
SLICES = 4
BATCH_SIZE = 256


def _interpolated_peaks(power, targets):
    width = 0.005 * targets + 0.45
    center = np.rint(targets / BIN_HZ).astype(np.int32)
    half_width = int(np.ceil(width.max() / BIN_HZ)) + 1
    bins = center[..., None] + np.arange(-half_width, half_width + 1)
    in_window = np.abs(bins * BIN_HZ - targets[..., None]) <= width[..., None]
    rows = np.arange(len(power))[:, None]
    local_power = power[rows[..., None], bins]
    peak_offset = np.argmax(np.where(in_window, local_power, -np.inf), axis=-1)
    peaks = np.take_along_axis(bins, peak_offset[..., None], axis=-1)[..., 0]

    left = _log_power(power[rows, peaks - 1])
    middle = _log_power(power[rows, peaks])
    right = _log_power(power[rows, peaks + 1])
    curvature = left - 2 * middle + right
    shift = np.zeros_like(middle)
    np.divide(0.5 * (left - right), curvature, out=shift, where=curvature < -1e-7)
    return (peaks + np.clip(shift, -0.5, 0.5)) * BIN_HZ


def _shared_shaft_frequency(power, tachometer_hz):
    targets = tachometer_hz[:, None] * ORDERS
    peaks = _interpolated_peaks(power, targets)
    candidates = peaks / ORDERS
    _, _, contrast = _spectral_lines(power, targets)
    from_mains = np.abs(peaks[..., None] - MAINS_HZ).min(axis=-1)

    # A mains peak can appear exactly at an expected shaft order. Let the
    # other orders and tachometer support the estimate in that case.
    line_weight = np.clip((contrast - 0.7) / 2.3, 0, 1)
    clean_weight = np.clip((from_mains - 0.8) / 2.2, 0, 1)
    weights = line_weight * clean_weight
    tolerance = 0.005 * tachometer_hz + 0.02
    delta = np.clip(candidates - tachometer_hz[:, None], -tolerance[:, None], tolerance[:, None])
    adjustment = (weights * delta).sum(axis=1) / (0.08 + weights.sum(axis=1))
    return tachometer_hz + adjustment, candidates, weights


def _fit_sinusoid(samples, cosine, sine):
    # Center each regressor along with the data to fit an intercept. The
    # two regressors need not be orthogonal over an incomplete revolution.
    samples = samples - samples.mean(axis=-1, keepdims=True)
    cosine = cosine - cosine.mean(axis=-1, keepdims=True)
    sine = sine - sine.mean(axis=-1, keepdims=True)
    cc = np.square(cosine).mean(axis=-1)
    ss = np.square(sine).mean(axis=-1)
    cs = (cosine * sine).mean(axis=-1)
    xc = (samples * cosine).mean(axis=-1)
    xs = (samples * sine).mean(axis=-1)
    determinant = np.maximum(cc * ss - cs * cs, POWER_FLOOR)
    c = (ss * xc - cs * xs) / determinant
    s = (cc * xs - cs * xc) / determinant
    variance = np.square(samples).mean(axis=-1)
    explained = np.clip(c * xc + s * xs, 0, variance)
    return c, s, explained, variance


def _batch_features(samples, shaft_hz, window, time):
    power = _spectrum(samples, window)
    refined, candidates, weights = _shared_shaft_frequency(power, shaft_hz)
    phase = (2 * np.pi * refined.astype(np.float32))[:, None] * time
    cosine = np.cos(phase)
    sine = np.sin(phase)
    c, s, explained, variance = _fit_sinusoid(samples, cosine, sine)
    amplitude = np.hypot(c, s)
    residual = np.maximum(variance - explained, POWER_FLOOR)
    shape = (-1, SLICES, SAMPLE_RATE // SLICES)
    segment_c, segment_s, _, _ = _fit_sinusoid(
        samples.reshape(shape), cosine.reshape(shape), sine.reshape(shape)
    )
    segment_amplitude = np.hypot(segment_c, segment_s)
    segment_mean = np.maximum(segment_amplitude.mean(axis=1), 1e-6)
    phasor_mean = np.hypot(segment_c.mean(axis=1), segment_s.mean(axis=1))
    upper_peaks, _, _ = _spectral_lines(power, refined[:, None] * ORDERS[1:])
    log_amplitude_power = _log_power(np.square(amplitude))
    log_upper_peaks = _log_power(upper_peaks)
    broadband_floor = np.median(power[:, int(120 / BIN_HZ) : int(350 / BIN_HZ)], axis=1)
    hum_peak, _, _ = _spectral_lines(power, np.broadcast_to(MAINS_HZ, (len(power), 2)))

    return pd.DataFrame({
        "rot_shaft_relative_offset": (refined - shaft_hz) / shaft_hz,
        "rot_1x_2x_shaft_disagreement_hz": np.abs(candidates[:, 0] - candidates[:, 1]),
        "rot_1x_3x_shaft_disagreement_hz": np.abs(candidates[:, 0] - candidates[:, 2]),
        "rot_shaft_support_weight": weights.sum(axis=1),
        "rot_1x_mains_separation_hz": np.abs(refined[:, None] - MAINS_HZ).min(axis=1),
        "rot_1x_coherent_log_power": log_amplitude_power,
        "rot_1x_explained_variance": explained / np.maximum(variance, POWER_FLOOR),
        "rot_residual_log_power": _log_power(residual),
        "rot_1x_over_residual": _log_power(explained) - _log_power(residual),
        "rot_1x_segment_phase_coherence": phasor_mean / segment_mean,
        "rot_1x_segment_amplitude_cv": segment_amplitude.std(axis=1) / segment_mean,
        "rot_1x_segment_min_over_max": segment_amplitude.min(axis=1) / np.maximum(
            segment_amplitude.max(axis=1), 1e-6
        ),
        "rot_1x_over_2x_3x_geometric_mean": log_amplitude_power - log_upper_peaks.mean(axis=1),
        "rot_1x_over_broadband_floor": log_amplitude_power - _log_power(broadband_floor),
        "rot_1x_over_mains": log_amplitude_power - _log_power(hum_peak.max(axis=1)),
        "rot_1x_speed_squared_normalized_log_power": log_amplitude_power - 4 * np.log10(refined),
    }, dtype=np.float32)


def extract_rotor_refinement(
    waveforms: np.ndarray, machines: pd.DataFrame
) -> pd.DataFrame:
    """Extract per-record rotor evidence in input order, using bounded batches."""
    if waveforms.shape != (len(machines), SAMPLE_RATE) or len(machines) == 0:
        raise ValueError("Expected one 2048-sample vibration row per machine.")
    shaft_hz = machines["rpm"].to_numpy(dtype=np.float32) / 60
    if not (np.isfinite(shaft_hz) & (shaft_hz >= 2) & (shaft_hz * 3 < SAMPLE_RATE / 2 - 10)).all():
        raise ValueError("Shaft frequencies must allow interpolation of the first three orders.")

    window = hann(SAMPLE_RATE, sym=False).astype(np.float32)
    time = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    batches = []
    for first in range(0, len(machines), BATCH_SIZE):
        batch = slice(first, first + BATCH_SIZE)
        samples = np.asarray(waveforms[batch], dtype=np.float32)
        if not np.isfinite(samples).all():
            raise ValueError(f"Nonfinite vibration sample in the batch starting at row {first}.")
        batches.append(_batch_features(samples, shaft_hz[batch], window, time))
    return pd.concat(batches, ignore_index=True)
