"""Extract shaft orders and bearing-envelope features from Factory Doctor signals."""

import numpy as np
import pandas as pd
from scipy import fft, signal


SAMPLE_RATE = 2048
FFT_LENGTH = 4 * SAMPLE_RATE
BIN_HZ = SAMPLE_RATE / FFT_LENGTH
BATCH_SIZE = 384
POWER_FLOOR = 1e-12
SHAFT_ORDERS = np.r_[np.arange(1, 11), [0.5, 1.5, 2.5]]
ORDER_NAMES = [*(f"{order}x" for order in range(1, 11)), "0p5x", "1p5x", "2p5x"]
BEARING_FREQUENCIES = ("bpfo_order", "bpfi_order", "bsf_order", "ftf_order")


def _log_power(power):
    return np.log10(np.maximum(power, POWER_FLOOR))


def _spectrum(samples, window):
    centered = samples - samples.mean(axis=1, keepdims=True)
    coefficients = fft.rfft(centered * window, n=FFT_LENGTH, axis=1)
    return (2.0 * np.abs(coefficients) / window.sum()) ** 2


def _spectral_lines(power, target_hz, *, extra_tolerance_hz=0.0):
    """Return peak, integrated line power, and peak-to-floor contrast."""
    # The zero-padded grid interpolates the spectrum. The original bin
    # spacing is still 1 Hz, and the reference RPM has a 0.5% tolerance.
    line_width_hz = 0.75 + 0.005 * target_hz + extra_tolerance_hz
    floor_start_hz = line_width_hz + 2.0
    floor_end_hz = floor_start_hz + 5.0
    half_width_bins = int(np.ceil(floor_end_hz.max() / BIN_HZ))
    offsets = np.arange(-half_width_bins, half_width_bins + 1)
    center_bins = np.rint(target_hz / BIN_HZ).astype(np.int32)
    bins = center_bins[..., None] + offsets
    valid = (bins > 0) & (bins < power.shape[-1])
    distance_hz = np.abs(bins * BIN_HZ - target_hz[..., None])
    powers = power[np.arange(len(power))[:, None, None], bins.clip(0, power.shape[-1] - 1)]

    in_line = valid & (distance_hz <= line_width_hz[..., None])
    line_power = np.where(in_line, powers, 0)
    peak = line_power.max(axis=-1)
    energy = line_power.sum(axis=-1) * BIN_HZ / 1.5  # Hann noise bandwidth

    in_floor = valid & (distance_hz >= floor_start_hz[..., None])
    in_floor &= distance_hz <= floor_end_hz[..., None]
    # One-sided floor samples suffice near the DC and Nyquist boundaries.
    floor = np.nanmedian(np.where(in_floor, powers, np.nan), axis=-1)
    return peak, energy, _log_power(peak) - _log_power(floor)


def _shaft_features(samples, shaft_hz, window):
    power = _spectrum(samples, window)
    targets = shaft_hz[:, None] * SHAFT_ORDERS
    peak, energy, contrast = _spectral_lines(power, targets)
    log_peak = _log_power(peak)
    log_energy = _log_power(energy)
    result = {}
    for index, order in enumerate(ORDER_NAMES):
        result[f"ord_{order}_log_peak"] = log_peak[:, index]
        result[f"ord_{order}_log_energy"] = log_energy[:, index]
        result[f"ord_{order}_log_peak_over_floor"] = contrast[:, index]

    high = energy[:, 3:10]
    half_orders = energy[:, 10:]
    high_sum = high.sum(axis=1)
    half_sum = half_orders.sum(axis=1)
    high_without_max = high_sum - high.max(axis=1)
    result["ord_2x_over_1x"] = log_energy[:, 1] - log_energy[:, 0]
    result["ord_3x_over_1x"] = log_energy[:, 2] - log_energy[:, 0]
    result["ord_3x_over_2x"] = log_energy[:, 2] - log_energy[:, 1]
    result["ord_high_harmonics_log_energy"] = _log_power(high_sum)
    result["ord_half_orders_log_energy"] = _log_power(half_sum)
    result["ord_high_harmonics_over_1x"] = _log_power(high_sum) - log_energy[:, 0]
    result["ord_half_orders_over_1x"] = _log_power(half_sum) - log_energy[:, 0]
    result["ord_high_without_strongest_over_1x"] = _log_power(high_without_max) - log_energy[:, 0]

    harmonic_peaks = contrast[:, 2:10] >= 1.0
    result["ord_prominent_upper_harmonics"] = harmonic_peaks.sum(axis=1)
    result["ord_prominent_half_orders"] = (contrast[:, 10:] >= 1.0).sum(axis=1)

    hum_frequencies = np.array([50.0, 100.0])
    hum_targets = np.broadcast_to(hum_frequencies, (len(power), 2))
    hum_peak, _, _ = _spectral_lines(power, hum_targets)
    for index, frequency in enumerate((50, 100)):
        result[f"ord_hum_{frequency}hz_log_peak"] = _log_power(hum_peak[:, index])
    distance_from_hum = np.min(np.abs(targets[:, :, None] - hum_frequencies), axis=2)
    for index in range(3):
        result[f"ord_{ORDER_NAMES[index]}_hum_separation_hz"] = distance_from_hum[:, index]
    return pd.DataFrame(result, dtype=np.float32)


def _envelope_features(samples, shaft_hz, geometry, window, bandpass):
    bandpassed = signal.sosfiltfilt(bandpass, samples, axis=1).astype(np.float32)
    envelope = np.abs(signal.hilbert(bandpassed, axis=1))
    power = _spectrum(envelope, window)

    bpfo, bpfi, bsf, ftf = (geometry * shaft_hz[:, None]).T
    ball = 2.0 * bsf
    targets = np.column_stack((bpfo, bpfi, ball, 2 * bpfo, 2 * bpfi, 2 * ball,
                               bpfi - shaft_hz, bpfi + shaft_hz, ball - ftf, ball + ftf))
    peak, energy, contrast = _spectral_lines(power, targets, extra_tolerance_hz=0.5)
    log_peak = _log_power(peak)
    log_energy = _log_power(energy)
    result = {}
    names = (
        "bpfo", "bpfi", "ball", "bpfo_2nd", "bpfi_2nd", "ball_2nd",
        "bpfi_lower_sideband", "bpfi_upper_sideband", "ball_lower_sideband", "ball_upper_sideband",
    )
    for index, name in enumerate(names):
        result[f"env_{name}_log_peak"] = log_peak[:, index]
        result[f"env_{name}_log_peak_over_floor"] = contrast[:, index]

    result["env_strongest_fault_log_peak"] = log_peak[:, :3].max(axis=1)
    result["env_strongest_fault_log_peak_over_floor"] = contrast[:, :3].max(axis=1)
    total_envelope_power = power[:, 1:].sum(axis=1) * BIN_HZ / 1.5
    result["env_fault_peak_energy_over_total"] = log_energy[:, :3].max(axis=1) - _log_power(total_envelope_power)
    result["env_bandpassed_log_power"] = _log_power(np.square(bandpassed).mean(axis=1))
    envelope_mean = envelope.mean(axis=1)
    envelope_power = np.square(envelope).mean(axis=1)
    result["env_log_fluctuation_over_power"] = _log_power(envelope.var(axis=1)) - _log_power(envelope_power)
    result["env_peak_over_mean"] = envelope.max(axis=1) / np.maximum(envelope_mean, 1e-6)
    return pd.DataFrame(result, dtype=np.float32)


def extract_signal_features(
    waveforms: np.ndarray, machines: pd.DataFrame, bearing_orders: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return order and envelope features in the same order as the input rows."""
    if waveforms.shape != (len(machines), SAMPLE_RATE) or len(machines) == 0:
        raise ValueError("Expected one 2048-sample vibration row per machine.")
    shaft_hz = machines["rpm"].to_numpy(dtype=np.float32) / 60.0
    if not np.isfinite(shaft_hz).all() or not ((shaft_hz > 0) & (10 * shaft_hz < SAMPLE_RATE / 2)).all():
        raise ValueError("Machine RPM must be finite and its first ten orders must be in range.")
    by_bearing = bearing_orders.set_index("bearing_model", verify_integrity=True)
    geometry = by_bearing.reindex(machines["bearing_model"])[list(BEARING_FREQUENCIES)].to_numpy(dtype=np.float32)
    if not np.isfinite(geometry).all() or not (geometry > 0).all():
        raise ValueError("Each machine needs valid fault orders for its bearing model.")
    if (2 * (geometry[:, :3] * [1, 1, 2]).max(axis=1) * shaft_hz >= SAMPLE_RATE / 2).any():
        raise ValueError("Bearing fault harmonics must be below the Nyquist frequency.")

    window = signal.windows.hann(SAMPLE_RATE, sym=False).astype(np.float32)
    bandpass = signal.butter(4, (400, 1000), btype="bandpass", fs=SAMPLE_RATE, output="sos")
    order_batches = []
    envelope_batches = []
    for start in range(0, len(machines), BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        samples = np.asarray(waveforms[batch], dtype=np.float32)
        if not np.isfinite(samples).all():
            raise ValueError(f"Nonfinite vibration sample in the batch starting at row {start}.")
        order_batches.append(_shaft_features(samples, shaft_hz[batch], window))
        envelope_batches.append(_envelope_features(samples, shaft_hz[batch], geometry[batch], window, bandpass))

    return pd.concat(order_batches, ignore_index=True), pd.concat(envelope_batches, ignore_index=True)
