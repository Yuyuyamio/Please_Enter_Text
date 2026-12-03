"""Short, phase-free attack and decay features for vibration ring-downs."""

import numpy as np
import pandas as pd
from scipy import fft, ndimage, signal

from round1_signal import SAMPLE_RATE


BANDS = ((405, 970), (420, 640), (635, 955))
HALF_WIDTHS = (3, 7, 15)
BATCH_SIZE = 256
BLOCKS = 16
EDGE = 64


def _band_energy(spectrum, gains):
    analytic = np.zeros((len(spectrum), SAMPLE_RATE), dtype=np.complex64)
    analytic[:, :spectrum.shape[1]] = spectrum * gains * 2
    return np.abs(fft.ifft(analytic, axis=1)) ** 2


def _attack_decay(energy, centers, radius):
    integrated = np.pad(np.cumsum(energy, axis=1, dtype=np.float64), ((0, 0), (1, 0)))
    a, b, c, d = (integrated[:, centers + step * radius] for step in (-3, -1, 1, 3))
    pre, middle, post = (np.maximum(delta, 0.0) for delta in (b - a, c - b, d - c))
    floor = np.maximum(energy.mean(axis=1, keepdims=True) * (2 * radius), 1e-10)
    log_mid = np.log(middle + 0.03 * floor)
    attack = log_mid - np.log(pre + 0.03 * floor)
    decay = log_mid - np.log(post + 0.03 * floor)
    shape = np.maximum(np.minimum(attack, decay), 0.0)
    return shape * np.minimum(np.sqrt(middle / floor), 3.0)


def _batch(waves, taper, filters, centers):
    coeff = fft.rfft((waves - waves.mean(axis=1, keepdims=True)) * taper, axis=1)
    nearby = ndimage.uniform_filter1d(np.abs(coeff) ** 2, size=33, axis=1)
    # Mild whitening attenuates strong tones while preserving local energy variation.
    coeff /= np.maximum(nearby, 1e-8) ** 0.25
    broad, low, high = (_band_energy(coeff, band) for band in filters)
    features = {}
    for radius in HALF_WIDTHS:
        wide, lower, upper = (_attack_decay(band, centers, radius) for band in (broad, low, high))
        maxima = wide.reshape(len(waves), BLOCKS, -1).max(axis=-1)
        ranked = np.sort(maxima, axis=1)
        simultaneous = np.minimum(lower, upper)
        shifted = np.minimum(lower, np.roll(upper, 533, axis=1))
        features[f"tr_{radius}_strong_blocks_mean"] = ranked[:, -3:].mean(axis=1)
        features[f"tr_{radius}_median_block"] = np.median(maxima, axis=1)
        features[f"tr_{radius}_excess"] = np.maximum(maxima - 0.75, 0).mean(axis=1)
        features[f"tr_{radius}_band_coincidence"] = simultaneous.mean(axis=1) - shifted.mean(axis=1)
        features[f"tr_{radius}_shared_top"] = np.sort(
            simultaneous.reshape(len(waves), BLOCKS, -1).max(axis=-1), axis=1
        )[:, -3:].mean(axis=1)
    return pd.DataFrame(features, dtype=np.float32)


def extract_transient_features(waveforms, machines):
    """Measure localized attack and decay in broad and sub-band energy."""
    if waveforms.shape != (len(machines), SAMPLE_RATE) or not len(machines):
        raise ValueError("Waveform length or row count does not match machine metadata.")
    freq = fft.rfftfreq(SAMPLE_RATE, 1 / SAMPLE_RATE)
    filters = [np.clip(np.minimum((freq - lo) / 36, (hi - freq) / 36), 0, 1).astype(np.float32)
               for lo, hi in BANDS]
    taper = signal.windows.tukey(SAMPLE_RATE, alpha=0.12).astype(np.float32)
    centers = np.arange(EDGE, SAMPLE_RATE - EDGE)
    blocks = []
    for first in range(0, len(waveforms), BATCH_SIZE):
        section = np.asarray(waveforms[first:first + BATCH_SIZE], dtype=np.float32)
        if not np.isfinite(section).all():
            raise ValueError(f"Non-finite waveform near row {first}.")
        blocks.append(_batch(section, taper, filters, centers))
    return pd.concat(blocks, ignore_index=True)
