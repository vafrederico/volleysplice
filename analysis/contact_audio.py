"""Contact-oriented acoustic features on a source-aligned 10 Hz grid.

Decode mono PCM at 16 kHz. Preserve the media timeline including any leading delay
and gaps, for example with ffmpeg's aresample=16000:async=1:first_pts=0 filter.
"""
from __future__ import annotations

import numpy as np


SAMPLE_RATE = 16_000
TICK_HZ = 10
_HOP = 80  # 5 ms
_WINDOW = 400  # 25 ms
_FFT = 512
_PER_TICK = SAMPLE_RATE // TICK_HZ // _HOP
_BAND_EDGES = (0, 125, 250, 500, 1000, 2000, 4000, 8000)
_BAND_NAMES = tuple(f"{a}_{b}hz" for a, b in zip(_BAND_EDGES, _BAND_EDGES[1:]))
FEATURE_NAMES = tuple(
    f"{measure}_{band}" for measure in ("mean_db", "peak_db", "contrast_db", "rise_db")
    for band in _BAND_NAMES
) + ("rms_db", "peak_db", "crest_db", "peak_flux", "mean_flux", "peak_flux_contrast",
     "peak_centroid_khz", "peak_offset_s")


def _db(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.maximum(power, 1e-10))


def _baseline(x: np.ndarray) -> np.ndarray:
    """A local median rejects isolated impacts and follows changes in ambient noise."""
    padded = np.pad(x, ((10, 10), (0, 0)), mode="reflect")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, 21, axis=0), axis=-1)


def contact_features(pcm: np.ndarray, ticks: int) -> np.ndarray:
    """Return float32 [ticks, 36], with row i centered at i/10 seconds.

    In each 100 ms bin, pool twenty short spectra and their positive differences
    from 15 ms earlier. The median reference is centered, for offline use.
    """
    samples = np.asarray(pcm, dtype=np.float32)
    if samples.ndim != 1 or not np.isfinite(samples).all() or ticks < 0:
        raise ValueError("Expected finite mono PCM and a nonnegative tick count")
    out = np.zeros((ticks, len(FEATURE_NAMES)), dtype=np.float32)
    if ticks == 0:
        return out
    delay = 3
    left = _WINDOW // 2 + (_PER_TICK // 2 + delay) * _HOP
    needed = ticks * _PER_TICK * _HOP + _WINDOW // 2
    padded = np.pad(samples[:needed], (left, max(0, needed - len(samples))))
    windows = np.lib.stride_tricks.sliding_window_view(padded, _WINDOW)[::_HOP]
    hann = np.hanning(_WINDOW).astype(np.float32)
    scale = 2 / (_FFT * np.sum(hann ** 2))
    band_bins = np.array(_BAND_EDGES[:-1]) * _FFT // SAMPLE_RATE
    freq = np.fft.rfftfreq(_FFT, 1 / SAMPLE_RATE).astype(np.float32) / 1000
    bands = len(band_bins)
    for start in range(0, ticks, 128):
        count = min(ticks - start, 128)
        batch = out[start:start + count]
        i = start * _PER_TICK
        frames = windows[i:i + count * _PER_TICK + delay]
        power = np.abs(np.fft.rfft(frames * hann, n=_FFT, axis=1)).astype(np.float32) ** 2
        power *= scale
        power[:, [0, -1]] *= .5
        energy = np.add.reduceat(power, band_bins, axis=1)
        spectra = energy[delay:].reshape(count, _PER_TICK, bands)
        batch[:, :bands] = _db(spectra.mean(axis=1))
        batch[:, bands:2*bands] = _db(spectra.max(axis=1))
        log_bands = _db(energy)
        rise = np.maximum(log_bands[delay:] - log_bands[:-delay], 0)
        batch[:, 3*bands:4*bands] = rise.reshape(count, _PER_TICK, bands).max(axis=1)

        # Spectral flux in compressed magnitude space captures a sharp change in
        # timbre even when the total energy is dominated by a steady crowd.
        mag = np.log1p(1000 * np.sqrt(power))
        flux = np.maximum(mag[delay:] - mag[:-delay], 0).mean(axis=1).reshape(count, _PER_TICK)
        peak = flux.argmax(axis=1)
        onset = power[delay + np.arange(count) * _PER_TICK + peak]
        total = spectra.sum(axis=2)
        rms_db, peak_db = _db(total.mean(axis=1)), _db(total.max(axis=1))
        batch[:, -8] = rms_db
        batch[:, -7] = peak_db
        batch[:, -6] = peak_db - rms_db
        batch[:, -5] = flux.max(axis=1)
        batch[:, -4] = flux.mean(axis=1)
        batch[:, -2] = (onset * freq).sum(axis=1) / np.maximum(onset.sum(axis=1), 1e-10)
        batch[:, -1] = np.where(batch[:, -5] > 0, (peak - _PER_TICK // 2) * _HOP / SAMPLE_RATE, 0)
    out[:, 2*bands:3*bands] = out[:, bands:2*bands] - _baseline(out[:, :bands])
    out[:, -3] = out[:, -5] - _baseline(out[:, -5:-4])[:, 0]
    return out
