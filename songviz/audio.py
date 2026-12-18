"""Audio loading and per-video-frame feature extraction.

Everything the renderer needs is computed once up front, so any frame can be
rendered independently (which is what lets us render chunks in parallel).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import soundfile as sf

N_FFT = 4096          # spectrum window (good bass resolution)
BEAT_FFT = 2048       # shorter window for kick detection (better timing)
WAVE_WIN = 2048       # samples shown by the waveform layer per frame
WAVE_POINTS = 512     # WAVE_WIN is averaged down to this many points
BATCH = 256           # frames per FFT batch (bounds memory use)


@dataclass
class Features:
    fps: int
    sr: int
    duration: float          # whole song, even when n_frames is cut short by a preview
    n_frames: int
    spectrum: np.ndarray     # (n, bands) smoothed band levels, 0..1
    peaks: np.ndarray        # (n, bands) falling peak-hold levels, 0..1
    beat: np.ndarray         # (n,) kick pulse envelope, 0..1
    beat_frames: np.ndarray  # frame indices of every kick in the song (also past a preview's end)
    rms: np.ndarray          # (n,) loudness, ~0..1.5
    wave: np.ndarray         # (n, WAVE_POINTS) waveform snippet, -1..1
    tau: np.ndarray          # (n,) "motion clock": runs faster on beats/loud parts
    bpm: float = 0.0         # estimated tempo (0 = unknown)
    key: str = ""            # estimated key, e.g. "A minor"
    drops: list = None       # [(frame, strength)] of the song's drops, whole song, time order


def load_audio(path) -> tuple[np.ndarray, int]:
    """Load any file libsndfile understands (WAV 16/24/32-bit, FLAC, ...) as mono float32."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return data.mean(axis=1), sr


def band_edges(sr: int, n_fft: int, n_bands: int, fmin=30.0, fmax=16000.0) -> np.ndarray:
    """Log-spaced FFT bin edges; every band gets at least one bin."""
    fmax = min(fmax, sr / 2 * 0.95)
    bins = np.round(np.geomspace(fmin, fmax, n_bands + 1) * n_fft / sr).astype(int)
    for k in range(1, len(bins)):
        bins[k] = max(bins[k], bins[k - 1] + 1)
    return np.minimum(bins, n_fft // 2)


def _moving_avg(x: np.ndarray, w: int) -> np.ndarray:
    xp = np.pad(x, (w // 2, w - 1 - w // 2), mode="edge")
    return np.convolve(xp, np.ones(w) / w, mode="valid")


def detect_beats(low: np.ndarray, fps: int) -> tuple[np.ndarray, np.ndarray]:
    """Kick detection: positive flux of low-band energy against an adaptive threshold.

    Returns (pulse envelope, beat frame indices).
    """
    n = len(low)
    level = np.log1p(10 * low / (np.percentile(low, 95) + 1e-12))
    flux = np.maximum(0.0, np.diff(level, prepend=level[0]))
    w = max(3, int(fps))
    mean = _moving_avg(flux, w)
    std = np.sqrt(np.maximum(0.0, _moving_avg(flux ** 2, w) - mean ** 2))
    thr = mean + 1.2 * std + 0.05
    min_gap = max(1, int(0.22 * fps))

    beats, strength = [], []
    last = -min_gap
    for i in range(1, n - 1):
        f = flux[i]
        if f > thr[i] and f >= flux[i - 1] and f >= flux[i + 1] and i - last >= min_gap:
            beats.append(i)
            strength.append(float(np.clip(f / (thr[i] * 1.5), 0.45, 1.0)))
            last = i

    pulse = np.zeros(n, dtype=np.float32)
    hits = np.zeros(n, dtype=np.float32)
    hits[beats] = strength
    decay = 0.80 ** (30.0 / fps)
    prev = 0.0
    for i in range(n):
        prev = max(hits[i], prev * decay)
        pulse[i] = prev
    return pulse, np.array(beats, dtype=int)


def detect_bpm(y: np.ndarray, sr: int, hop: int = 512) -> float:
    """Tempo from the autocorrelation of the onset envelope (log-energy flux), 60–200 BPM.

    A log-normal prior around 120 BPM breaks the usual half/double-tempo tie.
    """
    n = len(y) // hop
    if n < 16:
        return 0.0
    e = np.log1p(1000 * (y[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
    env = np.maximum(0.0, np.diff(e))
    env -= env.mean()
    ac = np.fft.irfft(np.abs(np.fft.rfft(env, 2 * len(env))) ** 2)[:len(env)]
    fr = sr / hop
    lags = np.arange(max(1, int(fr * 60 / 200)), min(len(ac) - 1, int(fr * 60 / 60) + 1))
    if len(lags) < 3:
        return 0.0
    bpms = 60 * fr / lags
    score = ac[lags] * np.exp(-0.5 * (np.log2(bpms / 120) / 0.9) ** 2)
    k = int(np.argmax(score))
    lag = float(lags[k])
    if 0 < k < len(lags) - 1:  # parabolic refinement between integer lags
        a, b, c = ac[lags[k] - 1], ac[lags[k]], ac[lags[k] + 1]
        if a - 2 * b + c < 0:
            lag += 0.5 * (a - c) / (a - 2 * b + c)
    return 60 * fr / lag


NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_KMAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KMIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def detect_key(y: np.ndarray, sr: int, n_fft: int = 8192) -> str:
    """Musical key: whole-song chroma matched against Krumhansl-Schmuckler profiles."""
    n = len(y) // n_fft
    if n < 1:
        return ""
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    use = (freqs >= 55) & (freqs <= 2000)
    pc = (np.round(12 * np.log2(freqs[use] / 16.3516)) % 12).astype(int)
    win = np.hanning(n_fft).astype(np.float32)
    chroma = np.zeros(12)
    for s in range(0, n, 64):
        seg = y[s * n_fft:min(n, s + 64) * n_fft].reshape(-1, n_fft)
        mag = np.abs(np.fft.rfft(seg * win, axis=1))[:, use].sum(axis=0)
        chroma += np.bincount(pc, weights=mag, minlength=12)
    if chroma.sum() <= 0:
        return ""
    best, name = -2.0, ""
    for t in range(12):
        c = np.roll(chroma, -t)
        for prof, mode in ((_KMAJ, "major"), (_KMIN, "minor")):
            r = np.corrcoef(c, prof)[0, 1]
            if r > best:
                best, name = r, f"{NOTES[t]} {mode}"
    return name


def find_drops(rms: np.ndarray, beat_frames: np.ndarray, fps: int, duration: float,
               min_gap: float = 12.0, start: float = 4.5, end: float = 12.0) -> list[tuple[int, float]]:
    """(frame, strength) of the song's drops, in time order: kicks where the loudness jumps most
    versus the 4 s before, at least `min_gap` s apart, about one per 25 s. Skips the first `start`
    and last `end` seconds (album intro/outro), where effects would be hidden."""
    rms = rms.astype(np.float64)
    before = np.convolve(rms, np.ones(4 * fps) / (4 * fps), mode="full")[:len(rms)]
    now = np.convolve(rms, np.ones(fps // 2) / (fps // 2), mode="full")[fps // 2 - 1:][:len(rms)]
    beats = [int(b) for b in beat_frames if start * fps <= b < len(rms) - end * fps]
    score = sorted(((now[b] - before[max(0, b - 1)], b) for b in beats), reverse=True)
    picked: list[tuple[int, float]] = []
    for s, b in score:
        if s <= 0.15 or len(picked) == max(1, int(duration / 25)):
            break
        if all(abs(b - p) >= min_gap * fps for p, _ in picked):
            picked.append((b, float(s)))
    return sorted(picked)


def _smooth_spectrum(v: np.ndarray, fps: int) -> tuple[np.ndarray, np.ndarray]:
    """Fast attack / slow release so bars bounce instead of jittering, plus falling peak caps."""
    attack = 1 - (1 - 0.75) ** (30.0 / fps)
    decay = 0.80 ** (30.0 / fps)
    fall = 0.015 * 30.0 / fps
    out = np.empty_like(v)
    peaks = np.empty_like(v)
    s = np.zeros(v.shape[1], dtype=v.dtype)
    p = np.zeros_like(s)
    for i in range(len(v)):
        x = v[i]
        s = np.where(x > s, s + attack * (x - s), np.maximum(x, s * decay))
        p = np.maximum(s, p - fall)
        out[i] = s
        peaks[i] = p
    return out, peaks


def analyze(path, fps: int = 30, n_bands: int = 64, max_seconds: float | None = None) -> Features:
    # max_seconds (preview) analyses the whole song and trims afterwards, so levels, beats,
    # BPM/key and the auto-mode schedule match the full render exactly.
    y, sr = load_audio(path)
    duration = len(y) / sr
    n = max(1, int(round(duration * fps)))

    # Window centred on the middle of each video frame.
    centers = (((np.arange(n) + 0.5) / fps) * sr).astype(np.int64)
    pad = N_FFT // 2
    yp = np.pad(y, (pad, pad + N_FFT)).astype(np.float32)
    view = np.lib.stride_tricks.sliding_window_view(yp, N_FFT)

    win = np.hanning(N_FFT).astype(np.float32)
    bwin = np.hanning(BEAT_FFT).astype(np.float32)
    edges = band_edges(sr, N_FFT, n_bands)
    lo_b = max(1, int(round(20 * BEAT_FFT / sr)))
    hi_b = max(lo_b + 1, int(round(150 * BEAT_FFT / sr)) + 1)
    bh, wh = BEAT_FFT // 2, WAVE_WIN // 2

    bands = np.empty((n, n_bands), dtype=np.float32)
    low = np.empty(n, dtype=np.float64)
    rms = np.empty(n, dtype=np.float32)
    wave = np.empty((n, WAVE_POINTS), dtype=np.float32)

    for s in range(0, n, BATCH):
        seg = view[centers[s:s + BATCH]]
        m = len(seg)
        mag = np.abs(np.fft.rfft(seg * win, axis=1))
        cs = np.concatenate([np.zeros((m, 1), mag.dtype), np.cumsum(mag, axis=1)], axis=1)
        bands[s:s + m] = (cs[:, edges[1:]] - cs[:, edges[:-1]]) / np.diff(edges)

        mid = seg[:, pad - bh:pad + bh]
        bmag = np.abs(np.fft.rfft(mid * bwin, axis=1))
        low[s:s + m] = bmag[:, lo_b:hi_b].sum(axis=1)
        rms[s:s + m] = np.sqrt(np.mean(mid ** 2, axis=1))
        wave[s:s + m] = seg[:, pad - wh:pad + wh].reshape(m, WAVE_POINTS, -1).mean(axis=2)

    # Spectrum → 0..1 levels. A +3 dB/octave tilt keeps the highs visible.
    centers_hz = np.sqrt(edges[1:] * np.maximum(edges[:-1], 1)) * sr / N_FFT
    db = 20 * np.log10(bands + 1e-10) + 3 * np.log2(centers_hz / 1000.0)
    top = 0.6 * np.percentile(db, 99) + 0.4 * np.percentile(db, 97, axis=0)
    rng_db = 42.0
    v = np.clip((db - (top - rng_db)) / rng_db, 0, 1) ** 1.4
    vp = np.pad(v, ((0, 0), (1, 1)), mode="edge")
    v = (0.2 * vp[:, :-2] + 0.6 * vp[:, 1:-1] + 0.2 * vp[:, 2:]).astype(np.float32)
    spectrum, peaks = _smooth_spectrum(v, fps)

    beat, beat_frames = detect_beats(low, fps)

    rms_n = np.clip(rms / (np.percentile(rms, 95) + 1e-9), 0, 1.5)
    rms_n = _moving_avg(rms_n, max(1, fps // 6)).astype(np.float32)

    g = np.percentile(np.abs(wave), 99.9) + 1e-9
    wave = (np.tanh(1.4 * wave / g) / np.tanh(1.4)).astype(np.float16)

    tau = np.cumsum((0.6 + 3.0 * beat + 0.8 * rms_n) / fps).astype(np.float32)

    m = min(n, max(1, int(round(max_seconds * fps)))) if max_seconds else n
    return Features(fps=fps, sr=sr, duration=duration, n_frames=m,
                    spectrum=spectrum[:m], peaks=peaks[:m], beat=beat[:m], beat_frames=beat_frames,
                    rms=rms_n[:m], wave=wave[:m], tau=tau[:m], bpm=detect_bpm(y, sr), key=detect_key(y, sr),
                    drops=find_drops(rms_n, beat_frames, fps, duration))
