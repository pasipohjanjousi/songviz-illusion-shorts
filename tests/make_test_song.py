"""Synthetic test song: a kick every 0.5 s, a bass line, a sweeping lead and hi-hats."""
import numpy as np
import soundfile as sf


def make_song(path, seconds=8.0, sr=44100, kick_every=0.5, subtype="PCM_24"):
    t = np.arange(int(seconds * sr)) / sr
    y = np.zeros_like(t)
    kicks = np.arange(0.25, seconds, kick_every)
    for k in kicks:
        i = int(k * sr)
        n = min(int(0.25 * sr), len(t) - i)
        tt = np.arange(n) / sr
        freq = 45 + 90 * np.exp(-tt * 30)
        y[i:i + n] += 0.9 * np.sin(2 * np.pi * np.cumsum(freq) / sr) * np.exp(-tt * 12)
    y += 0.15 * np.sin(2 * np.pi * 110 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.5 * t))
    sweep = 300 * (2 ** (t / seconds * 4))       # 300 Hz → 4.8 kHz
    y += 0.12 * np.sin(2 * np.pi * np.cumsum(sweep) / sr)
    rng = np.random.default_rng(0)
    for h in np.arange(0.0, seconds, kick_every / 2):
        i = int(h * sr)
        n = min(int(0.04 * sr), len(t) - i)
        y[i:i + n] += 0.05 * rng.standard_normal(n) * np.exp(-np.arange(n) / sr * 80)
    y = y / np.abs(y).max() * 0.9
    stereo = np.stack([y, y * 0.95], axis=1)
    sf.write(str(path), stereo, sr, subtype=subtype)
    return kicks


def make_plucks(path, seconds=8.0, sr=44100, every=0.5):
    """No kick drum: plucked notes (220-880 Hz) every `every` s, like an acoustic/ambient track."""
    t = np.arange(int(seconds * sr)) / sr
    y = 0.05 * np.sin(2 * np.pi * 330 * t)  # soft pad
    notes = [220.0, 277.18, 329.63, 440.0, 554.37, 659.26, 880.0]
    hits = np.arange(0.25, seconds, every)
    for k, h in enumerate(hits):
        i = int(h * sr)
        n = min(int(0.4 * sr), len(t) - i)
        tt = np.arange(n) / sr
        f = notes[k % len(notes)]
        y[i:i + n] += 0.6 * (np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt)) * np.exp(-tt * 9)
    y = y / np.abs(y).max() * 0.9
    sf.write(str(path), np.stack([y, y], axis=1), sr, subtype="PCM_16")
    return hits


if __name__ == "__main__":
    import sys
    make_song(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 8.0)
