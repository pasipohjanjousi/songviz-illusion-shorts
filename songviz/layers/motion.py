"""Motion-graphics helpers: easing, a musical bar clock, self-drawing lines, shape morphs, text decode.

All pure functions of their inputs, so layers built on them stay pure functions of the frame index.
"""
from __future__ import annotations

import math

import numpy as np


def ease(name: str, x: float) -> float:
    """Easing curve on 0..1 (clamped): linear, in_cubic, out_cubic, in_out_cubic, out_back, out_elastic."""
    x = min(1.0, max(0.0, x))
    if name == "in_cubic":
        return x ** 3
    if name == "out_cubic":
        return 1 - (1 - x) ** 3
    if name == "in_out_cubic":
        return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2
    if name == "out_back":
        c = 1.70158
        return 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2
    if name == "out_elastic":
        return x if x in (0.0, 1.0) else 2 ** (-10 * x) * math.sin((x * 10 - 0.75) * 2 * math.pi / 3) + 1
    return x


class BarClock:
    """Beat and bar position of any frame, from the song's tempo, anchored on its first strong kick.

    `beat(i)` counts beats since the anchor (fractional; negative before it), `bar(i)` bars (4/4).
    """

    def __init__(self, f):
        self.fps = f.fps
        self.frames_per_beat = 60.0 / (f.bpm if 40 <= f.bpm <= 240 else 120.0) * f.fps
        strong = [int(b) for b in f.beat_frames if b < len(f.beat) and f.beat[b] >= 0.6]
        self.anchor = strong[0] if strong else (int(f.beat_frames[0]) if len(f.beat_frames) else 0)

    def beat(self, i: int) -> float:
        return (i - self.anchor) / self.frames_per_beat

    def bar(self, i: int) -> float:
        return self.beat(i) / 4


def polygon(n: int, r: float, cx: float = 0.0, cy: float = 0.0, rot: float = -math.pi / 2) -> np.ndarray:
    """Closed regular n-gon (n >= 24 reads as a circle) as an (n+1, 2) array, first point repeated."""
    a = rot + np.arange(n + 1) * 2 * math.pi / n
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], axis=1)


def resample(points: np.ndarray, n: int) -> np.ndarray:
    """n points evenly spaced along a polyline (by arc length)."""
    p = np.asarray(points, float)
    seg = np.hypot(*np.diff(p, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], axis=1)


def morph(a: np.ndarray, b: np.ndarray, x: float, n: int = 96) -> np.ndarray:
    """Shape a at x=0 to shape b at x=1: both outlines resampled to n points, then interpolated."""
    return resample(a, n) * (1 - x) + resample(b, n) * x


def draw_partial(d, points, frac: float, fill, width: int = 1):
    """Draw a polyline up to `frac` (0..1) of its length: the line-drawing-itself effect."""
    p = np.asarray(points, float)
    if frac <= 0 or len(p) < 2:
        return
    seg = np.hypot(*np.diff(p, axis=0).T)
    total, goal, out = seg.sum(), min(1.0, frac) * seg.sum(), [tuple(p[0])]
    run = 0.0
    for k, L in enumerate(seg):
        if run + L >= goal:
            u = (goal - run) / L if L else 0.0
            out.append(tuple(p[k] + (p[k + 1] - p[k]) * u))
            break
        out.append(tuple(p[k + 1]))
        run += L
    if total > 0:
        d.line(out, fill=fill, width=width, joint="curve")


GLYPHS = "!<>-_/\\[]{}=+*^?#01ΔΣΛΞΨ"


def decode(text: str, x: float, seed: int) -> str:
    """Text resolving left to right from scrambled glyphs; x 0..1. Spaces stay spaces."""
    done = int(round(min(1.0, max(0.0, x)) * len(text)))
    out = []
    for k, ch in enumerate(text):
        if k < done or ch == " ":
            out.append(ch)
        else:
            h = (seed * 2654435761 + k * 40503) & 0xFFFFFFFF
            out.append(GLYPHS[h % len(GLYPHS)])
    return "".join(out)
