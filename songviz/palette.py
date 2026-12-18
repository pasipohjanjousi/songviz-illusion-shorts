"""Cyclic colour gradients that slowly drift over time."""
from __future__ import annotations

import numpy as np

DEFAULT_COLORS = "#ffd54a,#ff9f1c,#9d4dff,#5b1a9e"  # gold → amber → purple


def parse_color(s: str) -> tuple[int, int, int]:
    s = s.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        raise ValueError(f"not a hex colour: #{s}")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


class Palette:
    def __init__(self, colors: str = DEFAULT_COLORS, speed: float = 0.03):
        self.colors = np.array([parse_color(c) for c in colors.split(",")], dtype=np.float32)
        self.speed = speed  # gradient cycles per second

    def at(self, u, t: float) -> np.ndarray:
        """Colour(s) at gradient position u (0..1, array ok) and time t → (..., 3) float 0..255."""
        k = len(self.colors)
        if k == 1:
            return np.broadcast_to(self.colors[0], np.shape(u) + (3,)).copy()
        x = ((np.asarray(u, dtype=np.float32) + t * self.speed) % 1.0) * k
        i = np.floor(x).astype(int) % k
        f = x - np.floor(x)
        f = (f * f * (3 - 2 * f))[..., None]
        return self.colors[i] * (1 - f) + self.colors[(i + 1) % k] * f


def rgb(c, scale: float = 1.0) -> tuple[int, int, int]:
    return tuple(int(min(255, max(0, v * scale))) for v in c)


def palette_from_image(path, n: int = 4, bins: int = 18, fallback: str = DEFAULT_COLORS) -> str:
    """The cover's vivid hues as a --colors string, dominant hue first.

    Hue histogram of saturated, reasonably bright pixels (weighted by saturation x value);
    peaks at least two bins (40°) apart are the hues, keeping small accents down to 1% of the
    main one. Each hue gives its highlight and, when there's room, its body colour, all at full
    brightness except a deep last one, like the default gold/amber/purple/deep purple.
    Falls back to `fallback` (the default palette, or a theme's) for greyscale art.
    """
    img = open_art(path)
    img.thumbnail((160, 160))
    rgb_px = np.asarray(img, np.float32).reshape(-1, 3)
    hsv = np.asarray(img.convert("HSV"), np.float32).reshape(-1, 3) / 255
    keep = (hsv[:, 1] > 0.35) & (hsv[:, 2] > 0.35)
    if keep.sum() < 50:
        return fallback
    hsv, rgb_px = hsv[keep], rgb_px[keep]
    b = np.minimum((hsv[:, 0] * bins).astype(int), bins - 1)
    weight = np.bincount(b, weights=hsv[:, 1] * hsv[:, 2], minlength=bins)
    hues = []
    for k in np.argsort(weight)[::-1]:
        if weight[k] < 0.01 * weight.max() or len(hues) == n:
            break
        if all(min(abs(k - c), bins - abs(k - c)) >= 2 for c in hues):
            hues.append(int(k))

    def shade(c, level):
        return c * (level * 255 / max(float(c.max()), 1.0))

    out = []
    two = len(hues) * 2 <= n
    for j, k in enumerate(hues):
        px, v = rgb_px[b == k], hsv[b == k, 2]
        out.append(shade(np.median(px[v >= np.percentile(v, 75)], axis=0), 1.0))  # highlight
        if two:  # body colour: full brightness, except the last one, which goes deep
            out.append(shade(np.median(px, axis=0), 0.62 if j == len(hues) - 1 else 1.0))
    if not two and 1 < len(out) < n:  # always end on a deep shade (it tints the artist line)
        out.append(shade(np.median(px, axis=0), 0.62))
    if len(out) < 2:
        return fallback
    return ",".join("#" + "".join(f"{int(min(255, round(x))):02x}" for x in c) for c in out[:n])


def open_art(path):
    """An image as RGB, with a light mock-up margin (white or grey paper around a dark cover) trimmed off.
    Dark-edged art is left alone, so a faint image on black never gets cropped to its middle."""
    from PIL import Image

    img = Image.open(path).convert("RGB")
    a = np.asarray(img, np.int16)
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    border = np.median(edge, axis=0)
    paper = border.mean() >= 150 and border.max() - border.min() < 25          # light and grey: white/grey paper
    if not paper or (np.abs(edge - border).max(axis=1) < 30).mean() < 0.9:     # ... and all round the edge
        return img
    diff = np.abs(a - border).max(axis=2) > 40
    rows, cols = np.where(diff.any(axis=1))[0], np.where(diff.any(axis=0))[0]
    if len(rows) < 0.3 * a.shape[0] or len(cols) < 0.3 * a.shape[1]:
        return img
    pad = 6  # past the soft shadow edge
    box = (cols[0] + pad, rows[0] + pad, cols[-1] - pad, rows[-1] - pad)
    return img.crop(box)
