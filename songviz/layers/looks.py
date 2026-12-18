"""Extra neon looks: pulse rings, hex tunnel, aurora curtains and a 3D triangular-peaks terrain.

Ideas borrowed from PENUMBRA (github.com/penpro/MusicVisualizer); reimplemented for the
offline renderer, so everything is a pure function of the frame index.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageChops

from ..palette import rgb


def band_avg(v: np.ndarray, a: float, b: float) -> float:
    """Mean level of the spectrum slice [a, b) given as fractions of the band count."""
    n = len(v)
    return float(v[int(a * n):max(int(a * n) + 1, int(b * n))].mean())


class Rings:
    """Concentric rotating arcs; each ring follows its own slice of the spectrum."""

    def __init__(self, ctx, n: int = 6):
        self.ctx, self.n = ctx, n

    def draw(self, d, i: int):
        ctx, s = self.ctx, self.ctx.s
        f = ctx.f
        v, beat, tau = f.spectrum[i], float(f.beat[i]), float(f.tau[i])
        cols = ctx.palette.at(np.arange(self.n) / self.n, i / ctx.fps)
        for k in range(self.n):
            lvl = band_avg(v, k / self.n * 0.7, (k + 1) / self.n * 0.7)
            r = 0.075 * ctx.M * (k + 1) * (1 + 0.25 * beat) + lvl * 60 * s
            a0 = math.degrees(tau * 0.35 * (1 if k % 2 else -1)) + k * 40
            d.arc((ctx.cx - r, ctx.cy - r, ctx.cx + r, ctx.cy + r), a0, a0 + 306,
                  fill=rgb(cols[k], 0.5 + 0.5 * lvl), width=max(2, int((2 + lvl * 8) * s)))


class Tunnel:
    """Hexagons flying out of the screen centre; speed follows the music, size follows bands."""

    def __init__(self, ctx, n: int = 7):
        self.ctx, self.n = ctx, n
        self.rmax = 0.95 * max(ctx.W, ctx.H)

    def draw(self, d, i: int):
        ctx, s = self.ctx, self.ctx.s
        f = ctx.f
        v, tau = f.spectrum[i], float(f.tau[i])
        rot = tau * 0.12
        for k in range(self.n):
            z = (k / self.n + tau * 0.06) % 1.0
            lvl = band_avg(v, k / self.n * 0.5, (k + 1) / self.n * 0.5)
            r = z * z * self.rmax * (1 + 0.18 * lvl)
            if r < 4 * s:
                continue
            a = rot + np.arange(7) / 6 * 2 * math.pi
            pts = list(zip(ctx.cx + r * np.cos(a), ctx.cy + r * np.sin(a)))
            c = ctx.palette.at(z, i / ctx.fps)
            d.line(pts, fill=rgb(c, min(1.0, 0.25 + z * 1.1)), width=max(1, int((1.5 + lvl * 3) * s)),
                   joint="curve")


class Aurora:
    """Vertical light curtains rising from the lower third, one per slice of the spectrum.

    Built as a small numpy image and upscaled: the soft gradients don't need full resolution.
    """

    def __init__(self, ctx, cols: int = 80, scale: int = 4):
        self.ctx, self.cols = ctx, cols
        self.w, self.h = ctx.W // scale, ctx.H // scale
        self.base = 0.77 * self.h
        self.maxlen = 0.82 * self.h
        self.x = np.arange(self.w, dtype=np.float32)
        self.y = np.arange(self.h, dtype=np.float32)[:, None]
        nb = ctx.f.spectrum.shape[1]
        t = np.linspace(0, 1, cols)
        self.bins = np.minimum(nb - 1, (t ** 1.15 * nb * 0.8).astype(int))
        # Fine vertical "rays": smoothed noise across the width, drifted over time in paint().
        rays = np.random.default_rng(5).uniform(0, 1, self.w * 2)
        self.rays = np.convolve(rays, np.ones(5) / 5, mode="same").astype(np.float32)

    def paint(self, img: Image.Image, i: int):
        ctx = self.ctx
        tsec = i / ctx.fps
        rot = float(ctx.f.tau[i]) * 0.25
        lv = np.minimum(1.25, ctx.f.spectrum[i][self.bins] * 1.3)
        # Each curtain sways; interpolate heights and colours across the screen width.
        k = np.arange(self.cols)
        sway = (np.sin(rot * 1.2 + k * 0.35) * 0.012 + np.sin(rot * 0.5 + k * 0.13) * 0.02) * self.w
        cx = (k + 0.5) / self.cols * self.w + sway
        h = np.interp(self.x, cx, lv * self.maxlen)
        u = np.interp(self.x, cx, k / self.cols) + 0.1 * math.sin(rot * 0.3)
        col = ctx.palette.at(u, tsec)                                  # (w, 3)
        # Height profile: quick rise at the base, long fade up into the distance.
        p = (self.base - self.y) / np.maximum(h, 1)                    # (h, w), 0 at base, 1 at top
        prof = np.where(p < 0.12, p / 0.12, np.clip(1 - (p - 0.12) / 0.88, 0, 1) ** 1.6)
        prof = np.where(p < 0, 0, prof) * np.minimum(1, h / (0.05 * self.maxlen))
        off = int(rot * 6) % self.w
        ray = 0.35 + 0.65 * self.rays[off:off + self.w] ** 1.5
        a = prof[..., None] * (col * ray[:, None])[None] * 0.6
        small = Image.fromarray(a.clip(0, 255).astype(np.uint8))
        img.paste(ImageChops.lighter(img, small.resize(img.size, Image.BILINEAR)))


class Peaks:
    """Triangular-peaks terrain: an equilateral triangle lattice in perspective.

    The spectrum radiates from the centre (bass in the middle, highs at the rim), so loud
    passages rise into a glowing mountain. Drawn far to near so near faces cover far ones.
    """

    trail = False  # a filled mesh with trails just leaves ghost mountains

    NC, UMAX, VMIN, VMAX, ACT = 30, 2.8, -1.2, 1.8, 1.18

    def __init__(self, ctx):
        self.ctx = ctx
        nc = self.NC
        du = 2 * self.UMAX / (nc - 1)
        dv = du * math.sqrt(3) / 2
        self.nr = nr = int((self.VMAX - self.VMIN) / dv) + 1
        j, k = np.divmod(np.arange(nc * nr), nc)
        self.u = -self.UMAX + k * du + (j % 2) * du / 2           # odd rows shifted half a cell
        self.v = self.VMIN + j * dv
        self.r = np.hypot(self.u, self.v)
        self.ang = np.arctan2(self.v, self.u)
        rnd = np.sin(k * 127.1 + j * 311.7) * 43758.5453
        jitter = (rnd - np.floor(rnd)) * 2 - 1                     # static per-vertex jitter
        nb = ctx.f.spectrum.shape[1]
        ra = np.minimum(1, self.r / self.ACT)
        self.bin = np.clip((ra ** 1.2 * nb * 0.72 + jitter * nb * 0.06).astype(int), 0, nb - 1)
        fr = self.r / (self.ACT * 1.08)
        self.fall = np.maximum(0, 1 - fr * fr)                    # edges pinned flat
        # Perspective: plane runs back to the horizon.
        W, M = ctx.W, ctx.M
        depth = (self.v - self.VMIN) / (self.VMAX - self.VMIN)
        self.persp = 1 / (1 + depth * 1.7)
        self.px = ctx.cx + self.u * W * 0.58 * self.persp
        self.py0 = (ctx.cy + M * 0.34) + ((ctx.cy - M * 0.16) - (ctx.cy + M * 0.34)) * depth
        self.hs = M * 0.56 * self.persp
        self.fade = 0.3 + 0.7 * self.persp
        # Triangles far→near; the diagonal alternates with row parity to keep them equilateral.
        tris = []
        for jj in range(nr - 2, -1, -1):
            for ii in range(nc - 1):
                a = jj * nc + ii
                b, c, e = a + 1, a + nc, a + nc + 1
                tris += [(a, b, c), (b, e, c)] if jj % 2 == 0 else [(a, b, e), (a, e, c)]
        self.tris = np.array(tris)

    def draw(self, d, i: int):
        ctx, s = self.ctx, self.ctx.s
        h = np.minimum(2.6, ctx.f.spectrum[i][self.bin] ** 1.1 * 1.4 * self.fall)
        x, y = self.px, self.py0 - h * self.hs
        cols = ctx.palette.at(self.r * 0.85 + self.ang * 0.09, i / ctx.fps)
        lw = max(1, int(s))
        for a, b, c in self.tris:
            if max(x[a], x[b], x[c]) < 0 or min(x[a], x[b], x[c]) > ctx.W:
                continue
            ht = (h[a] + h[b] + h[c]) / 3
            col = cols[a]
            fill = rgb(col, (0.04 + min(0.5, ht * 0.55)) * self.fade[a])
            edge = rgb(col + (255 - col) * min(0.5, ht * 0.5), (0.10 + min(0.72, ht * 0.85)) * self.fade[a])
            d.polygon(((x[a], y[a]), (x[b], y[b]), (x[c], y[c])), fill=fill, outline=edge, width=lw)
        # Glowing nodes on the peaks, plus vertical "laser" streaks on the tallest.
        for k in np.nonzero(h > 0.55)[0]:
            rr = max(1.0, 1.2 * s) * (0.6 + h[k])
            d.ellipse((x[k] - rr, y[k] - rr, x[k] + rr, y[k] + rr), fill=rgb((255, 255, 255), min(1, h[k])))
            if h[k] > 0.9:
                ty = y[k] - (50 + h[k] * 150) * s * self.persp[k]
                d.line((x[k], y[k], x[k], ty), fill=rgb(cols[k], 0.4 * min(1, h[k])), width=lw)
