from __future__ import annotations

import math

import numpy as np

from ..palette import rgb


class Particles:
    """Starfield of glowing dots flying outward from the centre; accelerates on kicks."""

    def __init__(self, ctx, count: int = 170):
        self.ctx = ctx
        rng = np.random.default_rng(7)
        self.theta = rng.uniform(0, 2 * math.pi, count)
        self.speed = rng.uniform(0.35, 1.0, count)
        self.phase = rng.uniform(0, 1, count)
        self.size = rng.uniform(1.0, 3.0, count)
        self.r0 = 0.12 * ctx.M
        self.rmax = math.hypot(ctx.W, ctx.H) / 2

    def draw(self, d, i: int):
        ctx = self.ctx
        f, s = ctx.f, ctx.s
        t = i / ctx.fps
        beat = float(f.beat[i])
        frac = (self.phase + self.speed * float(f.tau[i]) * 0.12) % 1.0
        r = self.r0 + frac ** 1.6 * (self.rmax - self.r0)
        x = ctx.cx + r * np.cos(self.theta)
        y = ctx.cy + r * np.sin(self.theta)
        rad = self.size * s * (0.6 + 2.0 * frac) * (1 + 0.5 * beat)
        bright = np.clip(frac * 3, 0, 1) * (0.55 + 0.45 * beat)
        cols = ctx.palette.at(self.theta / (2 * math.pi), t) * 0.35 + 255 * 0.65
        for k in range(len(x)):
            rr = rad[k]
            d.ellipse((x[k] - rr, y[k] - rr, x[k] + rr, y[k] + rr), fill=rgb(cols[k], bright[k]))
