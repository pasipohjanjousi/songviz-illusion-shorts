from __future__ import annotations

from ..palette import rgb


class Bars:
    """Classic spectrum bars along the bottom (bass left) with peak caps and a reflection."""

    trail = False  # trails smear bars into a solid block; the peak caps already show decay

    def __init__(self, ctx):
        self.ctx = ctx
        W, H, s = ctx.W, ctx.H, ctx.s
        self.n = ctx.f.spectrum.shape[1]
        self.x0, self.x1 = 0.06 * W, 0.94 * W
        self.base = 0.78 * H
        self.max_h = 0.40 * H
        step = (self.x1 - self.x0) / self.n
        self.step = step
        self.bw = step * 0.62
        self.cap = max(2, 4 * s)
        self.radius = min(self.bw / 2, 4 * s)

    def draw(self, d, i: int):
        ctx = self.ctx
        t = i / ctx.fps
        f = ctx.f
        v, pk = f.spectrum[i], f.peaks[i]
        cols = ctx.palette.at([k / self.n for k in range(self.n)], t)
        for k in range(self.n):
            x = self.x0 + k * self.step + (self.step - self.bw) / 2
            h = max(self.cap, float(v[k]) * self.max_h)
            c = cols[k]
            d.rounded_rectangle((x, self.base - h, x + self.bw, self.base), self.radius,
                                fill=rgb(c, 0.55 + 0.45 * float(v[k])))
            # Reflection
            d.rectangle((x, self.base + 4 * ctx.s, x + self.bw, self.base + 4 * ctx.s + h * 0.3),
                        fill=rgb(c, 0.18))
            # Peak cap
            py = self.base - float(pk[k]) * self.max_h - 3 * self.cap
            d.rectangle((x, py, x + self.bw, py + self.cap), fill=rgb(c * 0.3 + 255 * 0.7, 0.9))
