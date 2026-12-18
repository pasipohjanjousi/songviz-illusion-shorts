from __future__ import annotations

import numpy as np

from ..palette import rgb


class Waveform:
    """Glowing oscilloscope line. `y`/`amp` are fractions of the frame height."""

    def __init__(self, ctx, y: float = 0.88, amp: float = 0.06, width: float = 3.0,
                 x0: float = 0.04, x1: float = 0.96):
        self.ctx = ctx
        W, H, s = ctx.W, ctx.H, ctx.s
        self.y, self.amp = y * H, amp * ctx.M
        self.width = max(1, int(width * s))
        n = ctx.f.wave.shape[1]
        self.xs = np.linspace(x0 * W, x1 * W, n)
        # Taper the ends so the line fades into the edges.
        e = np.linspace(0, 1, n)
        self.taper = np.clip(np.minimum(e, 1 - e) * 8, 0, 1)
        self.segments = 24

    def draw(self, d, i: int):
        ctx = self.ctx
        t = i / ctx.fps
        w = ctx.f.wave[i].astype(np.float32)
        w = np.convolve(np.pad(w, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        ys = self.y - w * self.taper * self.amp * (1 + 0.25 * float(ctx.f.beat[i]))
        pts = np.stack([self.xs, ys], axis=1)
        n = len(pts)
        cols = ctx.palette.at(np.linspace(0, 1, self.segments), t + 7)
        bright = 0.7 + 0.3 * min(1.0, float(ctx.f.rms[i]))
        for k in range(self.segments):
            a = k * (n - 1) // self.segments
            b = (k + 1) * (n - 1) // self.segments + 1
            seg = [tuple(p) for p in pts[a:b]]
            d.line(seg, fill=rgb(cols[k] * 0.6 + 255 * 0.4, bright), width=self.width, joint="curve")
