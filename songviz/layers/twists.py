"""Per-song twists for the space theme, switched on with --fx (comma list):

route      a navigation route drawing itself across the whole song, ship marker and waypoint readouts
glitch     signal glitches on strong kicks: slice displacement, RGB split, scanlines, a frequency readout
bloom      neon rose-curve flowers opening on drops (big) and every 8 bars (small)
fracture   cracks shooting out from the centre on drops, shards flying off
blackhole  the planet becomes a black hole with an accretion disk; warp stars fall inward
converge   each bar, lines draw in from the edges and meet in the centre on the next downbeat

Like every layer, pure functions of the frame index with per-event seeded randomness.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from ..palette import rgb
from .album import INTRO
from .motion import BarClock, draw_partial, ease
from .space import Planet, biggest_drop, mono_font

FX = ("route", "glitch", "bloom", "fracture", "blackhole", "converge")


def _chaikin(p: np.ndarray, n: int = 3) -> np.ndarray:
    """Corner-cutting smoothing of an open polyline."""
    for _ in range(n):
        q, r = p[:-1] * 0.75 + p[1:] * 0.25, p[:-1] * 0.25 + p[1:] * 0.75
        p = np.vstack([p[:1], np.stack([q, r], axis=1).reshape(-1, 2), p[-1:]])
    return p


class Route:
    """The Wanderer: a planned route (faint dashes) across the screen, travelled over the song; the
    travelled part glows, waypoints light up as they are reached, a ship marker leads with a readout."""

    trail = False
    N = 9

    def __init__(self, ctx, seed: int = 17):
        self.ctx = ctx
        W, H = ctx.W, ctx.H
        rng = np.random.default_rng([seed, 1])
        xs = np.linspace(0.07, 0.93, self.N) * W
        ys = np.clip(0.55 + np.cumsum(rng.uniform(-0.2, 0.2, self.N)), 0.25, 0.85) * H
        self.way = np.stack([xs, ys], axis=1)
        self.path = _chaikin(self.way)
        seg = np.hypot(*np.diff(self.path, axis=0).T)
        self.s = np.concatenate([[0.0], np.cumsum(seg)]) / seg.sum()        # arc length 0..1 per point
        self.way_s = [float(self.s[np.argmin(np.hypot(*(self.path - w).T))]) for w in self.way]
        self.t0, self.t1 = INTRO * ctx.fps, ctx.f.n_frames * 0.93
        self.font = mono_font(int(20 * ctx.s))

    def draw(self, d, i: int):
        ctx, s = self.ctx, self.ctx.s
        x = min(1.0, max(0.0, (i - self.t0) / (self.t1 - self.t0)))
        col = ctx.palette.at(0.6, i / ctx.fps) * 0.5 + 255 * 0.5
        for k in range(0, len(self.path) - 1, 3):                          # the planned route
            d.line([tuple(self.path[k]), tuple(self.path[k + 1])], fill=rgb(col, 0.4), width=max(1, int(2 * s)))
        if x <= 0:
            return
        draw_partial(d, self.path, x, fill=rgb(col, 0.85), width=max(2, int(3 * s)))
        for k, (w, ws) in enumerate(zip(self.way, self.way_s)):
            on = ws <= x
            r = (7 if on else 5) * s
            d.polygon([(w[0], w[1] - r), (w[0] + r, w[1]), (w[0], w[1] + r), (w[0] - r, w[1])],
                      fill=rgb((255, 255, 255), 0.95) if on else None, outline=rgb(col, 0.6), width=max(1, int(2 * s)))
        j = int(np.searchsorted(self.s, x).clip(1, len(self.path) - 1))
        p, q = self.path[j - 1], self.path[j]
        a = math.atan2(q[1] - p[1], q[0] - p[0])
        u = (x - self.s[j - 1]) / max(1e-9, self.s[j] - self.s[j - 1])
        hx, hy = p + (q - p) * u
        r = 16 * s
        tri = [(hx + math.cos(a + o) * r * m, hy + math.sin(a + o) * r * m) for o, m in ((0, 1.2), (2.5, 0.8), (-2.5, 0.8))]
        d.polygon(tri, fill=rgb((255, 255, 255)))
        pulse = 1 + 1.5 * float(ctx.f.beat[i])
        d.ellipse((hx - 2 * r * pulse, hy - 2 * r * pulse, hx + 2 * r * pulse, hy + 2 * r * pulse),
                  outline=rgb(col, 0.5), width=max(1, int(2 * s)))
        reached = sum(ws <= x for ws in self.way_s)
        d.text((hx + 2.6 * r, hy - 2.6 * r), f"WAYPOINT {reached}/{self.N}", font=self.font, fill=rgb(col, 0.9))


class Glitch:
    """Ghost Frequency: on some strong kicks and every drop the picture tears for a few frames (bands
    slide sideways, colour channels split) and a stray readout flickers; faint scanlines throughout."""

    FRAMES = 5
    WORDS = ("1420.405 MHz", "SIGNAL LOST", "NO CARRIER", "ECHO ? ECHO ?", "UNKNOWN SOURCE")

    def __init__(self, ctx, seed: int = 19):
        self.ctx = ctx
        f = ctx.f
        drops = {d for d, _ in f.drops or []}
        self.hits = sorted({int(b) for b in f.beat_frames if b < len(f.beat) and f.beat[int(b)] >= 0.8
                            and np.random.default_rng([seed, int(b)]).random() < 0.3} | drops)
        self.seed = seed
        self.font = mono_font(int(34 * ctx.s))
        lines = np.ones((ctx.H, 1, 1), np.float32)
        lines[::4] = 0.9
        self.scan = lines

    def overlay(self, img: Image.Image, i: int):
        ctx = self.ctx
        k = np.searchsorted(self.hits, i, side="right") - 1
        hit = self.hits[k] if k >= 0 else None
        a = np.asarray(img).astype(np.float32) * self.scan
        if hit is not None and i - hit < self.FRAMES and i >= INTRO * ctx.fps:
            rng = np.random.default_rng([self.seed, hit, i - hit])
            H, W = a.shape[:2]
            amp = (1 - (i - hit) / self.FRAMES) * 0.05 * W
            for _ in range(int(rng.integers(4, 9))):                         # sliding bands
                y0 = int(rng.integers(0, H - 8))
                h = int(rng.integers(6, max(8, H // 10)))
                a[y0:y0 + h] = np.roll(a[y0:y0 + h], int(rng.uniform(-amp, amp)), axis=1)
            sh = max(1, int(amp * 0.4))                                       # RGB split
            a[..., 0] = np.roll(a[..., 0], sh, axis=1)
            a[..., 2] = np.roll(a[..., 2], -sh, axis=1)
            out = Image.fromarray(a.clip(0, 255).astype(np.uint8))
            d = ImageDraw.Draw(out)
            word = self.WORDS[int(np.random.default_rng([self.seed, hit]).integers(len(self.WORDS)))]
            x, y = rng.uniform(0.08, 0.6) * W, rng.uniform(0.25, 0.75) * H
            d.text((x, y), word, font=self.font, fill=rgb(ctx.palette.colors[0] * 0.4 + 255 * 0.6))
            img.paste(out)
            return
        img.paste(Image.fromarray(a.astype(np.uint8)))


class Bloom:
    """Uncharted Bloom: rose curves (r = cos kθ) drawing themselves open and turning, three nested with
    different petal counts; big on drops, smaller every 8 bars."""

    LIFE = 2.6

    def __init__(self, ctx, seed: int = 23):
        self.ctx = ctx
        clock = BarClock(ctx.f)
        fpbar = clock.frames_per_beat * 4
        ev = {int(d): 1.0 for d, _ in ctx.f.drops or []}
        k = 1
        while clock.anchor + 8 * k * fpbar < ctx.f.n_frames:
            b = int(clock.anchor + 8 * k * fpbar)
            if b > INTRO * ctx.fps and all(abs(b - e) > ctx.fps * 2 for e in ev):
                ev[b] = 0.55
            k += 1
        self.events = sorted(ev.items())
        self.seed = seed
        th = np.linspace(0, math.pi, 400)
        self.roses = [(p, np.cos(p * th), th) for p in (5, 7, 3)]

    def draw(self, d, i: int):
        ctx = self.ctx
        M = min(ctx.W, ctx.H)
        for b, size in self.events:
            x = (i - b) / (self.LIFE * ctx.fps)
            if not 0 <= x < 1:
                continue
            spin = np.random.default_rng([self.seed, b]).uniform(0, 2 * math.pi) + x * 0.8
            fade = 1 - ease("in_cubic", x)
            for n, (petals, r, th) in enumerate(self.roses):
                R = ease("out_back", x / 0.5) * 0.42 * M * size * (1 - 0.22 * n)
                pts = np.stack([ctx.cx + R * r * np.cos(th + spin), ctx.cy + R * r * np.sin(th + spin)], axis=1)
                col = ctx.palette.at(n / 3 + x * 0.3, i / ctx.fps)
                draw_partial(d, pts, ease("out_cubic", x / 0.45), fill=rgb(col, fade), width=max(2, int(3 * ctx.s)))


class Fracture:
    """Fractured Star: on drops (not the hyperspace jump) jagged cracks shoot out from the centre in a
    blink, glow and fade, while shards tumble outward."""

    LIFE = 1.6
    trail = False

    def __init__(self, ctx, seed: int = 29):
        self.ctx = ctx
        big = biggest_drop(ctx.f)
        self.drops = [d for d, _ in ctx.f.drops or [] if d != big]
        R = math.hypot(ctx.W, ctx.H) * 0.55
        self.cracks, self.shards = {}, {}
        for d in self.drops:
            rng = np.random.default_rng([seed, d])
            cr = []
            for a in np.linspace(0, 2 * math.pi, int(rng.integers(7, 12)), endpoint=False) + rng.uniform(0, 1):
                pts, r = [(ctx.cx, ctx.cy)], 0.0
                while r < R:
                    r += rng.uniform(0.05, 0.1) * R
                    a += rng.uniform(-0.3, 0.3)
                    pts.append((ctx.cx + r * math.cos(a), ctx.cy + r * math.sin(a)))
                cr.append(pts)
            self.cracks[d] = cr
            self.shards[d] = rng.uniform(size=(28, 4))                        # angle, speed, spin, size

    def draw(self, dr, i: int):
        ctx, s = self.ctx, self.ctx.s
        M = min(ctx.W, ctx.H)
        for d in self.drops:
            x = (i - d) / (self.LIFE * ctx.fps)
            if not 0 <= x < 1:
                continue
            fade = (1 - x) ** 1.4
            grow = ease("out_cubic", x / 0.1)
            col = ctx.palette.at(0.8, i / ctx.fps)
            for pts in self.cracks[d]:
                draw_partial(dr, pts, grow, fill=rgb(col, fade), width=max(3, int(10 * s * (1 - x))))
                draw_partial(dr, pts, grow, fill=rgb((255, 255, 255), fade), width=max(1, int(3 * s)))
            e = ease("out_cubic", x)
            for a, v, w, z in self.shards[d]:
                a *= 2 * math.pi
                r = e * (0.25 + 0.6 * v) * M
                px, py = ctx.cx + r * math.cos(a), ctx.cy + r * math.sin(a)
                size, rot = (8 + 22 * z) * s, w * 10 + x * (4 + 8 * w)
                tri = [(px + size * math.cos(rot + o), py + size * math.sin(rot + o)) for o in (0, 2.3, 4.1)]
                dr.polygon(tri, fill=rgb(col * 0.5 + 255 * 0.5, fade), outline=rgb((255, 255, 255), fade))


class BlackHole(Planet):
    """Event Threshold: the planet as a black hole: a black disc rimmed by a photon ring, and a tilted
    accretion disk whose far side glows behind the hole and near side crosses in front of it."""

    def __init__(self, ctx, ring):
        super().__init__(ctx, ring)
        self.tex = np.zeros_like(self.tex)

    def _disk(self, d, i, front: bool):
        ctx = self.ctx
        R = self.ring.radius(i)
        bass = float(ctx.f.beat[i])
        for n in range(6):
            w, h = R * (1.5 + 0.22 * n), R * (0.3 + 0.045 * n)
            col = np.array([255, 170 - 18 * n, 80 + 10 * n], float) * 0.5 + ctx.palette.at(n / 6, i / ctx.fps) * 0.5
            box = (ctx.cx - w, ctx.cy - h, ctx.cx + w, ctx.cy + h)
            width = max(2, int((7 - n + 4 * bass) * ctx.s))
            if front:
                d.arc(box, 0, 180, fill=rgb(col, 1 - n * 0.1), width=width)
            else:
                d.ellipse(box, outline=rgb(col, 1 - n * 0.1), width=width)

    def draw(self, d, i: int):
        super().draw(d, i)
        self._disk(d, i, front=False)

    def overlay(self, img: Image.Image, i: int):
        super().overlay(img, i)
        self._disk(ImageDraw.Draw(img), i, front=True)


class Converge:
    """Signal Convergence: each bar a fan of lines draws in from the screen edges toward the centre,
    meeting on the next downbeat with a ring pulse there."""

    trail = False
    LINES = 14

    def __init__(self, ctx, seed: int = 31):
        self.ctx, self.seed = ctx, seed
        self.clock = BarClock(ctx.f)

    def _edges(self, k):
        W, H = self.ctx.W, self.ctx.H
        rng = np.random.default_rng([self.seed, k])
        out = []
        for u in rng.uniform(0, 2 * (W + H), self.LINES):                   # points around the frame
            out.append((u, 0) if u < W else (W, u - W) if u < W + H else (W - (u - W - H), H) if u < 2 * W + H
                       else (0, H - (u - 2 * W - H)))
        return out

    def draw(self, d, i: int):
        ctx = self.ctx
        bar = self.clock.bar(i)
        if i < INTRO * ctx.fps or bar < 0:
            return
        k, x = int(bar), bar - int(bar)
        col = ctx.palette.at(k * 0.17 % 1, i / ctx.fps)
        grow = ease("in_out_cubic", x / 0.9) * 0.93
        r = 6 * ctx.s
        for ex, ey in self._edges(k):
            draw_partial(d, [(ex, ey), (ctx.cx, ctx.cy)], grow, fill=rgb(col, 0.9), width=max(2, int(4 * ctx.s)))
            if grow > 0:                                                     # the signal's bright leading tip
                tx, ty = ex + (ctx.cx - ex) * grow, ey + (ctx.cy - ey) * grow
                d.ellipse((tx - r, ty - r, tx + r, ty + r), fill=rgb((255, 255, 255)))
        if x < 0.3 and k > 0:                                                # last bar's lines meet: pulse
            y = x / 0.3
            R = ease("out_cubic", y) * 0.35 * min(ctx.W, ctx.H)
            d.ellipse((ctx.cx - R, ctx.cy - R, ctx.cx + R, ctx.cy + R), outline=rgb(col, 1 - y), width=max(2, int(5 * ctx.s)))
