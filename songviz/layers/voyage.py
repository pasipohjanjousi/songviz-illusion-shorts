"""Voyage theme (--theme voyage): phonk's darkness and hits with cosmic set pieces.

Lens          the background bends around the centre like light round a black hole; pulses on the 808s,
              pulls hard on drops (wraps the renderer's Background, so the looks and type stay sharp)
Gargantua     a look: black disc, photon ring, a tilted accretion disk whose far side arcs over the top,
              light spiralling in
TimeDilation  around the biggest drop the trails stretch into long smears, the colours drift apart and a
              clock slows to "T+∞" (the theme sets the per-frame trail)
DistanceHUD   light-years travelled (faster on drops) and a signal-strength meter (replaces the tach)

Per-song twists (--fx): megacomet, tendrils, shatter, ember, deeplens.
All pure functions of the frame index, with per-event seeded randomness.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from ..palette import rgb
from .album import INTRO
from .motion import BarClock, draw_partial, ease
from .phonk import letterbox, thin_font
from .space import biggest_drop, mono_font

FX = ("megacomet", "tendrils", "shatter", "ember", "deeplens")


def _decay(n: int, frames, length: float) -> np.ndarray:
    """0..1 envelope: 1 at each frame in `frames`, easing back to 0 over `length` frames."""
    env = np.zeros(n)
    for d in frames:
        d = int(d)
        k = np.arange(min(n - d, int(length)))
        if len(k):
            env[d:d + len(k)] = np.maximum(env[d:d + len(k)], (1 - k / length) ** 2)
    return env


class Lens:
    """Gravitational lensing of the background: each pixel samples from further out along its ray, most
    near the centre, so the picture bends and rings around it. Wraps a Background (same render(i))."""

    def __init__(self, ctx, bg, strength: float = 1.0):
        self.ctx, self.bg = ctx, bg
        W, H = ctx.W, ctx.H
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        dx, dy = x - ctx.cx, y - ctx.cy
        d = np.maximum(np.hypot(dx, dy), 1.0)
        R0 = 0.22 * min(W, H)
        g = R0 * R0 / (d + 0.2 * R0)
        self.gx, self.gy, self.x, self.y = dx / d * g, dy / d * g, x, y
        f = ctx.f
        self.amp = strength * (0.1 + 0.16 * np.asarray(f.beat, float)
                               + 0.55 * _decay(len(f.beat), [d for d, _ in f.drops or []], 0.7 * ctx.fps))

    def render(self, i: int) -> Image.Image:
        a = np.asarray(self.bg.render(i))
        k = float(self.amp[i])
        xs = np.clip(self.x + self.gx * k, 0, self.ctx.W - 1).astype(np.int32)
        ys = np.clip(self.y + self.gy * k, 0, self.ctx.H - 1).astype(np.int32)
        return Image.fromarray(a[ys, xs])


class Gargantua:
    """The VOYAGE cover as a look: a black hole with its photon ring, a tilted accretion disk (far side
    behind and lensed over the top, near side across the front) and particles spiralling in."""

    N = 70

    def __init__(self, ctx, seed: int = 47):
        self.ctx = ctx
        rng = np.random.default_rng(seed)
        self.p0, self.th0, self.sp = rng.uniform(0, 1, self.N), rng.uniform(0, 2 * math.pi, self.N), rng.uniform(0.15, 0.4, self.N)

    def _R(self, i):
        return 0.16 * min(self.ctx.W, self.ctx.H) * (1 + 0.04 * float(self.ctx.f.beat[i]))

    def _disk(self, d, i, front):
        ctx, R, s = self.ctx, self._R(i), self.ctx.s
        for n in range(5):
            w, h = R * (1.55 + 0.28 * n), R * (0.2 + 0.035 * n)
            col = np.array([255.0, 215 - 20 * n, 150 - 15 * n]) * 0.6 + ctx.palette.at(n / 5, i / ctx.fps) * 0.4
            box = (ctx.cx - w, ctx.cy - h, ctx.cx + w, ctx.cy + h)
            wd = max(1, int((6 - n) * s))
            if front:
                d.arc(box, 0, 180, fill=rgb(col, 1 - 0.12 * n), width=wd)
            else:
                d.ellipse(box, outline=rgb(col, 1 - 0.12 * n), width=wd)

    def draw(self, d, i: int):
        ctx, R, s = self.ctx, self._R(i), self.ctx.s
        gold = rgb(np.array([255.0, 225, 170]) * 0.7 + ctx.palette.at(0.2, i / ctx.fps) * 0.3)
        for n in range(3):                                                         # the disk's far side, lensed overhead
            w, h = R * (1.12 + 0.07 * n), R * (1.08 + 0.06 * n)
            d.arc((ctx.cx - w, ctx.cy - h, ctx.cx + w, ctx.cy + h), 180, 360, fill=gold, width=max(1, int((4 - n) * s)))
        d.ellipse((ctx.cx - 1.03 * R, ctx.cy - 1.03 * R, ctx.cx + 1.03 * R, ctx.cy + 1.03 * R), outline=rgb((255, 245, 225)),
                  width=max(2, int(3 * s)))                                        # photon ring
        self._disk(d, i, front=False)
        t = i / ctx.fps
        for p0, th0, sp in zip(self.p0, self.th0, self.sp):                        # matter spiralling in
            p = (p0 + t * sp * 0.35) % 1.0
            r = R * (3.0 - 1.9 * p)
            th = th0 + 7 * p + t * 0.6
            x, y = ctx.cx + r * math.cos(th), ctx.cy + r * math.sin(th) * 0.16
            q = (1.5 + 2.5 * p) * s
            d.ellipse((x - q, y - q, x + q, y + q), fill=rgb(gold, 0.3 + 0.7 * p))

    def overlay(self, img: Image.Image, i: int):
        ctx, R = self.ctx, self._R(i)
        d = ImageDraw.Draw(img)
        d.ellipse((ctx.cx - R, ctx.cy - R, ctx.cx + R, ctx.cy + R), fill=(0, 0, 0))
        self._disk(d, i, front=True)


class TimeDilation:
    """Around the biggest drop: the clock slows to T+∞ and the colour channels drift apart; the theme also
    stretches the trails with `trail_curve` (FrameRenderer.trail_at)."""

    BEFORE, AFTER = 1.0, 2.4  # seconds

    def __init__(self, ctx):
        self.ctx = ctx
        f, fps = ctx.f, ctx.fps
        self.d = biggest_drop(f)
        self.env = np.zeros(f.n_frames)
        if self.d is not None:
            t = (np.arange(f.n_frames) - self.d) / fps
            up = (t >= -self.BEFORE) & (t < 0)
            self.env[up] = [ease("in_cubic", 1 + x / self.BEFORE) for x in t[up]]
            down = (t >= 0) & (t < self.AFTER)
            self.env[down] = [1 - ease("in_out_cubic", x / self.AFTER) for x in t[down]]
        self.font = mono_font(int(40 * ctx.s))

    def trail_curve(self, base: float) -> np.ndarray:
        return np.maximum(base, base + (0.94 - base) * self.env)

    def overlay(self, img: Image.Image, i: int):
        e = float(self.env[i])
        if e <= 0.01:
            return
        ctx = self.ctx
        a = np.asarray(img).copy()
        k = int(e * 14 * ctx.s)
        if k:
            a[..., 0] = np.roll(a[..., 0], k, axis=1)
            a[..., 2] = np.roll(a[..., 2], -k, axis=0)
        img.paste(Image.fromarray(a))
        t = (i - self.d) / ctx.fps
        if t < 0:                                                                  # the clock slows towards the drop
            shown = (self.BEFORE + t) * (1 - 0.8 * e)
            txt = f"T+{shown:05.2f}"
        elif t < 1.0:
            txt = "T+∞"
        else:
            txt = "TIME RESTORED"
        ImageDraw.Draw(img).text((ctx.cx, letterbox(ctx) + 0.12 * ctx.H), txt, font=self.font,
                                 fill=tuple(int(255 * min(1.0, e * 1.5)) for _ in range(3)), anchor="mm")


class DistanceHUD:
    """Bottom right: light-years travelled (the loudness, integrated; drops add a jump) and a ten-bar
    signal-strength meter from the high end of the spectrum."""

    def __init__(self, ctx):
        self.ctx = ctx
        f = ctx.f
        speed = np.asarray(f.rms, float) + 3 * _decay(len(f.rms), [d for d, _ in f.drops or []], ctx.fps)
        ly = np.cumsum(speed)
        self.ly = ly / max(ly[-1], 1e-9) * f.duration * 0.25                      # ~15 light-years per minute
        hi = np.asarray(f.spectrum, float)[:, -max(1, f.spectrum.shape[1] // 5):].mean(axis=1)
        self.sig = np.clip(hi / (np.percentile(hi, 95) or 1.0), 0, 1)
        self.big, self.small = thin_font(int(44 * ctx.s)), mono_font(int(18 * ctx.s))
        self.x = ctx.W - int(0.05 * ctx.W)
        self.y = ctx.H - letterbox(ctx) - int(0.06 * ctx.H)

    def overlay(self, img: Image.Image, i: int):
        ctx, s = self.ctx, self.ctx.s
        if i < INTRO * ctx.fps * 0.8:
            return
        d = ImageDraw.Draw(img)
        d.text((self.x, self.y), f"{self.ly[i]:7.3f} LY", font=self.big, fill=(240, 240, 248), anchor="rs")
        d.text((self.x, self.y - int(58 * s)), "D I S T A N C E", font=self.small, fill=(150, 150, 165), anchor="rs")
        level = int(round(float(self.sig[i]) * 10))
        bw, gap = int(6 * s), int(4 * s)
        x0 = self.x - 10 * (bw + gap)
        base = self.y - int(80 * s)
        for n in range(10):
            h = int((6 + 2.2 * n) * s)
            col = (240, 240, 248) if n < level else (70, 70, 82)
            d.rectangle((x0 + n * (bw + gap), base - h, x0 + n * (bw + gap) + bw, base), fill=col)
        d.text((x0 - int(10 * s), base), "SIG", font=self.small, fill=(150, 150, 165), anchor="rs")


# ---- per-song twists -----------------------------------------------------------------------------------

class MegaComet:
    """BEYOND: one huge streak like the cover, growing longer bar by bar over eight bars, then again."""

    trail = False

    def __init__(self, ctx, seed: int = 53):
        self.ctx = ctx
        self.clock = BarClock(ctx.f)
        W, H = ctx.W, ctx.H
        t = np.linspace(0, 1, 200)[:, None]
        a, c, z = np.array([0.95 * W, -0.05 * H]), np.array([0.62 * W, 0.42 * H]), np.array([0.28 * W, 0.78 * H])
        self.path = (1 - t) ** 2 * a + 2 * (1 - t) * t * c + t ** 2 * z

    def draw(self, d, i: int):
        ctx, s = self.ctx, self.ctx.s
        bar = self.clock.bar(i)
        if i < INTRO * ctx.fps or bar < 0:
            return
        grow = ((bar % 8) + ease("out_cubic", bar % 1)) / 8
        n = max(2, int(grow * len(self.path)))
        pts = [tuple(p) for p in self.path[:n]]
        glow = 1 + 0.6 * float(ctx.f.beat[i])
        for m in range(1, 7):                                                      # thick and bright at the head
            part = pts[int(len(pts) * (m - 1) / 7):]
            if len(part) > 1:
                d.line(part, fill=rgb(ctx.palette.at(0.3, i / ctx.fps), min(0.6, (0.12 + 0.48 * m / 6) * glow)),
                       width=max(1, int((2 + 11 * m / 6) * s)), joint="curve")
        d.line(pts[-len(pts) // 4:], fill=rgb(ctx.palette.at(0.3, i / ctx.fps) * 0.4 + 255 * 0.6, 0.8), width=max(1, int(3 * s)), joint="curve")  # toned down: a streak, not a blade


class Tendrils:
    """THE VOID: on strong kicks, light falls from the top and branches downward like roots, then fades."""

    LIFE = 1.6
    trail = False

    def __init__(self, ctx, seed: int = 59):
        self.ctx, self.seed = ctx, seed
        f, fps = ctx.f, ctx.fps
        self.events, last = [], -1e9
        for b in f.beat_frames:
            b = int(b)
            if b < len(f.beat) and f.beat[b] >= 0.6 and b - last >= 0.9 * fps and b > INTRO * fps:
                self.events.append(b)
                last = b
        self._trees = {}

    def _tree(self, b):
        if b not in self._trees:
            W, H = self.ctx.W, self.ctx.H
            rng = np.random.default_rng([self.seed, b])
            branches = []

            def grow(x, y, a, length, depth, start):
                pts = [(x, y)]
                for _ in range(int(length / (0.025 * H))):
                    a += rng.uniform(-0.25, 0.25)
                    x, y = x + math.sin(a) * 0.025 * H, y + math.cos(a) * 0.025 * H
                    pts.append((x, y))
                    if depth < 3 and rng.random() < 0.12:
                        grow(x, y, a + rng.choice([-1, 1]) * rng.uniform(0.3, 0.7), length * 0.5, depth + 1, start + len(pts) / 40)
                branches.append((pts, depth, start))

            grow(W / 2 + rng.uniform(-0.15, 0.15) * W, 0.0, rng.uniform(-0.1, 0.1), rng.uniform(0.55, 0.8) * H, 0, 0.0)
            self._trees[b] = branches
        return self._trees[b]

    def draw(self, d, i: int):
        ctx, s = self.ctx, self.ctx.s
        for b in self.events:
            x = (i - b) / (self.LIFE * ctx.fps)
            if not 0 <= x < 1:
                continue
            fade = 1 - ease("in_cubic", x)
            for pts, depth, start in self._tree(b):
                g = ease("out_cubic", (x - start * 0.15) / 0.35)
                col = rgb(ctx.palette.at(0.4, i / ctx.fps) * 0.4 + 255 * 0.6, fade * (1 - 0.2 * depth))
                draw_partial(d, pts, g, fill=col, width=max(1, int((4 - depth) * s)))


class Shatter:
    """SIGNAL: on drops and every four bars a line of light draws in from the top left, then breaks into
    drifting shards; glitching readouts flicker beside it."""

    LIFE = 2.2
    WORDS = ("SIGNAL", "SIGNAL LOST", "NO CARRIER", "RECEIVING", "1420 MHZ")

    def __init__(self, ctx, seed: int = 61):
        self.ctx, self.seed = ctx, seed
        clock = BarClock(ctx.f)
        bar, fps = clock.frames_per_beat * 4, ctx.fps
        ev = {int(d) for d, _ in ctx.f.drops or []}
        k = 1
        while clock.anchor + 4 * k * bar < ctx.f.n_frames:
            b = int(clock.anchor + 4 * k * bar)
            if b > INTRO * fps and all(abs(b - e) > fps for e in ev):
                ev.add(b)
            k += 1
        self.events = sorted(ev)
        self.font = mono_font(int(30 * ctx.s))

    def draw(self, d, i: int):
        ctx, s, W, H = self.ctx, self.ctx.s, self.ctx.W, self.ctx.H
        for b in self.events:
            x = (i - b) / (self.LIFE * ctx.fps)
            if not 0 <= x < 1:
                continue
            rng = np.random.default_rng([self.seed, b])
            a = np.array([0.0, rng.uniform(0.05, 0.25) * H])
            z = np.array([rng.uniform(0.45, 0.6) * W, rng.uniform(0.5, 0.65) * H])
            col = rgb(ctx.palette.at(0.5, i / ctx.fps) * 0.4 + 255 * 0.6, 1 - x)
            if x < 0.25:                                                           # the line draws in
                draw_partial(d, [tuple(a), tuple(z)], ease("out_cubic", x / 0.2), fill=col, width=max(2, int(4 * s)))
                continue
            e = ease("out_cubic", (x - 0.25) / 0.75)
            normal = np.array([-(z - a)[1], (z - a)[0]]) / np.hypot(*(z - a))
            for u, side, spd, sz, rot in rng.uniform(size=(40, 5)):
                p = a + (z - a) * (0.4 + 0.6 * u) + normal * (side - 0.5) * 2 * spd * e * 0.25 * W
                p += (z - a) / np.hypot(*(z - a)) * e * spd * 0.1 * W
                q = (3 + 9 * sz) * s
                r = rot * 6 + e * 5
                d.polygon([(p[0] + q * math.cos(r + o), p[1] + q * math.sin(r + o)) for o in (0, 2.2, 4.0)], fill=col)

    def overlay(self, img: Image.Image, i: int):
        ctx = self.ctx
        for b in self.events:
            x = (i - b) / (self.LIFE * ctx.fps)
            if 0.2 <= x < 0.9 and (i // 3) % 3:                                    # flickering readout
                word = self.WORDS[int(np.random.default_rng([self.seed, b, 1]).integers(len(self.WORDS)))]
                ImageDraw.Draw(img).text((0.62 * ctx.W, 0.3 * ctx.H), word, font=self.font, fill=(220, 230, 235))


class Ember:
    """LOST: near darkness; one ember drifting with faint smoke curling up from it, and the frame sinking
    almost to black between the hits."""

    trail = False

    def __init__(self, ctx, seed: int = 67):
        self.ctx = ctx
        f = ctx.f
        self.light = np.clip(0.3 + 0.7 * np.asarray(f.beat, float) + 0.5 * _decay(len(f.beat), [d for d, _ in f.drops or []],
                                                                                    1.5 * ctx.fps), 0, 1)

    def _pos(self, i):
        t = i / self.ctx.fps
        return (self.ctx.cx + 0.12 * self.ctx.W * math.sin(t * 0.21), self.ctx.cy + 0.06 * self.ctx.H * math.sin(t * 0.33 + 1))

    def draw(self, d, i: int):
        ctx, s = self.ctx, self.ctx.s
        x, y = self._pos(i)
        t = i / ctx.fps
        for n in range(5):                                                         # smoke curls
            pts = []
            for k in range(40):
                u = k / 39
                pts.append((x + math.sin(u * 5 + t * (0.6 + 0.1 * n) + n * 1.3) * (10 + 70 * u) * s + (n - 2) * 8 * s * u,
                            y - u * 0.32 * ctx.H))
            d.line(pts, fill=rgb((200, 200, 210), 0.18), width=max(1, int(2 * s)), joint="curve")
        r = (5 + 3 * float(ctx.f.beat[i])) * s
        d.ellipse((x - 3 * r, y - 3 * r, x + 3 * r, y + 3 * r), fill=rgb((255, 120, 40), 0.35))
        d.ellipse((x - r, y - r, x + r, y + r), fill=rgb((255, 200, 120)))

    def overlay(self, img: Image.Image, i: int):
        k = float(self.light[i])
        if k < 0.99:
            img.paste(Image.blend(Image.new("RGB", img.size), img, k))
