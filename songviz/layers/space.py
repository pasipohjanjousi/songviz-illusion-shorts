"""Space / sci-fi theme set pieces: warp stars, hyperspace jump, planet with moons, HUD, supernova,
comets, constellations, iris.

Like the Dragon Coin pieces, everything is a pure function of the frame index, with events
precomputed from the song's features (drops, kicks, tempo).
"""
from __future__ import annotations

import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..palette import open_art, rgb
from .album import INTRO
from .circular import is_video
from .motion import BarClock, draw_partial, ease, morph, polygon
from .text import load_font


def biggest_drop(f):
    """The set-piece drop: the one a Short opens on (`f.hero`, set by the space theme), else the strongest."""
    if getattr(f, "hero", None) is not None:
        return f.hero
    drops = f.drops or []
    return max(drops, key=lambda d: d[1])[0] if drops else None


class WarpStars:
    """Stars streaming out of the centre; streaks lengthen as the music speeds up (the motion clock).

    With `jump`, the song's biggest drop becomes a hyperspace jump: streaks stretch toward the
    centre, the field surges forward, a white flash, then back to cruising.
    """

    JUMP_IN, JUMP_OUT = 0.6, 1.2  # seconds of build-up before the drop and of settling after
    reverse = False               # True: stars fall into the centre (black hole)

    def __init__(self, ctx, count: int = 220, streak: float = 0.06, jump: bool = True, seed: int = 5):
        self.ctx = ctx
        rng = np.random.default_rng(seed)
        self.theta = rng.uniform(0, 2 * math.pi, count)
        self.speed = rng.uniform(0.4, 1.0, count)
        self.phase = rng.uniform(0, 1, count)
        self.bright = rng.uniform(0.5, 1.0, count)
        self.streak = streak
        self.rmax = math.hypot(ctx.W, ctx.H) / 2
        f, fps = ctx.f, ctx.fps
        n = len(f.tau)
        # Jump envelope: 0 cruising, rising to 1 at the drop, easing back after it.
        self.jump = np.zeros(n)
        d = biggest_drop(f) if jump else None
        if d is not None:
            t = (np.arange(n) - d) / fps
            up = (t >= -self.JUMP_IN) & (t < 0)
            self.jump[up] = np.array([ease("in_cubic", 1 + x / self.JUMP_IN) for x in t[up]])
            down = (t >= 0) & (t < self.JUMP_OUT)
            self.jump[down] = 1 - np.array([ease("out_cubic", x / self.JUMP_OUT) for x in t[down]])
        self.drop = d
        # Extra forward travel while jumping (integral of the envelope), on top of the motion clock.
        self.travel = f.tau * 0.12 + np.cumsum(self.jump) * 0.9 / fps

    def draw(self, d, i: int):
        ctx = self.ctx
        J = float(self.jump[i])
        frac = (self.phase + self.speed * float(self.travel[i])) % 1.0
        if self.reverse:
            frac = 1.0 - frac
        r = frac ** 1.7 * self.rmax
        speed = float(ctx.f.tau[i] - ctx.f.tau[max(0, i - 1)]) * ctx.fps          # ~0.6 .. 4.4
        k = min(0.95, self.streak * (0.6 + 0.5 * speed) + 0.85 * J)              # streak as a share of r
        r0 = r * (1 - k)
        ca, sa = np.cos(self.theta), np.sin(self.theta)
        cols = ctx.palette.at(self.theta / (2 * math.pi), i / ctx.fps) * 0.3 + 255 * 0.7
        w = max(1, int(1.6 * ctx.s))
        for j in range(len(r)):
            if r[j] < 4:
                continue
            b = self.bright[j] * min(1.0, 0.25 + frac[j] * 2) * (0.8 + 0.2 * J)
            d.line((ctx.cx + r0[j] * ca[j], ctx.cy + r0[j] * sa[j], ctx.cx + r[j] * ca[j], ctx.cy + r[j] * sa[j]),
                   fill=rgb(cols[j], b), width=w)
        if self.drop is not None and 0 <= i - self.drop < 0.25 * ctx.fps:       # the jump's flash
            a = 1 - (i - self.drop) / (0.25 * ctx.fps)
            d.rectangle((0, 0, ctx.W, ctx.H), fill=rgb((235, 245, 255), 0.6 * a * a))


class Planet:
    """The song cover wrapped on a slowly turning sphere, lit from the top left, with an atmosphere
    and moons on tilted orbits that go round once every few bars (behind the planet, then in front)."""

    def __init__(self, ctx, ring):
        self.ctx, self.ring = ctx, ring
        self.clock = BarClock(ctx.f)
        D = self.D = int(2 * ring.base_r * (1 + ring.pulse)) + 2
        bg = ctx.cfg.bg
        art = ctx.cfg.cover or (bg if bg and not is_video(bg) else None)
        tex = ImageOps.fit(open_art(art), (D, D), Image.LANCZOS) if art else Image.new("RGB", (D, D), (40, 50, 90))
        t = np.asarray(tex, np.float32)
        self.tex = np.concatenate([t, t[:, ::-1]], axis=1)                     # mirrored: no seam as it turns
        y, x = np.mgrid[-1:1:D * 1j, -1:1:D * 1j]
        rr = x ** 2 + y ** 2
        z = np.sqrt(np.clip(1 - rr, 0, 1))
        self.inside = rr <= 1
        self.u = (np.arcsin(np.clip(x / np.maximum(np.sqrt(1 - y ** 2), 1e-6), -1, 1)) / math.pi + 0.5) * 0.5
        self.v = ((y + 1) / 2 * (D - 1)).astype(int)
        light = np.clip(-0.55 * x - 0.6 * y + 0.6 * z, 0, 1)                    # sun from the top left
        self.shade = (0.38 + 0.8 * light)[..., None]                           # night side stays readable
        big = Image.new("L", (D * 2, D * 2), 0)
        ImageDraw.Draw(big).ellipse((0, 0, D * 2 - 1, D * 2 - 1), fill=255)
        self.mask = big.resize((D, D), Image.LANCZOS)
        self.moons = [(1.55, 2, 0.06, 0.0), (2.1, 3, 0.045, 2.1), (2.7, 4, 0.035, 4.0)]  # orbit, bars/turn, size, phase

    def _moons(self, i):
        ctx, clock = self.ctx, self.clock
        R = self.ring.radius(i)
        for orbit, bars, size, ph in self.moons:
            a = 2 * math.pi * clock.bar(i) / bars + ph
            yield (ctx.cx + math.cos(a) * R * orbit, ctx.cy + math.sin(a) * R * orbit * 0.28,
                   size * R * 2, math.sin(a) > 0, orbit, R)

    def draw(self, d, i: int):
        ctx = self.ctx
        R = self.ring.radius(i)
        col = rgb(ctx.palette.at(0.5, i / ctx.fps), 0.9)
        d.ellipse((ctx.cx - R * 1.04, ctx.cy - R * 1.04, ctx.cx + R * 1.04, ctx.cy + R * 1.04),
                  outline=col, width=max(3, int(10 * ctx.s)))                  # atmosphere (bloom softens it)
        for x, y, r, front, orbit, RR in self._moons(i):
            d.ellipse((ctx.cx - RR * orbit, ctx.cy - RR * orbit * 0.28, ctx.cx + RR * orbit, ctx.cy + RR * orbit * 0.28),
                      outline=rgb(ctx.palette.at(orbit / 3, i / ctx.fps), 0.35), width=max(1, int(1.5 * ctx.s)))

    def _moon(self, dr, x, y, r, i):
        c = self.ctx.palette.at(0.2, i / self.ctx.fps) * 0.35 + 190 * 0.65
        dr.ellipse((x - r, y - r, x + r, y + r), fill=rgb(c))
        dr.ellipse((x - r * 0.2, y - r * 0.95, x + r * 0.95, y + r * 0.6), fill=rgb(c, 1.25))

    def overlay(self, img: Image.Image, i: int):
        ctx = self.ctx
        moons = list(self._moons(i))
        dr = ImageDraw.Draw(img)
        for x, y, r, front, *_ in moons:
            if not front:
                self._moon(dr, x, y, r, i)
        spin = (i / ctx.fps) * 0.012                                            # one turn in ~80 s
        W2 = self.tex.shape[1]
        cols = ((self.u + spin) % 1.0 * (W2 - 1)).astype(int)
        a = self.tex[self.v, cols] * self.shade
        planet = Image.fromarray(np.where(self.inside[..., None], a, 0).clip(0, 255).astype(np.uint8))
        dia = max(2, int(round(2 * self.ring.radius(i))))
        img.paste(planet.resize((dia, dia), Image.BILINEAR), (int(round(ctx.cx - dia / 2)), int(round(ctx.cy - dia / 2))),
                  self.mask.resize((dia, dia), Image.BILINEAR))
        dr = ImageDraw.Draw(img)
        for x, y, r, front, *_ in moons:
            if front:
                self._moon(dr, x, y, r, i)


def mono_font(size: int):
    for path in ("C:/Windows/Fonts/consola.ttf", "/System/Library/Fonts/Menlo.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return load_font(size, bold=False)


class HUD:
    """Thin sci-fi frame: corner brackets and a tick dial that draw themselves in after the intro;
    the dial clicks round one notch per beat (with an overshoot); readouts show time, bar and tempo."""

    DRAW_IN = 1.4

    def __init__(self, ctx):
        self.ctx = ctx
        self.clock = BarClock(ctx.f)
        s, W, H = ctx.s, ctx.W, ctx.H
        m, arm = 0.035 * ctx.M, 0.06 * ctx.M
        self.brackets = [
            [(m, m + arm), (m, m), (m + arm, m)],
            [(W - m - arm, m), (W - m, m), (W - m, m + arm)],
            [(m, H - m - arm), (m, H - m), (m + arm, H - m)],
            [(W - m - arm, H - m), (W - m, H - m), (W - m, H - m - arm)],
        ]
        self.dial_c = (W - m - 0.07 * ctx.M, H - m - 0.1 * ctx.M)
        self.dial_r = 0.045 * ctx.M
        self.font = mono_font(max(10, int(20 * s)))
        self.start = INTRO if ctx.cfg.album else 0.3
        self.w = max(1, int(2 * s))

    def overlay(self, img: Image.Image, i: int):
        ctx = self.ctx
        t = i / ctx.fps
        p = (t - self.start) / self.DRAW_IN
        if p <= 0:
            return
        d = ImageDraw.Draw(img, "RGBA")
        col = tuple(int(c) for c in ctx.palette.at(0.55, t) * 0.4 + 255 * 0.6)
        A = (170,)
        for b in self.brackets:
            draw_partial(d, b, ease("out_cubic", p), col + A, self.w)
        cx, cy = self.dial_c
        R = self.dial_r
        draw_partial(d, polygon(64, R, cx, cy), ease("out_cubic", p - 0.2), col + (110,), self.w)
        beat = self.clock.beat(i)
        rot = math.radians(30) * (math.floor(beat) + ease("out_back", min(1.0, (beat % 1) * 4)))
        ticks = int(12 * min(1.0, max(0.0, p - 0.3) * 2))
        for k in range(ticks):
            a = rot + k * math.pi / 6
            r0 = R * (0.62 if k % 3 == 0 else 0.78)
            d.line((cx + r0 * math.cos(a), cy + r0 * math.sin(a), cx + R * 0.95 * math.cos(a), cy + R * 0.95 * math.sin(a)),
                   fill=col + A, width=self.w)
        if p > 0.6:
            f = ctx.f
            text = f"T+{int(t) // 60:02d}:{int(t) % 60:02d}   BAR {max(0, int(self.clock.bar(i))) + 1:03d}"
            if f.bpm:
                text += f"   {f.bpm:.0f} BPM"
            a = int(150 * min(1.0, (p - 0.6) * 3))
            d.text((cx - R * 1.3, cy + R * 1.35), text, font=self.font, fill=col + (a,), anchor="rm")


class Supernova:
    """On every drop except the biggest (that one is the hyperspace jump): a shockwave ring racing
    out from the centre and a burst of star streaks."""

    LIFE = 1.3
    trail = False  # one clean shockwave, not a stack of echoes

    def __init__(self, ctx, seed: int = 9):
        self.ctx = ctx
        big = biggest_drop(ctx.f)
        self.drops = [d for d, _ in ctx.f.drops or [] if d != big]
        self.rays = {d: np.random.default_rng([seed, d]).uniform(0, 2 * math.pi, 70) for d in self.drops}
        self.rmax = math.hypot(ctx.W, ctx.H) / 2

    def draw(self, dr, i: int):
        ctx = self.ctx
        for d in self.drops:
            x = (i - d) / (self.LIFE * ctx.fps)
            if not 0 <= x < 1:
                continue
            e = ease("out_cubic", x)
            R = e * self.rmax
            fade = (1 - x) ** 1.5
            col = ctx.palette.at(0.1, i / ctx.fps) * 0.4 + 255 * 0.6
            w = max(1, int((14 * (1 - x) + 2) * ctx.s))
            dr.ellipse((ctx.cx - R, ctx.cy - R, ctx.cx + R, ctx.cy + R), outline=rgb(col, fade), width=w)
            for a in self.rays[d]:
                r1 = R * 0.95
                r0 = r1 * (1 - 0.25 * (1 - x))
                dr.line((ctx.cx + r0 * math.cos(a), ctx.cy + r0 * math.sin(a), ctx.cx + r1 * math.cos(a), ctx.cy + r1 * math.sin(a)),
                        fill=rgb((255, 255, 255), fade), width=max(1, int(2 * ctx.s)))


class Comet:
    """Comets on strong kicks (one every `gap` s at most): the dashed trajectory draws itself across
    the screen, then the comet flies along it, a bright head with a tapering tail."""

    LIFE, LEAD = 3.4, 0.7  # seconds per comet; the trajectory leads the head by LEAD s

    def __init__(self, ctx, seed: int = 11, gap: float = 7.0):
        self.ctx = ctx
        f, W, H = ctx.f, ctx.W, ctx.H
        self.paths, last = {}, -1e9
        for b in f.beat_frames:
            b = int(b)
            if b < len(f.beat) and f.beat[b] >= 0.7 and b - last >= gap * ctx.fps and b > INTRO * ctx.fps:
                rng = np.random.default_rng([seed, b])
                side = rng.integers(4)                        # enter from a random edge, leave by the opposite one
                u, v = rng.uniform(0.1, 0.9, 2)
                m = 0.08 * max(W, H)
                a, z = [(-m, u * H), (W + m, u * H), (u * W, -m), (u * W, H + m)][side],                        [(W + m, v * H), (-m, v * H), (v * W, H + m), (v * W, -m)][side]
                bend = rng.uniform(-0.35, 0.35) * min(W, H)
                mx, my = (a[0] + z[0]) / 2, (a[1] + z[1]) / 2
                L = math.hypot(z[0] - a[0], z[1] - a[1])
                c = (mx - (z[1] - a[1]) / L * bend, my + (z[0] - a[0]) / L * bend)
                t = np.linspace(0, 1, 120)[:, None]
                self.paths[b] = (1 - t) ** 2 * np.array(a) + 2 * (1 - t) * t * np.array(c) + t ** 2 * np.array(z)
                last = b

    def draw(self, dr, i: int):
        ctx, fps = self.ctx, self.ctx.fps
        for b, path in self.paths.items():
            t = (i - b) / fps
            if not 0 <= t < self.LIFE:
                continue
            col = ctx.palette.at(0.3, i / fps) * 0.5 + 255 * 0.5
            fade = 1 - ease("in_cubic", t / self.LIFE)
            n = int(len(path) * ease("out_cubic", t / self.LEAD))
            for k in range(0, min(n, len(path)) - 1, 4):          # every 4th segment: dashed
                dr.line([tuple(p) for p in path[k:k + 2]], fill=rgb(col, 0.7 * fade), width=max(2, int(3 * ctx.s)))
            x = ease("in_out_cubic", (t - self.LEAD * 0.4) / (self.LIFE - self.LEAD))
            h = int(x * (len(path) - 1))
            if h <= 0:
                continue
            tail = [tuple(p) for p in path[max(0, h - 40):h + 1]]
            for m in range(1, 7):                             # nested strokes: thin and dim far back, wide at the head
                part = tail[int(len(tail) * (m - 1) / 6):]
                if len(part) > 1:
                    dr.line(part, fill=rgb(col, (0.2 + 0.8 * m / 6) * fade), width=max(1, int((3 + 20 * m / 6) * ctx.s)),
                            joint="curve")
            hx, hy = path[h]
            for r, a in ((34, 0.25), (22, 0.5), (13, 1.0)):   # halo, glow, core
                r *= ctx.s
                dr.ellipse((hx - r, hy - r, hx + r, hy + r), fill=rgb(col if a < 1 else (255, 255, 255), a * fade))


class Constellation:
    """Star charts that come and go on the bar clock, one every `bars` bars: 5-7 stars pop in one by one,
    lines draw themselves from star to star, the chart holds, then fades. Placed off-centre, left or
    right of the middle look (below it in portrait, where the title and caption sit above)."""

    trail = False  # crisp lines, no echoes

    def __init__(self, ctx, seed: int = 13, bars: int = 4):
        self.ctx, self.bars = ctx, bars
        self.clock = BarClock(ctx.f)
        self.seed = seed

    def _chart(self, k):
        ctx, W, H = self.ctx, self.ctx.W, self.ctx.H
        rng = np.random.default_rng([self.seed, k])
        side = 1 if k % 2 else -1                                  # alternate sides
        if W >= H:
            cx, cy = W / 2 + side * rng.uniform(0.28, 0.36) * W, rng.uniform(0.35, 0.65) * H
        else:
            cx, cy = rng.uniform(0.3, 0.7) * W, H / 2 + rng.uniform(0.27, 0.33) * H  # below: the text is above
        n, step, a = int(rng.integers(5, 8)), 0.075 * min(W, H), rng.uniform(0, 2 * math.pi)
        pts = [(0.0, 0.0)]
        for _ in range(n - 1):                                     # a wandering path, gently turning
            a += rng.uniform(-1.2, 1.2)
            x, y = pts[-1]
            pts.append((x + math.cos(a) * step * rng.uniform(0.7, 1.3), y + math.sin(a) * step * rng.uniform(0.7, 1.3)))
        p = np.array(pts)
        p += np.array([cx, cy]) - p.mean(axis=0)
        return p, rng.uniform(0.6, 1.0, n)

    def draw(self, dr, i: int):
        ctx = self.ctx
        bar = self.clock.bar(i)
        if i < INTRO * ctx.fps or bar < 0:                         # not before the intro or the first kick
            return
        k = int(bar // self.bars)
        x = (bar - k * self.bars) / self.bars                      # 0..1 through this chart's life
        pts, size = self._chart(k)
        n = len(pts)
        fade = 1 - ease("in_out_cubic", (x - 0.75) / 0.25)         # last quarter: fade out
        col = ctx.palette.at(k * 0.23 % 1, i / ctx.fps) * 0.45 + 255 * 0.55
        draw_partial(dr, pts, ease("in_out_cubic", (x - 0.15) / 0.35), fill=rgb(col, 0.75 * fade),
                     width=max(1, int(2 * ctx.s)))
        for j, (px, py) in enumerate(pts):                         # stars pop in one by one over the first 15%
            pop = ease("out_back", (x - 0.15 * j / n) / 0.08)
            if pop <= 0:
                continue
            r = (4 + 5 * size[j]) * ctx.s * pop * (1 + 0.4 * float(ctx.f.beat[i]))
            dr.ellipse((px - r, py - r, px + r, py + r), fill=rgb((255, 255, 255), fade))
            dr.ellipse((px - 2.4 * r, py - 2.4 * r, px + 2.4 * r, py + 2.4 * r), outline=rgb(col, 0.5 * fade),
                       width=max(1, int(1.5 * ctx.s)))


class Iris:
    """Look switches as a hexagon iris: the view closes to black at the cut and reopens on the new
    look, the opening morphing from a hexagon to a circle, rimmed with light."""

    HALF = 0.35  # seconds from open to closed

    def __init__(self, ctx, switches: list[int]):
        self.ctx, self.switches = ctx, switches
        self.half = max(1, int(self.HALF * ctx.fps))
        self.rmax = math.hypot(ctx.W, ctx.H) / 2 * 1.2

    def overlay(self, img: Image.Image, i: int):
        for s in self.switches:
            if abs(i - s) <= self.half:
                break
        else:
            return
        ctx = self.ctx
        x = abs(i - s) / self.half                                              # 1 = open, 0 = closed (the cut)
        R = ease("in_out_cubic", x) * self.rmax
        shape = morph(polygon(6, R, ctx.cx, ctx.cy, rot=0.0), polygon(64, R, ctx.cx, ctx.cy), ease("in_cubic", x))
        mask = Image.new("L", img.size, 255)
        ImageDraw.Draw(mask).polygon([tuple(p) for p in shape], fill=0)
        img.paste((0, 0, 0), (0, 0), mask)
        if R > 2:
            ImageDraw.Draw(img).line([tuple(p) for p in shape] + [tuple(shape[0])],
                                     fill=rgb(ctx.palette.at(0.5, i / ctx.fps) * 0.4 + 255 * 0.6), width=max(2, int(4 * ctx.s)))
