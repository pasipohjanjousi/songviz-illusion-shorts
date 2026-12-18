"""Phonk theme set pieces (--theme phonk): less on screen, harder hits.

Streaks   a long light streak sweeping across every bar (the album covers' motif); on drops it splits into a fan
Grade     the hits and the night-drive look: shake + RGB split on heavy kicks, a short black-and-white strobe
          on drops, film grain, faint scanlines and letterbox bars (landscape)
Tach      a thin rev gauge: the needle follows the loudness and slams into the redline on drops
PhonkText thin, wide-tracked title like the covers ("N O"), revealed one letter per beat

All pure functions of the frame index, with per-event seeded randomness.
"""
from __future__ import annotations

import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..palette import rgb
from .album import INTRO
from .motion import BarClock, ease
from .space import mono_font
from .text import load_font

THIN_FONTS = ["C:/Windows/Fonts/segoeuil.ttf", "C:/Windows/Fonts/Lato-Light.ttf",
              "/System/Library/Fonts/Supplemental/Avenir Next.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans-ExtraLight.ttf"]


def thin_font(size: int):
    for path in THIN_FONTS:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return load_font(size, bold=False)


def letterbox(ctx) -> int:
    """Height of each cinematic bar: 2:1 in landscape, none in portrait."""
    return max(0, int((ctx.H - ctx.W / 2.0) / 2)) if ctx.W > ctx.H else 0


class Streaks:
    """One streak per bar, a fan of four on each drop: a bright head racing along a curved path with a
    tapering tail, in the song's accent colours."""

    LIFE = 0.9  # bars

    def __init__(self, ctx, seed: int = 41):
        self.ctx, self.seed = ctx, seed
        f = ctx.f
        clock = BarClock(f)
        self.life = int(self.LIFE * clock.frames_per_beat * 4)
        bar = clock.frames_per_beat * 4
        ev = {}
        k = math.ceil(-clock.anchor / bar)
        while clock.anchor + k * bar < f.n_frames:
            b = int(clock.anchor + k * bar)
            if b >= INTRO * ctx.fps:
                ev[b] = 1
            k += 1
        for d, _ in f.drops or []:
            ev = {b: n for b, n in ev.items() if abs(b - d) > bar / 2}         # the drop's fan replaces that bar's streak
            ev[int(d)] = 4
        self.events = sorted(ev.items())
        self._paths = {}

    def _path(self, b, j):
        key = (b, j)
        if key not in self._paths:
            W, H = self.ctx.W, self.ctx.H
            rng = np.random.default_rng([self.seed, b, j])
            m = 0.1 * max(W, H)
            a = np.array([rng.uniform(-m, 0.35 * W), H + m])                    # from below / bottom left
            z = np.array([rng.uniform(0.55 * W, W + m), -m])                     # to the top right
            if j % 2:
                a[0], z[0] = W - a[0], W - z[0]                                  # fans go both ways
            c = (a + z) / 2 + np.array([rng.uniform(-0.3, 0.3) * W, rng.uniform(-0.2, 0.25) * H])
            t = np.linspace(0, 1, 160)[:, None]
            self._paths[key] = (1 - t) ** 2 * a + 2 * (1 - t) * t * c + t ** 2 * z
        return self._paths[key]

    def draw(self, d, i: int):
        ctx, s = self.ctx, self.ctx.s
        for b, n in self.events:
            x = (i - b) / self.life
            if not 0 <= x < 1:
                continue
            fade = 1 - ease("in_cubic", x)
            head = ease("out_cubic", x / 0.7)
            for j in range(n):
                path = self._path(b, j)
                h = int(head * (len(path) - 1))
                tail = path[max(0, h - 70):h + 1]
                if len(tail) < 2:
                    continue
                col = ctx.palette.at((j * 0.25 + b * 0.001) % 1, i / ctx.fps)
                pts = [tuple(p) for p in tail]
                for m in range(1, 6):                                            # nested strokes: thin far back, wide at the head
                    part = pts[int(len(pts) * (m - 1) / 6):]
                    if len(part) > 1:
                        d.line(part, fill=rgb(col, (0.25 + 0.75 * m / 5) * fade), width=max(1, int((2 + 9 * m / 5) * s)), joint="curve")
                d.line(pts[-len(pts) // 3:], fill=rgb((255, 255, 255), fade), width=max(1, int(3 * s)), joint="curve")


class Grade:
    """Full-frame pass: shake and RGB split on heavy kicks, a short black-and-white strobe on drops, film
    grain, scanlines and letterbox bars."""

    HIT, STROBE = 4, 6  # frames: the strobe is one grey flash then one inverted flash

    def __init__(self, ctx, seed: int = 43):
        self.ctx, self.seed = ctx, seed
        f = ctx.f
        self.hits = sorted(int(b) for b in f.beat_frames if b < len(f.beat) and f.beat[int(b)] >= 0.8)
        self.drops = sorted(int(d) for d, _ in f.drops or [])
        H, W = ctx.H, ctx.W
        self.noise = np.random.default_rng(seed).integers(-9, 10, (H + 37, W + 53, 1)).astype(np.int16)
        self.scan = np.where(np.arange(H) % 3 == 0, 0.9, 1.0).astype(np.float32)[:, None, None]
        self.bar = letterbox(ctx)

    def overlay(self, img: Image.Image, i: int):
        ctx = self.ctx
        a = np.asarray(img).astype(np.float32) * self.scan
        k = np.searchsorted(self.hits, i, side="right") - 1
        if k >= 0 and i - self.hits[k] < self.HIT and i >= INTRO * ctx.fps:     # the 808 punch
            age = i - self.hits[k]
            amp = 1 - age / self.HIT
            dx, dy = (np.random.default_rng([self.seed, self.hits[k]]).uniform(-1, 1, 2) * amp * 0.012 * min(ctx.W, ctx.H)).astype(int)
            a = np.roll(a, (dy, dx), axis=(0, 1))
            sp = max(1, int(amp * 7 * ctx.s))
            a[..., 0] = np.roll(a[..., 0], sp, axis=1)
            a[..., 2] = np.roll(a[..., 2], -sp, axis=1)
        k = np.searchsorted(self.drops, i, side="right") - 1
        if k >= 0 and i - self.drops[k] < self.STROBE:                            # strobe: grey, inverted, grey (about 5 Hz)
            g = a.mean(axis=2, keepdims=True)
            g = np.clip((g - 128) * 1.6 + 128, 0, 255)
            a = np.repeat(255 - g if ((i - self.drops[k]) // 3) % 2 else g, 3, axis=2)
        oy, ox = (i * 7) % 37, (i * 13) % 53
        a += self.noise[oy:oy + ctx.H, ox:ox + ctx.W]
        if self.bar:
            a[:self.bar] = 0
            a[-self.bar:] = 0
        img.paste(Image.fromarray(a.clip(0, 255).astype(np.uint8)))


class Tach:
    """A minimal rev gauge, bottom right: thin arc, ticks, a red zone; the needle follows the loudness and
    sits in the redline for a second after each drop."""

    def __init__(self, ctx):
        self.ctx = ctx
        f = ctx.f
        rms = np.asarray(f.rms, float)
        top = np.percentile(rms, 95) or 1.0
        v = np.zeros(len(rms))
        acc = 0.0
        for n, r in enumerate(rms):                                              # smoothed, so the needle sweeps
            acc += (min(1.0, r / top) - acc) * 0.15
            v[n] = acc
        for d, _ in f.drops or []:
            d = int(d)
            v[d:d + ctx.fps] = np.maximum(v[d:d + ctx.fps], 0.97)
        self.v = v
        self.font = mono_font(int(18 * ctx.s))
        self.r = 0.075 * min(ctx.W, ctx.H)
        self.c = (ctx.W - 0.06 * ctx.W - self.r, ctx.H - letterbox(ctx) - 0.05 * ctx.H - self.r)

    def overlay(self, img: Image.Image, i: int):
        ctx, s, (cx, cy), R = self.ctx, self.ctx.s, self.c, self.r
        if i < INTRO * ctx.fps * 0.8:
            return
        d = ImageDraw.Draw(img)
        a0, sweep = 135, 270
        white, red = (230, 230, 240), (255, 60, 70)
        d.arc((cx - R, cy - R, cx + R, cy + R), a0, a0 + sweep * 0.85, fill=white, width=max(1, int(2 * s)))
        d.arc((cx - R, cy - R, cx + R, cy + R), a0 + sweep * 0.85, a0 + sweep, fill=red, width=max(2, int(4 * s)))
        for n in range(9):                                                       # 0..8 x1000 rpm
            a = math.radians(a0 + sweep * n / 8)
            r0 = R * (0.82 if n % 2 == 0 else 0.88)
            d.line((cx + r0 * math.cos(a), cy + r0 * math.sin(a), cx + R * math.cos(a), cy + R * math.sin(a)),
                   fill=red if n >= 7 else white, width=max(1, int(2 * s)))
        v = float(self.v[i])
        a = math.radians(a0 + sweep * v)
        d.line((cx, cy, cx + R * 0.92 * math.cos(a), cy + R * 0.92 * math.sin(a)), fill=red if v > 0.85 else white,
               width=max(2, int(3 * s)))
        d.text((cx, cy + R * 0.45), f"{v * 8:.1f}", font=self.font, fill=white, anchor="mm")
        d.text((cx, cy + R * 0.75), "x1000 RPM", font=self.font, fill=(150, 150, 165), anchor="mm")


class PhonkText:
    """Title in thin, wide-tracked capitals like the covers, lower left above the letterbox, revealed one
    letter per beat after the intro; the artist above it, small."""

    def __init__(self, ctx):
        self.ctx = ctx
        cfg, s = ctx.cfg, ctx.s
        self.title = " ".join((cfg.title or "").upper())
        self.artist = "  ".join((cfg.artist or "").upper())
        self.big, self.small = thin_font(int(78 * s)), thin_font(int(28 * s))
        f = ctx.f
        self.fpb = 60.0 / (f.bpm if 40 <= f.bpm <= 240 else 120.0) * f.fps
        self.start = (INTRO - 0.8 if cfg.album else 0.3) * f.fps
        self.x = int(0.05 * ctx.W)
        self.y = ctx.H - letterbox(ctx) - int(0.06 * ctx.H)
        self.accent = rgb(ctx.palette.colors[0] * 0.6 + 255 * 0.4)

    def overlay(self, img: Image.Image, i: int):
        if i < self.start:
            return
        d = ImageDraw.Draw(img)
        beats = (i - self.start) / self.fpb
        letters = [c for c in self.title if c != " "]
        n = min(len(letters), int(beats) + 1)
        shown, count = [], 0
        for c in self.title:                                                     # keep the spacing while revealing
            if c != " ":
                if count >= n:
                    break
                count += 1
            shown.append(c)
        d.text((self.x, self.y), "".join(shown), font=self.big, fill=(245, 245, 250), anchor="ls")
        if beats > 1:
            fade = min(1.0, (beats - 1) / 2)
            d.text((self.x + 4, self.y - int(92 * self.ctx.s)), self.artist, font=self.small,
                   fill=tuple(int(c * fade) for c in self.accent), anchor="ls")
