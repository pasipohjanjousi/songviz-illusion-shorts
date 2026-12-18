"""Pure motion-graphics storyboard for Shorts (--theme story): no pictures, only lines, shapes and type,
a new scene every 2 bars, every move on the beat.

Scenes (2 bars each, then it repeats, so a 12-bar --loop clip flows back into its start):
  0 wake-up    a reticle draws itself, "SYSTEMS ONLINE" decodes
  1 orbit      a wireframe planet draws itself, the ship circles it on an orbit that draws ahead of it
  2 hook       the caption's first half slams in word by word on the beats
  3 twist      the caption's second half decodes, the orbit straightens into a course and the ship breaks out
  4 course     a nav grid sweeps in, waypoints pop on the beats, "COURSE: UNKNOWN" types out
  5 title      warp streaks, the song title in chrome, the artist, "full track"

DragonStoryboard (--story dragon) swaps the space scenes for a dungeon quest: a coin drops and bounces,
a stone door opens between torches, the coin flips, a dungeon map lights up room by room, and the title
lands in gold in a burst of coins. Scenes 2 and 3's type is shared.

PhonkStoryboard (--story phonk): ignition, gear shifts, a thin hook and a heavy drop, the album's track
names as one sentence, the title (see the class). VoyageStoryboard (--story voyage) flies it into space:
a launch countdown, warp steps and a light-years counter.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..palette import rgb
from .motion import decode, draw_partial, ease, morph, polygon
from .space import mono_font
from .text import load_font

BARS = 2  # per scene
SCENES = 6


@lru_cache(maxsize=64)
def _font(size: int, mono: bool = False):
    return mono_font(size) if mono else load_font(size, bold=True)


def _split(caption: str) -> tuple[list[str], list[str]]:
    """'you fell asleep in orbit. the ship didn't' -> hook words, twist words: split after the first sentence
    or comma, else about in half. Full stops are dropped (no "." in Shorts)."""
    words = caption.upper().replace("…", ", ").split()  # an ellipsis breaks like a comma
    cut = next((k + 1 for k, w in enumerate(words[:-1]) if w.endswith((".", ",", "!", "?"))), (len(words) + 1) // 2)
    clean = [w.replace(".", "").rstrip(",") for w in words]
    return [w for w in clean[:cut] if w], [w for w in clean[cut:] if w] or ["?"]


class Storyboard:
    trail = False  # crisp lines; the glow comes from the bloom

    def __init__(self, ctx, first: int, caption: str, title: str, artist: str, seed: int = 7, num: int = 1):
        self.ctx, self.first, self.num = ctx, first, num
        f = ctx.f
        self.fpbar = 4 * 60.0 / (f.bpm if 40 <= f.bpm <= 240 else 120.0) * f.fps
        self.hook, self.twist = _split(caption or "you fell asleep in orbit. the ship didn't.")
        self.title, self.artist = (title or "").upper(), (artist or "").upper()
        self.tsize = int(120 * ctx.s)
        probe = ImageDraw.Draw(Image.new("L", (1, 1)))
        while self.tsize > 40 and probe.textbbox((0, 0), self.title, font=_font(self.tsize))[2] > 0.84 * ctx.W:
            self.tsize -= 6                             # long titles shrink to fit the width
        W, H = ctx.W, ctx.H
        self.R = 0.26 * min(W, H)                       # planet radius
        self.pc = (ctx.cx, ctx.cy - 0.04 * H)           # planet centre
        self.orbit = self._ellipse(0.41 * W, 0.11 * W)
        rng = np.random.default_rng(seed)
        self.way = np.stack([np.linspace(0.18, 0.82, 5) * W,
                             (0.62 - np.linspace(0, 0.3, 5) + rng.uniform(-0.05, 0.05, 5)) * H], axis=1)
        self.streaks = rng.uniform(0, 2 * math.pi, 90), rng.uniform(0.3, 1.0, 90)

    # -- helpers ---------------------------------------------------------------------------------------
    def _ellipse(self, a, b, n=120):
        t = np.linspace(0, 2 * math.pi, n)
        return np.stack([self.pc[0] + a * np.cos(t), self.pc[1] + b * np.sin(t)], axis=1)

    def _where(self, i):
        """(scene, x 0..1 through it, beats since the scene started)."""
        u = (i - self.first) / self.fpbar
        k = int(u // BARS)
        x = (u - k * BARS) / BARS
        return k % SCENES, x, x * BARS * 4

    def _col(self, k, i):
        return self.ctx.palette.at(k, i / self.ctx.fps)

    def _ship(self, d, x, y, a, size, fill):
        pts = [(x + math.cos(a + o) * size * m, y + math.sin(a + o) * size * m) for o, m in ((0, 1.3), (2.5, 0.9), (math.pi, 0.35), (-2.5, 0.9))]
        d.polygon(pts, fill=fill)

    def _globe(self, d, i, frac, alpha=1.0):
        cx, cy, R, s = *self.pc, self.R, self.ctx.s
        w = max(2, int(3 * s))
        col = rgb(self._col(0.2, i), alpha)
        draw_partial(d, polygon(96, R, cx, cy), ease("out_cubic", frac / 0.3), fill=col, width=w)
        spin = i / self.ctx.fps * 0.6
        for n, lat in enumerate((-60, -30, 0, 30, 60)):                           # latitudes, one after another
            r, y = R * math.cos(math.radians(lat)), cy + R * math.sin(math.radians(lat))
            pts = np.stack([cx + r * np.cos(np.linspace(0, math.pi, 48)), y + 0.22 * r * np.sin(np.linspace(0, math.pi, 48))], axis=1)
            draw_partial(d, pts, ease("out_cubic", (frac - 0.1 - 0.06 * n) / 0.25), fill=rgb(self._col(0.4, i), alpha * 0.8), width=w)
        for n in range(6):                                                         # turning longitudes
            ph = spin + n * math.pi / 6
            a = R * abs(math.cos(ph))
            t = np.linspace(-math.pi / 2, math.pi / 2, 48)
            pts = np.stack([cx + a * np.cos(t) * (1 if math.cos(ph) > 0 else -1), cy + R * np.sin(t)], axis=1)
            draw_partial(d, pts, ease("out_cubic", (frac - 0.35 - 0.04 * n) / 0.25), fill=rgb(self._col(0.7, i), alpha * 0.6), width=max(1, w - 1))

    def _words(self, img, words, bt, glow_d=None, i=0, y0=None):
        """Words slamming in one per beat (from beat 0), stacked and centred; returns nothing."""
        ctx = self.ctx
        size = int(150 * ctx.s)
        y = y0 if y0 is not None else ctx.H * 0.5 - (len(words) - 1) * size * 1.05 / 2  # centred stack
        for j, w in enumerate(words):
            x = (bt - j) / 0.35                                                    # 0..1 over ~a third of a beat
            if x < 0:
                break
            scale = 1 + 0.9 * (1 - ease("out_back", x))
            font = _font(max(20, int(size * scale)))
            if glow_d is not None:
                glow_d.text((ctx.cx, y), w, font=font, fill=rgb(self._col(j * 0.3, i)), anchor="mm")
            else:
                ImageDraw.Draw(img).text((ctx.cx, y), w, font=font, fill=(255, 255, 255), anchor="mm",
                                         stroke_width=int(6 * ctx.s), stroke_fill=(15, 8, 30))
            y += size * 1.05

    @lru_cache(maxsize=1)
    def _twist_lines(self):
        """The twist on one line, or two when one line would have to shrink below 100 px; and the font size."""
        W, s = self.ctx.W, self.ctx.s
        probe = ImageDraw.Draw(Image.new("L", (1, 1)))

        def fit(lines):
            size = int(130 * s)
            while size > 40 and max(probe.textbbox((0, 0), l, font=_font(size))[2] for l in lines) > 0.88 * W:
                size -= 6
            return size

        one = [" ".join(self.twist)]
        if fit(one) >= 100 * s or len(self.twist) < 2:
            return one, fit(one)
        cut = (len(self.twist) + 1) // 2
        two = [" ".join(self.twist[:cut]), " ".join(self.twist[cut:])]
        return two, fit(two)

    # -- the two passes: glowing lines (draw) and crisp type (overlay) -----------------------------------
    def draw(self, d, i: int):
        ctx, s = self.ctx, self.ctx.s
        k, x, bt = self._where(i)
        beat = float(ctx.f.beat[i])
        if k == 0:                                                                 # reticle
            r = 0.2 * ctx.W * (1 + 0.05 * beat)
            draw_partial(d, polygon(96, r, ctx.cx, ctx.cy), ease("out_cubic", x / 0.3), fill=rgb(self._col(0.1, i)), width=max(2, int(4 * s)))
            for n in range(4):
                a = n * math.pi / 2 + ease("out_back", x / 0.4) * math.pi / 4
                p0, p1 = r * 0.75, r * 1.25
                d.line((ctx.cx + p0 * math.cos(a), ctx.cy + p0 * math.sin(a), ctx.cx + p1 * math.cos(a), ctx.cy + p1 * math.sin(a)),
                       fill=rgb(self._col(0.5, i), min(1.0, x * 4)), width=max(2, int(3 * s)))
        elif k == 1:                                                               # orbit
            self._globe(d, i, x)
            a = 2 * math.pi * ease("in_out_cubic", x) * 1.25 - math.pi / 2
            n = len(self.orbit)
            idx = int((a / (2 * math.pi)) % 1 * (n - 1))
            ahead = np.roll(self.orbit, -idx, axis=0)
            draw_partial(d, ahead, ease("out_cubic", x / 0.5) * 0.6, fill=rgb(self._col(0.9, i), 0.8), width=max(2, int(3 * s)))
            p, q = self.orbit[idx], self.orbit[(idx + 1) % n]
            self._ship(d, p[0], p[1], math.atan2(q[1] - p[1], q[0] - p[0]), 20 * s, rgb((255, 255, 255)))
        elif k == 2:                                                               # hook, over a faint planet
            self._globe(d, i, 1.0, 0.25)
            self._words(None, self.hook, bt, glow_d=d, i=i)
        elif k == 3:                                                               # orbit straightens into a course
            self._globe(d, i, 1.0, 0.25 * (1 - x))
            line = np.stack([np.linspace(ctx.W * 0.1, ctx.W * 1.1, 120), np.linspace(ctx.H * 0.62, ctx.H * 0.2, 120)], axis=1)
            shape = morph(self.orbit, line, ease("in_out_cubic", (x - 0.1) / 0.4), n=120)
            d.line([tuple(p) for p in shape], fill=rgb(self._col(0.9, i)), width=max(2, int(3 * s)))
            u = ease("in_cubic", (x - 0.45) / 0.5)
            j = int(u * 119)
            p, q = shape[max(0, j - 1)], shape[min(119, j + 1)]
            self._ship(d, shape[j][0], shape[j][1], math.atan2(q[1] - p[1], q[0] - p[0]), (20 + 20 * u) * s, rgb((255, 255, 255)))
        elif k == 4:                                                               # nav grid and waypoints
            step, col = 0.1 * ctx.W, rgb(self._col(0.3, i), 0.45)
            for n in range(int(ctx.H / step) + 1):
                draw_partial(d, [(0, n * step), (ctx.W, n * step)], ease("out_cubic", (x - 0.02 * n) / 0.25), fill=col, width=1)
            for n in range(11):
                draw_partial(d, [(n * step, 0), (n * step, ctx.H)], ease("out_cubic", (x - 0.03 * n) / 0.25), fill=col, width=1)
            shown = int(min(5, max(0, bt - 1)))                                    # a waypoint per beat from beat 1
            if shown:
                pts = self.way[:shown]
                d.line([tuple(p) for p in pts], fill=rgb(self._col(0.9, i)), width=max(2, int(4 * s)))
                for n, (px, py) in enumerate(pts):
                    pop = ease("out_back", (bt - 1 - n) / 0.4) * 14 * s
                    d.ellipse((px - pop, py - pop, px + pop, py + pop), outline=rgb((255, 255, 255)), width=max(2, int(3 * s)))
                p = pts[-1]
                q = self.way[min(shown, 4)] if shown < 5 else p + (p - pts[-2])
                self._ship(d, p[0], p[1], math.atan2(q[1] - p[1], q[0] - p[0]), 22 * s, rgb((255, 255, 255)))
        else:                                                                      # warp and title
            th, sp = self.streaks
            g = ease("in_cubic", x / 0.3)
            for a, v in zip(th, sp):
                r1 = (0.2 + 0.8 * ((v + x * 2) % 1)) * ctx.H * 0.6
                r0 = r1 * (1 - 0.5 * g * v)
                d.line((ctx.cx + r0 * math.cos(a), ctx.cy + r0 * math.sin(a), ctx.cx + r1 * math.cos(a), ctx.cy + r1 * math.sin(a)),
                       fill=rgb(self._col(v, i), 0.8), width=max(1, int(2 * s)))
            if x > 0.2:
                font = _font(self.tsize)
                d.text((ctx.cx, ctx.H * 0.45), self.title, font=font, fill=rgb(self._col(0.6, i)), anchor="mm")

    def overlay(self, img: Image.Image, i: int):
        ctx, s = self.ctx, self.ctx.s
        k, x, bt = self._where(i)
        d = ImageDraw.Draw(img)
        mono = _font(int(60 * s), True)
        if k == 0:
            txt = "SYSTEMS ONLINE"
            y = (x - 0.3) / 0.4
            if y > 0:
                d.text((ctx.cx, ctx.cy + 0.3 * ctx.W), decode(txt, y, i // 2), font=mono, fill=(255, 255, 255), anchor="mm")
            d.text((ctx.cx, ctx.cy - 0.3 * ctx.W), f"T-00:{int(x * 8):02d}", font=_font(int(34 * s), True),
                   fill=rgb(self._col(0.5, i)), anchor="mm")
        elif k == 2:
            self._words(img, self.hook, bt)
        elif k == 3:
            y = x / 0.35
            lines, size = self._twist_lines()
            f = _font(size)
            for n, words in enumerate(lines):
                line = decode(words, y, i // 2 + n) if y < 1 else words
                d.text((ctx.cx, ctx.H * (0.645 if "reel" in ctx.cfg.fx else 0.78) + (n - (len(lines) - 1) / 2) * size * 1.1), line, font=f,
                       fill=(255, 255, 255), anchor="mm", stroke_width=int(6 * s), stroke_fill=(15, 8, 30))
        elif k == 4:
            txt = "COURSE: UNKNOWN"
            n = int(min(1.0, max(0.0, (x - 0.35) / 0.35)) * len(txt))
            cursor = "_" if int(bt * 2) % 2 == 0 else " "
            d.text((ctx.W * 0.1, ctx.H * (0.72 if "reel" in ctx.cfg.fx else 0.8)), txt[:n] + cursor, font=mono, fill=(255, 255, 255), anchor="ls")
        elif k == 5 and x > 0.2:
            from ..thumbs import paint
            y = ease("out_back", (x - 0.2) / 0.25)
            font = _font(max(20, int(self.tsize * (0.6 + 0.4 * y))))
            paint(img, (int(ctx.cx), int(ctx.H * 0.45)), self.title, font, "neon", int(8 * s), anchor="mm")
            if x > 0.4:
                d.text((ctx.cx, ctx.H * 0.52), "  ".join(self.artist), font=_font(int(40 * s), True),
                       fill=(255, 255, 255), anchor="mm")
            if x > 0.6 and "reel" not in ctx.cfg.fx:                              # reel: no YouTube pointer, the badge says where
                d.text((ctx.cx, ctx.H * 0.86), "FULL TRACK ↓", font=_font(int(46 * s)), fill=rgb(self._col(0.2, i)),
                       anchor="mm", stroke_width=int(4 * s), stroke_fill=(15, 8, 30))


GOLD = np.array([255.0, 205.0, 80.0])


class DragonStoryboard(Storyboard):
    """The Dragon Coin scene set (see the module docstring); scenes 2 and 3's type comes from Storyboard."""

    def __init__(self, ctx, *args, **kw):
        super().__init__(ctx, *args, **kw)
        W, H = ctx.W, ctx.H
        rng = np.random.default_rng(kw.get("seed", 7) + 1)
        cols = [0.25, 0.5, 0.75]                                                  # a snaking path of 6 rooms
        cells = [(0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (1, 2)]
        self.rooms = [((cols[c] + rng.uniform(-0.04, 0.04)) * W, (0.28 + 0.16 * r + rng.uniform(-0.02, 0.02)) * H,
                       rng.uniform(0.07, 0.1) * W, rng.uniform(0.04, 0.055) * H) for c, r in cells]
        self.burst = rng.uniform(0, 2 * math.pi, 36), rng.uniform(0.5, 1.0, 36), rng.uniform(0, 6, 36)

    def _gold(self, i, k=0.3):
        return GOLD * 0.6 + self._col(k, i) * 0.4

    def _coin(self, d, x, y, r, squash, col, w):
        """A line-art coin seen at an angle: rim, inner ring and a diamond rune; squash 0 = edge-on."""
        a = max(0.06, abs(squash)) * r
        d.ellipse((x - a, y - r, x + a, y + r), outline=col, width=w)
        d.ellipse((x - a * 0.78, y - r * 0.78, x + a * 0.78, y + r * 0.78), outline=col, width=max(1, w // 2))
        if abs(squash) > 0.25:
            q = r * 0.35
            d.polygon([(x, y - q), (x + q * abs(squash), y), (x, y + q), (x - q * abs(squash), y)], outline=col, width=w)

    def draw(self, d, i: int):
        ctx, s = self.ctx, self.ctx.s
        W, H, cx = ctx.W, ctx.H, ctx.cx
        k, x, bt = self._where(i)
        beat = float(ctx.f.beat[i])
        w = max(2, int(4 * s))
        gold = rgb(self._gold(i))
        if k == 0:                                                                 # coin drop, bouncing on the kicks
            floor, r = 0.62 * H, 0.09 * W
            half = ease("out_cubic", x / 0.3) * W / 2
            d.line((cx - half, floor, cx + half, floor), fill=rgb(self._col(0.6, i)), width=w)
            if bt < 1:
                y = -r + (floor - 2 * r) * bt ** 2
            else:
                y = floor - r - 0.25 * H * 0.6 ** (bt - 1) * abs(math.sin(math.pi * (bt - 1)))
            self._coin(d, cx, y, r, math.cos(bt * math.pi * 0.5), gold, w)
            p = bt % 1
            if bt >= 1 and p < 0.4:                                                # dust ring on each landing
                e = ease("out_cubic", p / 0.4)
                d.ellipse((cx - r * (1 + 2 * e), floor - r * 0.2 * e, cx + r * (1 + 2 * e), floor + r * 0.2 * e),
                          outline=rgb(self._col(0.6, i), 1 - e), width=max(1, w // 2))
        elif k == 1:                                                               # the door and the torches
            L, R, top, bot, ar = cx - 0.25 * W, cx + 0.25 * W, 0.42 * H, 0.72 * H, 0.25 * W
            t = np.linspace(math.pi, 2 * math.pi, 40)
            frame = [(L, bot), (L, top)] + [(cx + ar * math.cos(a), top + ar * math.sin(a)) for a in t] + [(R, top), (R, bot)]
            draw_partial(d, frame, ease("out_cubic", x / 0.35), fill=gold, width=w)
            for n in range(9):                                                     # arch stones
                if x > 0.3 + 0.02 * n:
                    a = math.pi + (n + 0.5) * math.pi / 9
                    d.line((cx + ar * math.cos(a), top + ar * math.sin(a), cx + 1.22 * ar * math.cos(a), top + 1.22 * ar * math.sin(a)),
                           fill=rgb(self._col(0.6, i), 0.8), width=max(1, w // 2))
            op = ease("in_out_cubic", (x - 0.5) / 0.4)
            if op > 0:                                                             # light through the opening doors
                gap = (R - L) / 2 * op
                d.polygon([(cx - gap, top), (cx + gap, top), (cx + gap, bot), (cx - gap, bot)], fill=rgb(self._gold(i, 0.1), 0.55 * op))
            for side in (-1, 1):                                                   # door leaves swinging open
                edge = L if side < 0 else R
                inner = cx + side * (R - L) / 2 * op
                d.polygon([(edge, top), (inner, top + 0.03 * H * op), (inner, bot - 0.03 * H * op), (edge, bot)], outline=gold, width=max(1, w // 2))
            if x > 0.2:
                for tx in (cx - 0.38 * W, cx + 0.38 * W):                          # torches flare on the bass
                    ty = 0.5 * H
                    d.line((tx, ty, tx, ty + 0.08 * H), fill=rgb(self._col(0.6, i)), width=w)
                    fh = (0.05 + 0.04 * beat + 0.01 * math.sin(i * 0.9 + tx)) * H
                    d.polygon([(tx, ty - fh), (tx + 0.025 * W, ty - fh * 0.3), (tx, ty), (tx - 0.025 * W, ty - fh * 0.3)],
                              fill=rgb(GOLD * 0.5 + np.array([255, 120, 40]) * 0.5))
        elif k == 2:                                                               # hook, over a faint giant coin
            self._coin(d, cx, ctx.cy, 0.34 * W, math.cos(i / ctx.fps * 0.8), rgb(self._gold(i), 0.3), w)
            self._words(None, self.hook, bt, glow_d=d, i=i)
        elif k == 3:                                                               # the coin flips
            a = ease("in_out_cubic", x / 0.8) * math.pi * 4
            r = 0.25 * W * (1 + 0.04 * beat)
            self._coin(d, cx, 0.42 * H, r, math.cos(a), gold, w)
            if abs(math.cos(a)) < 0.2:                                             # a glint as it turns edge-on
                d.line((cx - r * 0.6, 0.42 * H, cx + r * 0.6, 0.42 * H), fill=rgb((255, 255, 255)), width=w)
        elif k == 4:                                                               # dungeon map, lit room by room
            lit = int(min(len(self.rooms), max(0, bt - 1)))
            for n, (rx, ry, rw, rh) in enumerate(self.rooms):
                box = [(rx - rw, ry - rh), (rx + rw, ry - rh), (rx + rw, ry + rh), (rx - rw, ry + rh), (rx - rw, ry - rh)]
                if n < lit:
                    d.polygon(box[:4], fill=rgb(self._gold(i), 0.35))
                draw_partial(d, box, ease("out_cubic", (x - 0.03 * n) / 0.25), fill=gold if n < lit else rgb(self._col(0.6, i), 0.6),
                             width=max(1, w // 2 + (1 if n < lit else 0)))
                if n and x > 0.2 + 0.03 * n:                                       # corridor from the previous room
                    px, py = self.rooms[n - 1][:2]
                    d.line((px, py, rx, ry), fill=rgb(self._col(0.6, i), 0.5), width=max(1, w // 2))
            if lit:
                rx, ry = self.rooms[lit - 1][:2]
                self._coin(d, rx, ry, 0.03 * W, 1.0, rgb((255, 255, 255)), max(1, w // 2))
        else:                                                                      # treasure burst and the title
            th, sp, spin = self.burst
            t = x * 1.6
            for a, v, sn in zip(th, sp, spin):
                px = cx + math.cos(a) * v * t * 0.6 * W
                py = 0.45 * H + math.sin(a) * v * t * 0.6 * W + 0.5 * t * t * 0.3 * H
                if -50 < py < H + 50:
                    self._coin(d, px, py, 0.025 * W, math.cos(sn + t * 6), rgb(self._gold(i, v), max(0.0, 1 - x)), max(1, w // 2))
            if x > 0.2:
                d.text((cx, H * 0.45), self.title, font=_font(self.tsize), fill=rgb(self._gold(i)), anchor="mm")

    def overlay(self, img: Image.Image, i: int):
        ctx, s = self.ctx, self.ctx.s
        k, x, bt = self._where(i)
        if k in (2, 3):
            return super().overlay(img, i)
        d = ImageDraw.Draw(img)
        if k == 0:
            y = (x - 0.3) / 0.4
            if y > 0:
                txt = f"LEVEL {self.num:02d}"
                d.text((ctx.cx, ctx.H * 0.72), decode(txt, y, i // 2), font=_font(int(90 * s)), fill=(255, 255, 255),
                       anchor="mm", stroke_width=int(5 * s), stroke_fill=(15, 8, 30))
        elif k == 4:
            txt = "LOOT: 1 COIN"
            n = int(min(1.0, max(0.0, (x - 0.35) / 0.35)) * len(txt))
            cursor = "_" if int(bt * 2) % 2 == 0 else " "
            d.text((ctx.W * 0.1, ctx.H * (0.72 if "reel" in ctx.cfg.fx else 0.84)), txt[:n] + cursor, font=_font(int(60 * s), True), fill=(255, 255, 255), anchor="ls")
        elif k == 5 and x > 0.2:
            from ..thumbs import paint
            y = ease("out_back", (x - 0.2) / 0.25)
            font = _font(max(20, int(self.tsize * (0.6 + 0.4 * y))))
            paint(img, (int(ctx.cx), int(ctx.H * 0.45)), self.title, font, "gold", int(8 * s), anchor="mm")
            if x > 0.4:
                d.text((ctx.cx, ctx.H * 0.52), "  ".join(self.artist), font=_font(int(40 * s), True), fill=(255, 255, 255), anchor="mm")
            if x > 0.6 and "reel" not in ctx.cfg.fx:                              # reel: no YouTube pointer, the badge says where
                d.text((ctx.cx, ctx.H * 0.86), "FULL TRACK ↓", font=_font(int(46 * s)), fill=rgb(self._gold(i)),
                       anchor="mm", stroke_width=int(4 * s), stroke_fill=(15, 8, 30))


HEAVY_FONTS = ["C:/Windows/Fonts/seguibl.ttf", "C:/Windows/Fonts/ariblk.ttf", "/System/Library/Fonts/Supplemental/Arial Black.ttf"]


@lru_cache(maxsize=64)
def _heavy(size: int):
    for path in HEAVY_FONTS:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return load_font(size, bold=True)


@lru_cache(maxsize=64)
def _thin(size: int):
    from .phonk import thin_font
    return thin_font(size)


def _fit(text: str, font_fn, size: int, max_w: float) -> int:
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    while size > 30 and probe.textbbox((0, 0), text, font=font_fn(size))[2] > max_w:
        size -= 6
    return size


def _tracked(text: str) -> str:
    """'NO LIMITS' -> 'N O   L I M I T S': the covers' wide letter spacing."""
    return "   ".join(" ".join(w) for w in text.split())


class PhonkStoryboard(Storyboard):
    """The phonk scene set: ignition, gear shifts, a thin hook, a heavy drop, the album sentence, the title.

      0 ignition   "IGNITION" types out thin; a big rev gauge climbs a notch per beat into the red; "03:00 AM"
      1 gears      huge gear numbers 1-4 slam in every two beats, road dashes rushing faster each gear
      2 hook       the caption's first half, thin and wide-tracked, a word per beat
      3 drop       the second half in heavy type with a white flash and a fan of light streaks
      4 sentence   the album's track names one per beat, this one lit; a speedometer counts to 300 KM/H
      5 title      the title huge and thin, the artist, the tagline, "FULL TRACK", fading to black
    """

    def __init__(self, ctx, *args, words: str = "", tagline: str = "", **kw):
        super().__init__(ctx, *args, **kw)
        self.words = [w.strip().upper() for w in words.split(",") if w.strip()]
        self.tagline = tagline.upper().replace(".", "")
        W = ctx.W
        self.tt = _tracked(self.title)
        self.tt_size = _fit(self.tt, _thin, int(150 * ctx.s), 0.88 * W)
        drop = " ".join(self.twist)
        self.drop_size = _fit(drop, _heavy, int(220 * ctx.s), 0.9 * W)
        self.drop_lines = [drop]
        if self.drop_size < 130 * ctx.s and len(self.twist) > 1:               # two big lines beat one small one
            cut = (len(self.twist) + 1) // 2
            self.drop_lines = [" ".join(self.twist[:cut]), " ".join(self.twist[cut:])]
            self.drop_size = min(_fit(l, _heavy, int(220 * ctx.s), 0.9 * W) for l in self.drop_lines)
        self.hook_size = min(_fit(_tracked(w), _thin, int(120 * ctx.s), 0.88 * W) for w in self.hook)

    def _gauge(self, d, i, v, R, c):
        cx, cy = c
        s = self.ctx.s
        a0, sweep = 135, 270
        white, red = rgb(self._col(0.5, i) * 0.3 + 255 * 0.7), (255, 50, 60)
        d.arc((cx - R, cy - R, cx + R, cy + R), a0, a0 + sweep * 0.8, fill=white, width=max(2, int(4 * s)))
        d.arc((cx - R, cy - R, cx + R, cy + R), a0 + sweep * 0.8, a0 + sweep, fill=red, width=max(3, int(10 * s)))
        for n in range(9):
            a = math.radians(a0 + sweep * n / 8)
            d.line((cx + R * 0.86 * math.cos(a), cy + R * 0.86 * math.sin(a), cx + R * math.cos(a), cy + R * math.sin(a)),
                   fill=red if n >= 7 else white, width=max(2, int(4 * s)))
        a = math.radians(a0 + sweep * v)
        d.line((cx, cy, cx + R * 0.9 * math.cos(a), cy + R * 0.9 * math.sin(a)), fill=red if v > 0.8 else (255, 255, 255),
               width=max(3, int(7 * s)))

    def draw(self, d, i: int):
        ctx, s = self.ctx, self.ctx.s
        W, H, cx = ctx.W, ctx.H, ctx.cx
        k, x, bt = self._where(i)
        col = rgb(self._col(0.3, i))
        if k == 0:                                                                 # ignition: rev a notch per beat
            v = min(1.0, (int(bt) + ease("out_back", (bt % 1) / 0.3)) / 7.5)
            self._gauge(d, i, v, 0.3 * W, (cx, 0.52 * H))
        elif k == 1:                                                               # gears and the rushing road
            gear = min(4, int(bt / 2) + 1)
            speed = 0.6 + 0.6 * gear
            for row in range(7):
                y = H * (0.62 + 0.05 * row)
                for n in range(6):
                    xx = ((n / 6 - bt * speed * 0.25 + row * 0.13) % 1.0) * (W + 300 * s) - 150 * s
                    d.line((xx, y, xx + (60 + 30 * gear) * s, y), fill=rgb(self._col(row / 7, i), 0.8), width=max(2, int(5 * s)))
            d.text((cx, 0.36 * H), str(gear), font=_heavy(int(520 * s)), fill=col, anchor="mm")
        elif k == 2:                                                               # hook glow
            self._thin_words(d, i, bt, glow=True)
        elif k == 3:                                                               # the drop: flash and streak fan
            if bt < 0.5:
                d.rectangle((0, 0, W, H), fill=rgb((255, 255, 255), 0.7 * (1 - bt / 0.5)))
            g = ease("out_cubic", bt / 1.5)
            for n in range(7):
                a = math.radians(-150 + n * 20)
                L = g * 1.4 * H
                ox, oy = cx, H * 1.05
                d.line((ox, oy, ox + L * math.cos(a), oy + L * math.sin(a)), fill=rgb(self._col(n / 7, i), 0.9 * (1 - x * 0.6)),
                       width=max(2, int(6 * s)))
            for n, line in enumerate(self.drop_lines):
                d.text((cx, self._drop_y(n)), line, font=_heavy(self.drop_size), fill=col, anchor="mm")
        elif k == 4:                                                               # album sentence glow for this track
            for j, w in enumerate(self.words):
                if bt >= j and w == self.title:
                    d.text((cx, self._word_y(j)), _tracked(w), font=_heavy(self._word_size()), fill=col, anchor="mm")
        elif x > 0.15:                                                             # title glow
            d.text((cx, 0.45 * H), self.tt, font=_thin(self.tt_size), fill=col, anchor="mm")

    def _thin_words(self, d, i, bt, glow=False):
        ctx = self.ctx
        size = self.hook_size
        y0 = ctx.H * 0.5 - (len(self.hook) - 1) * size * 1.3 / 2
        for j, w in enumerate(self.hook):
            if bt < j:
                break
            a = min(1.0, (bt - j) / 0.25)
            fill = rgb(self._col(j * 0.3, i), a) if glow else tuple(int(255 * a) for _ in range(3))
            d.text((ctx.cx, y0 + j * size * 1.3), _tracked(w), font=_thin(size), fill=fill, anchor="mm")

    def _drop_y(self, n):
        return self.ctx.H * 0.42 + (n - (len(self.drop_lines) - 1) / 2) * self.drop_size * 1.05

    def _word_size(self):
        if not hasattr(self, "_wsize"):
            size = int(min(96 * self.ctx.s, 0.62 * self.ctx.H / max(1, len(self.words)) / 1.5))
            self._wsize = min([size] + [_fit(_tracked(w), _heavy, size, 0.9 * self.ctx.W) for w in self.words])
        return self._wsize

    def _word_y(self, j):
        return self.ctx.H * 0.18 + j * self._word_size() * 1.5

    def overlay(self, img: Image.Image, i: int):
        ctx, s = self.ctx, self.ctx.s
        W, H, cx = ctx.W, ctx.H, ctx.cx
        k, x, bt = self._where(i)
        d = ImageDraw.Draw(img)
        if k == 0:
            txt = _tracked("IGNITION")
            n = int(min(1.0, x / 0.4) * len(txt))
            d.text((cx, 0.22 * H), txt[:n], font=_thin(int(70 * s)), fill=(255, 255, 255), anchor="mm")
            d.text((cx, 0.52 * H + 0.3 * W * 0.55), "03:00 AM", font=_font(int(44 * s), True), fill=(200, 200, 210), anchor="mm")
        elif k == 1:
            gear = min(4, int(bt / 2) + 1)
            slam = ease("out_back", ((bt % 2) if gear < 4 or bt < 8 else bt - 6) / 0.35)
            size = max(30, int(520 * s * (1 + 0.5 * (1 - slam))))
            d.text((cx, 0.36 * H), str(gear), font=_heavy(size), fill=(255, 255, 255), anchor="mm",
                   stroke_width=int(8 * s), stroke_fill=(10, 5, 15))
            d.text((cx, 0.36 * H + 330 * s), _tracked("GEAR"), font=_thin(int(48 * s)), fill=(200, 200, 210), anchor="mm")
        elif k == 2:
            self._thin_words(d, i, bt)
        elif k == 3:
            slam = ease("out_back", bt / 0.3)
            for n, line in enumerate(self.drop_lines):
                size = max(30, int(self.drop_size * (1 + 0.6 * (1 - slam))))
                d.text((cx, self._drop_y(n)), line, font=_heavy(size), fill=(255, 255, 255), anchor="mm",
                       stroke_width=int(8 * s), stroke_fill=(10, 5, 15))
        elif k == 4:
            for j, w in enumerate(self.words):
                if bt < j:
                    break
                lit = w == self.title
                d.text((cx, self._word_y(j)), _tracked(w), font=(_heavy if lit else _thin)(self._word_size()),
                       fill=(255, 255, 255) if lit else (110, 110, 125), anchor="mm")
            kmh = int(300 * ease("out_cubic", x / 0.85))
            d.text((cx, 0.8 * H), f"{kmh:03d}", font=_heavy(int(150 * s)), fill=(255, 255, 255), anchor="mm")
            d.text((cx, 0.8 * H + 110 * s), "K M / H", font=_thin(int(40 * s)), fill=(200, 200, 210), anchor="mm")
        elif k == 5:
            if x > 0.15:
                y = ease("out_cubic", (x - 0.15) / 0.3)
                d.text((cx, 0.45 * H), self.tt, font=_thin(self.tt_size), fill=tuple([int(255 * y)] * 3), anchor="mm")
            if x > 0.35:
                d.text((cx, 0.45 * H + self.tt_size * 0.9), _tracked(self.artist), font=_thin(int(44 * s)),
                       fill=rgb(self._col(0.3, i)), anchor="mm")
            if x > 0.45 and self.tagline:
                d.text((cx, 0.45 * H + self.tt_size * 0.9 + 70 * s), self.tagline, font=_thin(int(34 * s)),
                       fill=(170, 170, 185), anchor="mm")
            if x > 0.55:
                d.text((cx, 0.84 * H), "FULL TRACK ↓", font=_font(int(46 * s)), fill=(255, 255, 255), anchor="mm")
            if x > 0.88:                                                           # to black, into the ignition
                fade = (x - 0.88) / 0.12
                img.paste(Image.blend(img, Image.new("RGB", img.size), min(1.0, fade)))


class VoyageStoryboard(PhonkStoryboard):
    """The phonk storyboard flown into space (--story voyage): scenes 0, 1 and 4 change.

      0 launch     "LAUNCH" types out, a countdown ring ticks 3, 2, 1 on the beats, a small black hole opens
      1 warp       WARP 1-4 slams in every two beats while star streaks stretch longer with each step
      4 sentence   the album's track names, this one lit; a light-years counter races up
    """

    def __init__(self, ctx, *args, **kw):
        super().__init__(ctx, *args, **kw)
        rng = np.random.default_rng(kw.get("seed", 7) + 2)
        self.stars = rng.uniform(0, 2 * math.pi, 140), rng.uniform(0, 1, 140), rng.uniform(0.4, 1.0, 140)

    def _hole(self, d, i, r, front=None):
        """A small Gargantua: photon ring, lensed far side over the top, the disk; `front` draws only the
        near side of the disk (over the black disc)."""
        ctx, s = self.ctx, self.ctx.s
        cx, cy = ctx.cx, 0.5 * ctx.H
        gold = rgb(np.array([255.0, 222, 170]) * 0.7 + self._col(0.2, i) * 0.3)
        w = max(2, int(3 * s))
        if front:
            for n in range(3):
                a, b = r * (1.6 + 0.3 * n), r * (0.2 + 0.04 * n)
                d.arc((cx - a, cy - b, cx + a, cy + b), 0, 180, fill=gold, width=max(1, w - n))
            return
        d.arc((cx - 1.12 * r, cy - 1.1 * r, cx + 1.12 * r, cy + 1.1 * r), 180, 360, fill=gold, width=w)
        d.ellipse((cx - 1.03 * r, cy - 1.03 * r, cx + 1.03 * r, cy + 1.03 * r), outline=rgb((255, 245, 225)), width=w)
        for n in range(3):
            a, b = r * (1.6 + 0.3 * n), r * (0.2 + 0.04 * n)
            d.ellipse((cx - a, cy - b, cx + a, cy + b), outline=gold, width=max(1, w - n))

    def _hole_r(self, bt):
        return 0.16 * self.ctx.W * ease("out_back", (bt - 5) / 0.8)

    def draw(self, d, i: int):
        ctx, s = self.ctx, self.ctx.s
        W, H, cx = ctx.W, ctx.H, ctx.cx
        k, x, bt = self._where(i)
        if k == 0:                                                                 # countdown ring, then the hole opens
            R = 0.3 * W
            if 2 <= bt < 5:
                draw_partial(d, polygon(96, R, cx, 0.5 * H), ease("out_cubic", (bt - 2) / 3), fill=rgb(self._col(0.3, i)),
                             width=max(2, int(4 * s)))
            elif bt >= 5:
                self._hole(d, i, self._hole_r(bt))
        elif k == 1:                                                               # warp streaks, longer each step
            level = min(4, int(bt / 2) + 1)
            th, ph, sp = self.stars
            reach = 0.65 * H
            for a, p, v in zip(th, ph, sp):
                r1 = ((p + bt * v * 0.12 * level) % 1.0) * reach
                r0 = r1 * (1 - min(0.9, 0.12 * level * v))
                d.line((cx + r0 * math.cos(a), 0.5 * H + r0 * math.sin(a), cx + r1 * math.cos(a), 0.5 * H + r1 * math.sin(a)),
                       fill=rgb(self._col(v, i), 0.8), width=max(1, int(2 * s)))
            d.text((cx, 0.36 * H), str(level), font=_heavy(int(520 * s)), fill=rgb(self._col(0.3, i)), anchor="mm")
        else:
            super().draw(d, i)

    def overlay(self, img: Image.Image, i: int):
        ctx, s = self.ctx, self.ctx.s
        W, H, cx = ctx.W, ctx.H, ctx.cx
        k, x, bt = self._where(i)
        d = ImageDraw.Draw(img)
        if k == 0:
            txt = _tracked("LAUNCH")
            n = int(min(1.0, bt / 1.5) * len(txt))
            d.text((cx, 0.22 * H), txt[:n], font=_thin(int(70 * s)), fill=(255, 255, 255), anchor="mm")
            if 2 <= bt < 5:
                num = 3 - int(bt - 2)
                pop = ease("out_back", ((bt - 2) % 1) / 0.3)
                d.text((cx, 0.5 * H), str(num), font=_thin(max(30, int(260 * s * (0.6 + 0.4 * pop)))), fill=(255, 255, 255), anchor="mm")
            elif bt >= 5:
                r = self._hole_r(bt)
                if r > 2:
                    d.ellipse((cx - r, 0.5 * H - r, cx + r, 0.5 * H + r), fill=(0, 0, 0))
                    self._hole(d, i, r, front=True)
        elif k == 1:
            level = min(4, int(bt / 2) + 1)
            slam = ease("out_back", (bt % 2) / 0.35)
            size = max(30, int(520 * s * (1 + 0.5 * (1 - slam))))
            d.text((cx, 0.36 * H), str(level), font=_heavy(size), fill=(255, 255, 255), anchor="mm",
                   stroke_width=int(8 * s), stroke_fill=(10, 5, 15))
            d.text((cx, 0.36 * H + 330 * s), _tracked("WARP"), font=_thin(int(48 * s)), fill=(200, 200, 210), anchor="mm")
        elif k == 4:
            for j, w in enumerate(self.words):
                if bt < j:
                    break
                lit = w == self.title
                d.text((cx, self._word_y(j)), _tracked(w), font=(_heavy if lit else _thin)(self._word_size()),
                       fill=(255, 255, 255) if lit else (110, 110, 125), anchor="mm")
            ly = 42.0 * ease("out_cubic", x / 0.85)
            d.text((cx, 0.8 * H), f"{ly:05.2f}", font=_heavy(int(150 * s)), fill=(255, 255, 255), anchor="mm")
            d.text((cx, 0.8 * H + 110 * s), _tracked("LIGHT YEARS"), font=_thin(int(36 * s)), fill=(200, 200, 210), anchor="mm")
        else:
            super().overlay(img, i)
