"""WORKOUT PROTOCOLS theme (--theme protocol): the hero cover on a gym display, the song as the workout.

Gym        the cover square in the middle (portrait: at the top), the sides a dark blur of it
Ring       neon ring around the hero in the cover's colour: thumps on every kick, its arc fills as the set timer
Pulse      heart-monitor trace along the bottom, one beat per kick, scrolling
Board      left panel: title, artist, HR (rises with the song's energy), REP (bars) and SET (drops start sets)
Shout      the song's own command words slammed on downbeats while it's loud, its big word on each drop
TRACKS     one set piece per track (number from the file name): see the classes below the shared ones

All pure functions of the frame index (state precomputed), so frames render in any order.
"""
from __future__ import annotations

import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..palette import open_art, rgb
from .motion import BarClock, ease
from .text import load_font

ALBUM = "WORKOUT PROTOCOLS"
WHITE, GREY, DIM = (245, 245, 250), (150, 155, 170), (70, 74, 88)

# Command words (from each song's lyrics) and the big word on its drops, by track number.
WORDS = {
    1: (["MOVE", "FEEL", "GROW", "BELIEVE", "LET'S GO", "HERE WE GO"], "IGNITION"),
    2: (["MOVE", "BREATHE", "FLOW", "GO", "STILL ALIVE", "NOT UNDONE"], "SECOND WIND"),
    3: (["AGAIN", "RIGHT ON TIME", "STAY FOCUSED", "OWN THE BEAT", "NEVER LATE"], "AGAIN"),
    4: (["MOVE", "FLOW", "TRUST", "GO", "NO DOUBT", "NO FEAR"], "LOCKED IN"),
    5: (["MOVE", "GROW", "STEP BY STEP", "NO DOUBTS", "KEEP THE PACE", "WIN YOUR RACE"], "BEAT YESTERDAY"),
    6: (["GO", "MOVE", "STAY STRONG", "KEEP IT GOING", "NEVER SLOWING", "+1"], "ONE MORE"),
    7: (["PUSH", "DRIVE", "BREATHE", "GO", "HOLD THE LINE", "STAY HERE"], "REDLINE"),
    8: (["EASY NOW", "STEADY PACE", "FIND THE FLOW", "EVERY BREATH", "EVERY STRIDE"], "ZONE TWO"),
    9: (["NO TIME", "NO PAUSE", "NO FEAR", "NO QUIT", "SHOW UP NOW", "HERE AND NOW"], "NO EXCUSES"),
    10: (["MOVE", "SMILE", "BRING IT BACK", "ONE MORE LAP", "FEELS SO RIGHT"], "GOOD PAIN"),
    11: (["SMILE", "BREATHE", "BELIEVE", "GOOD WORK", "KEEP THE PROMISE"], "SEE YOU TOMORROW"),
    12: (["EVERY SUNRISE", "EVERY SETBACK", "EVERY COMEBACK", "ONE MORE CHANCE"], "WHY WE DO THIS"),
    13: (["ROW", "JUMP", "BREATHE", "BLEED", "ROUND BY ROUND", "NOT TODAY"], "THE GHOST"),
}

# Each track's hero cover (no-text versions), in the album's artwork/cover-source folder.
COVERS = {1: "Ignition no text.png", 2: "02 second no text.png", 3: "03 - EMOM no text.png", 4: "Locked In.png",
          5: "Beat Yesterday.png", 6: "One More.png", 7: "Redline.png", 8: "Zone Two.png", 9: "No Excuses.png",
          10: "Good Pain.png", 11: "See you Tomorrow.png", 12: "Why We Do This.png", 13: "The ghost -Bonus.png"}

BOLD_FONTS = ["C:/Windows/Fonts/impact.ttf", "/Library/Fonts/Impact.ttf", "/usr/share/fonts/truetype/msttcorefonts/Impact.ttf"]
HUD_FONTS = ["C:/Windows/Fonts/bahnschrift.ttf"]
_fonts: dict = {}


def bold_font(size: int):
    """Impact: the gym-poster shout."""
    key = ("bold", size)
    if key not in _fonts:
        path = next((p for p in BOLD_FONTS if os.path.exists(p)), None)
        _fonts[key] = ImageFont.truetype(path, size) if path else load_font(size)
    return _fonts[key]


def hud_font(size: int, style: str = "Bold"):
    """Bahnschrift (DIN-like), for the readouts; any bold font if it's missing."""
    key = ("hud", size, style)
    if key not in _fonts:
        path = next((p for p in HUD_FONTS if os.path.exists(p)), None)
        font = ImageFont.truetype(path, size) if path else load_font(size)
        try:
            font.set_variation_by_name(style)
        except Exception:  # not a variable font: keep its default weight
            pass
        _fonts[key] = font
    return _fonts[key]


def fit(text: str, width: float, size: int, font=bold_font) -> ImageFont.FreeTypeFont:
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    while size > 12 and probe.textlength(text, font=font(size)) > width:
        size -= 4
    return font(size)


def ema(x: np.ndarray, seconds: float, fps: int) -> np.ndarray:
    a, out, v = 1 / max(1.0, seconds * fps), np.empty(len(x), np.float32), float(x[0]) if len(x) else 0.0
    for k, y in enumerate(x):
        v += a * (float(y) - v)
        out[k] = v
    return out


class Song:
    """Everything the layers share: geometry, the cover's colours, kicks, bars, sets, energy, heart rate."""

    def __init__(self, ctx, track: int):
        self.ctx, self.track = ctx, track
        f, W, H = ctx.f, ctx.W, ctx.H
        self.portrait = H > W
        # Portrait (Shorts): everything stays out of the feed's UI, the caption and buttons cover the bottom
        # ~22% and the right ~12%, so the cover shrinks to leave a readout band under it.
        self.L = L = min(W, H) if not self.portrait else int(0.86 * W)
        self.ox, self.oy = ((W - L) / 2, 0.0) if not self.portrait else ((W - L) / 2, 0.11 * H)
        self.c = (self.ox + L / 2, self.oy + L / 2)                                  # cover centre = ring centre
        if not self.portrait:                                                      # panels: the sides of the cover
            self.left, self.right = (0, 0, self.ox, H), (self.ox + L, 0, W, H)
        else:                                                                      # under the cover, side by side
            y, y1 = self.oy + L + 0.01 * H, 0.78 * H
            self.left, self.right = (0, y, W / 2, y1), (W / 2, y, 0.88 * W, y1)
        cols = ctx.palette.colors
        self.accent = tuple(int(v) for v in cols[0])
        self.second = tuple(int(v) for v in cols[1 % len(cols)])
        self.total = max(1, int(round(f.duration * f.fps)))
        self.clock = BarClock(f)
        self.kicks = np.array([int(b) for b in f.beat_frames if f.beat[min(int(b), len(f.beat) - 1)] >= 0.3], int)
        self.drops = sorted(int(d) for d, _ in (f.drops or []))
        self.sets = []                                                            # set starts: drops 30+ s apart
        for d in self.drops:
            if not self.sets or d - self.sets[-1] >= 30 * f.fps:
                self.sets.append(d)
        self.hero = int(max(f.drops, key=lambda d: d[1])[0]) if f.drops else None
        hi = float(np.percentile(f.rms, 95)) or 1.0
        self.energy = np.clip(ema(f.rms / hi, 1.5, f.fps), 0, 1)                   # 0..1, smooth
        self.hr = 86 + 86 * self.energy                                           # heart rate shown on the board
        if track == 8:                                                            # Zone 2: it holds there
            self.hr = 122 + 16 * self.energy

    def panel(self, side: str):
        return self.left if side == "left" else self.right

    def progress(self, i: int) -> float:
        return min(1.0, i / self.total)

    def set_of(self, i: int) -> tuple[int, int, int]:
        """(set number, sets in the song, first frame of this set): a drop starts a new set."""
        k = int(np.searchsorted(self.sets, i, side="right"))
        return k + 1, len(self.sets) + 1, (self.sets[k - 1] if k else 0)

    def rep(self, i: int) -> int:
        n, _, start = self.set_of(i)
        return max(1, int(math.floor(self.clock.bar(i) - self.clock.bar(start))) + 1)

    def kick(self, i: int) -> float:
        """Kick envelope at i: 1 on the kick, falling over a quarter second."""
        k = int(np.searchsorted(self.kicks, i, side="right")) - 1
        if k < 0:
            return 0.0
        return max(0.0, 1 - (i - self.kicks[k]) / (0.25 * self.ctx.fps))


class Gym:
    """Background: the cover sharp in its square, the rest of the frame a dark blur of the same picture."""

    def __init__(self, ctx, song: Song, path):
        W, H, L = ctx.W, ctx.H, song.L
        art = open_art(path).convert("RGB") if path else Image.new("RGB", (L, L), (20, 20, 26))
        scale = max(W / art.width, H / art.height)
        bg = art.resize((int(art.width * scale) + 1, int(art.height * scale) + 1), Image.BILINEAR)
        bg = bg.crop(((bg.width - W) // 2, (bg.height - H) // 2, (bg.width - W) // 2 + W, (bg.height - H) // 2 + H))
        bg = bg.filter(ImageFilter.GaussianBlur(40 * ctx.s)).point(lambda v: int(v * 0.28))
        a = art.width / art.height                                                # portrait posters keep their shape
        w, h = (L, int(L / a)) if a >= 1 else (int(L * a), L)
        sq = art.resize((w, h), Image.LANCZOS)
        e = int(0.03 * L)
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).rectangle((e, e, w - e, h - e), fill=255)
        bg.paste(sq, (int(song.c[0] - w / 2), int(song.c[1] - h / 2)), mask.filter(ImageFilter.GaussianBlur(e / 2)))
        self.img = bg

    def render(self, i: int) -> Image.Image:
        return self.img.copy()


class Ring:
    """The set timer: a dim full ring, the bright arc of the song so far, a thump on every kick."""

    def __init__(self, ctx, song: Song):
        self.ctx, self.song = ctx, song
        self.r = 0.47 * song.L

    def draw(self, d, i):
        s, song = self.ctx.s, self.song
        c, r, col = song.c, self.r, song.accent
        k = song.kick(i)
        rr = r * (1 + 0.012 * k)
        box = (c[0] - rr, c[1] - rr, c[0] + rr, c[1] + rr)
        d.ellipse(box, outline=rgb(col, 0.16), width=max(1, int(3 * s)))
        end = -90 + 360 * song.progress(i)
        if end > -89:
            d.arc(box, -90, end, fill=rgb(col, 0.55 + 0.45 * k), width=max(2, int((5 + 7 * k) * s)))
        a = math.radians(end)                                                     # the timer's head
        hx, hy = c[0] + rr * math.cos(a), c[1] + rr * math.sin(a)
        h = (7 + 6 * k) * s
        d.ellipse((hx - h, hy - h, hx + h, hy + h), fill=rgb(WHITE, 0.9))


class Pulse:
    """Heart-monitor trace along the bottom, scrolling right to left, one heartbeat per kick."""

    trail = False
    SUB = 4                     # samples per frame
    SPAN = 3.0                  # seconds on screen
    BLIP = np.array([0, .08, .12, .05, 0, -.12, 1.0, -.38, 0, .05, .14, .2, .14, .05, 0], np.float32)

    def __init__(self, ctx, song: Song):
        self.ctx, self.song = ctx, song
        f = ctx.f
        n = (song.total + 2) * self.SUB
        sig = np.zeros(n + len(self.BLIP), np.float32)
        for b in song.kicks:
            k = int(b) * self.SUB
            if k < n:
                sig[k:k + len(self.BLIP)] += self.BLIP * (0.45 + 0.55 * float(f.beat[min(int(b), len(f.beat) - 1)]))
        self.sig = sig[:n]
        self.y = (0.935 if not song.portrait else 0.955) * ctx.H
        self.x0, self.x1 = 0.03 * ctx.W, 0.97 * ctx.W
        self.amp = 0.05 * ctx.H if not song.portrait else 0.03 * ctx.H

    def draw(self, d, i):
        n = int(self.SPAN * self.ctx.fps * self.SUB)
        end = i * self.SUB
        idx = np.arange(end - n, end)
        v = np.where(idx >= 0, self.sig[np.clip(idx, 0, len(self.sig) - 1)], 0.0)
        xs = np.linspace(self.x0, self.x1, n)
        ys = self.y - v * self.amp
        col = self.song.accent
        pts = list(zip(xs.tolist(), ys.tolist()))
        d.line(pts, fill=rgb(col, 0.85), width=max(2, int(3 * self.ctx.s)))
        hx, hy = pts[-1]
        h = 6 * self.ctx.s
        d.ellipse((hx - h, hy - h, hx + h, hy + h), fill=rgb(WHITE, 0.95))


class Board:
    """Left panel: the title block, HR, REP and SET."""

    def __init__(self, ctx, song: Song):
        self.ctx, self.song = ctx, song
        x0, y0, x1, y1 = song.left
        self.x, self.w = x0 + 0.12 * (x1 - x0), 0.78 * (x1 - x0)
        s = ctx.s
        cfg = ctx.cfg
        self.title = (cfg.title or "").upper()
        self.title_font = fit(self.title, self.w, int(84 * s))
        self.small = hud_font(int(24 * s), "SemiBold")
        self.label = hud_font(int(26 * s), "SemiBold")
        self.big = hud_font(int(118 * s), "Bold")
        self.mid = hud_font(int(64 * s), "Bold")
        self.artist = " ".join((cfg.artist or "").upper())
        if song.portrait:                                                         # under the cover: compact
            self.top, self.gap = y0 + 0.04 * (y1 - y0), 0.62
        else:
            self.top, self.gap = 0.1 * ctx.H, 1.0

    def overlay(self, img, i):
        ctx, song, s = self.ctx, self.song, self.ctx.s
        d = ImageDraw.Draw(img)
        fade = min(1.0, i / (0.8 * ctx.fps))
        f = lambda c, a=1.0: tuple(int(v * fade * a) for v in c)
        x, y = self.x, self.top
        if song.portrait:                                                         # the title runs across the top
            d.text((ctx.W / 2, 0.055 * ctx.H), self.title, font=fit(self.title, 0.9 * ctx.W, int(96 * s)),
                   fill=f(WHITE), anchor="mm")
            d.text((ctx.W / 2, 0.095 * ctx.H), self.artist + "   ·   " + ALBUM, font=self.small, fill=f(GREY), anchor="mm")
        else:
            d.text((x, y), self.title, font=self.title_font, fill=f(WHITE), anchor="la")
            d.text((x, y + 104 * s), self.artist, font=self.small, fill=f(GREY), anchor="la")
            d.text((x, y + 136 * s), " ".join(ALBUM), font=self.small, fill=f(DIM, 1.6), anchor="la")
            y += 0.2 * ctx.H
        g = self.gap * s
        k = song.kick(i)                                                          # HR: the heart pulses on the kick
        d.text((x, y + 40 * g), "HEART RATE", font=self.label, fill=f(GREY), anchor="la")
        hr = int(round(song.hr[min(i, len(song.hr) - 1)]))
        d.text((x, y + 70 * g), f"{hr}", font=self.big, fill=f(WHITE), anchor="la")
        r = (11 + 7 * k) * s
        hx, hy = x + d.textlength(f"{hr}", font=self.big) + 34 * s, y + 70 * g + 0.45 * self.big.size
        d.ellipse((hx - r, hy - r, hx + r, hy + r), fill=f(song.accent, 0.6 + 0.4 * k))
        n, total, _ = song.set_of(i)
        if song.portrait:                                                         # REP and SET under HR
            ry = y + 70 * g + 130 * s
            d.text((x, ry), f"REP {song.rep(i):02d}", font=self.mid, fill=f(WHITE), anchor="la")
            d.text((x, ry + 72 * s), f"SET {n} / {total}", font=self.label, fill=f(GREY), anchor="la")
            return
        d.text((x, y + 230 * g), "REP", font=self.label, fill=f(GREY), anchor="la")
        d.text((x, y + 260 * g), f"{song.rep(i):02d}", font=self.big, fill=f(WHITE), anchor="la")
        d.text((x, y + 420 * g), "SET", font=self.label, fill=f(GREY), anchor="la")
        d.text((x, y + 450 * g), f"{n} / {total}", font=self.mid, fill=f(song.accent), anchor="la")


class Shout:
    """The song's command words slammed in on downbeats while it's loud; its big word on every drop."""

    LIFE = 1.6   # beats

    def __init__(self, ctx, song: Song, seed: int = 1):
        self.ctx, self.song = ctx, song
        f, clock = ctx.f, song.clock
        words, big = WORDS.get(song.track, WORDS[1])
        fpb = clock.frames_per_beat
        ev = []
        for b in song.kicks:
            b = int(b)
            if b < 2 * f.fps or song.energy[min(b, len(song.energy) - 1)] < 0.55:
                continue
            if round(clock.beat(b)) % 8 == 0 and f.beat[min(b, len(f.beat) - 1)] >= 0.5:   # every other bar
                ev.append((b, words[len(ev) % len(words)], False))
        for dr in song.drops:
            ev = [e for e in ev if abs(e[0] - dr) > 4 * fpb]
            ev.append((dr, big, True))
        ev.sort()
        kept = []
        for e in ev:
            if not kept or e[0] - kept[-1][0] >= 3 * fpb or e[2]:
                kept.append(e)
        self.events, self.frames, self.fpb = kept, [e[0] for e in kept], fpb
        self.y = song.oy + 0.8 * song.L                                            # the floor under the hero

    def overlay(self, img, i):
        k = int(np.searchsorted(self.frames, i, side="right")) - 1
        if k < 0:
            return
        b, word, drop = self.events[k]
        life = self.fpb * self.LIFE * (2.5 if drop else 1)
        x = (i - b) / life
        if x >= 1:
            return
        ctx, song = self.ctx, self.song
        base = (0.17 if drop else 0.11) * song.L
        size = max(10, int(base * (0.55 + 0.45 * ease("out_back", x / 0.2))))
        font = fit(word, 0.92 * song.L, size)
        a = 1 - ease("in_cubic", max(0.0, (x - 0.55) / 0.45))
        d = ImageDraw.Draw(img)
        stroke = max(2, int(font.size / 16))
        d.text((song.c[0], self.y), word, font=font, fill=rgb(WHITE, a), anchor="mm",
               stroke_width=stroke, stroke_fill=rgb(song.accent, 0.8 * a))


# ---- set pieces -----------------------------------------------------------------------------------------------


class Panel:
    """Base for right-panel readouts: geometry and a header."""

    def __init__(self, ctx, song: Song):
        self.ctx, self.song = ctx, song
        x0, y0, x1, y1 = song.right
        self.box = (x0, y0, x1, y1)
        self.x, self.w = x0 + 0.1 * (x1 - x0), 0.8 * (x1 - x0)
        self.cx = (x0 + x1) / 2
        self.cy = y0 + 0.4 * (y1 - y0) if song.portrait else 0.48 * ctx.H
        self.label = hud_font(int(26 * ctx.s), "SemiBold")
        self.big = hud_font(int(118 * ctx.s), "Bold")
        self.mid = hud_font(int(56 * ctx.s), "Bold")

    def fade(self, i):
        return min(1.0, i / (0.8 * self.ctx.fps))


class Fuse(Panel):
    """01 Ignition: 3-2-1-GO on the last beats before the first drop (READY until then), sparks off the ring
    on every drop."""

    def __init__(self, ctx, song):
        super().__init__(ctx, song)
        fpb = song.clock.frames_per_beat
        self.go = next((d for d in song.drops if d >= 4 * fpb), song.clock.anchor)
        self.counts = [(self.go - (3 - k) * fpb, t) for k, t in enumerate(["3", "2", "1"])] + [(self.go, "GO")]
        rng = np.random.default_rng(song.track)
        self.sparks = rng.uniform(0, 2 * math.pi, 48), rng.uniform(0.6, 1.4, 48)

    def draw(self, d, i):                                                         # sparks: neon
        song, ctx = self.song, self.ctx
        for dr in song.drops:
            x = (i - dr) / (1.4 * ctx.fps)
            if 0 <= x < 1:
                for a, v in zip(*self.sparks):
                    r0 = 0.47 * song.L
                    r1 = r0 + ease("out_cubic", x) * v * 0.35 * song.L
                    p = lambda r: (song.c[0] + r * math.cos(a), song.c[1] + r * math.sin(a))
                    d.line([p(r1 - 0.04 * song.L * (1 - x)), p(r1)], fill=rgb(song.accent, 1 - x), width=max(1, int(3 * ctx.s)))

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        song, ctx = self.song, self.ctx
        for t0, text in self.counts:
            x = (i - t0) / song.clock.frames_per_beat
            if 0 <= x < 1 and t0 >= 0:
                a = 1 - ease("in_cubic", x)
                size = int(song.L * (0.36 if text != "GO" else 0.3) * (0.7 + 0.3 * ease("out_back", x / 0.3)))
                d.text(song.c, text, font=bold_font(size), fill=rgb(WHITE, a), anchor="mm",
                       stroke_width=max(2, size // 18), stroke_fill=rgb(song.accent, a))
        d.text((self.x, self.cy - 60 * ctx.s), "STATUS", font=self.label, fill=GREY, anchor="la")
        lit = i >= self.go
        d.text((self.x, self.cy - 20 * ctx.s), "IGNITED" if lit else "READY", font=self.mid,
               fill=song.accent if lit else WHITE, anchor="la")


class Wind(Panel):
    """02 Second Wind: wind streaks across the frame, more of them as the song lifts."""

    def __init__(self, ctx, song):
        super().__init__(ctx, song)
        rng = np.random.default_rng(2)
        n = 40
        self.y = rng.uniform(0.08, 0.9, n) * ctx.H
        self.speed = rng.uniform(0.6, 1.5, n)
        self.len = rng.uniform(0.08, 0.22, n) * ctx.W
        self.phase = rng.uniform(0, 1, n)

    def draw(self, d, i):
        ctx, song = self.ctx, self.song
        e = float(song.energy[min(i, len(song.energy) - 1)])
        t = i / ctx.fps
        for k in range(len(self.y)):
            if k / len(self.y) > 0.2 + 0.8 * e:
                continue
            u = (self.phase[k] + t * self.speed[k] * 0.35) % 1.3 - 0.15
            x = (1 - u) * ctx.W
            d.line([(x, self.y[k]), (x + self.len[k], self.y[k])], fill=rgb(song.second, 0.35 + 0.4 * e),
                   width=max(1, int(2 * ctx.s)))

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        song, s = self.song, self.ctx.s
        e = float(song.energy[min(i, len(song.energy) - 1)])
        d.text((self.x, self.cy - 60 * s), "BREATH", font=self.label, fill=GREY, anchor="la")
        w = self.w * (0.15 + 0.85 * e)
        d.rectangle((self.x, self.cy, self.x + self.w, self.cy + 18 * s), fill=DIM)
        d.rectangle((self.x, self.cy, self.x + w, self.cy + 18 * s), fill=rgb(song.accent))
        d.text((self.x, self.cy + 40 * s), "SECOND WIND" if e > 0.75 else "RECOVER", font=self.mid,
               fill=song.accent if e > 0.75 else WHITE, anchor="la")


class Emom(Panel):
    """03 EMOM: a real every-minute-on-the-minute clock counting 60 down, the round number, a flash on reset."""

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        song, ctx, s = self.song, self.ctx, self.ctx.s
        t = max(0.0, (i - song.clock.anchor) / ctx.fps)
        rnd, left = int(t // 60) + 1, 60 - int(t % 60)
        if i < song.clock.anchor:
            rnd, left = 1, 60
        flash = max(0.0, 1 - (t % 60) / 0.6) if i >= song.clock.anchor and t >= 60 else 0.0
        d.text((self.x, self.cy - 120 * s), "EVERY MINUTE", font=self.label, fill=GREY, anchor="la")
        col = tuple(int(WHITE[c] * (1 - flash) + song.accent[c] * flash) for c in range(3))
        d.text((self.x, self.cy - 80 * s), f"00:{left:02d}", font=self.big, fill=col, anchor="la")
        d.text((self.x, self.cy + 70 * s), f"ROUND {rnd}", font=self.mid, fill=song.accent, anchor="la")


class Lock(Panel):
    """04 Locked In: corner brackets close on the hero on every bar and hold; LOCKED when they meet."""

    def draw(self, d, i):
        song, ctx = self.song, self.ctx
        x = (song.clock.bar(i) % 1.0)
        close = ease("out_cubic", min(1.0, x / 0.25))
        r = song.L * (0.3 - 0.1 * close)
        cx, cy = song.c[0], song.c[1] - 0.08 * song.L
        arm = 0.07 * song.L
        col, w = rgb(song.second, 0.6 + 0.4 * close), max(2, int(4 * ctx.s))
        for sx in (-1, 1):
            for sy in (-1, 1):
                px, py = cx + sx * r, cy + sy * r
                d.line([(px, py - sy * arm), (px, py), (px - sx * arm, py)], fill=col, width=w)

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        song, s = self.song, self.ctx.s
        locked = (song.clock.bar(i) % 1.0) >= 0.25 and i >= song.clock.anchor
        d.text((self.x, self.cy - 60 * s), "TARGET", font=self.label, fill=GREY, anchor="la")
        d.text((self.x, self.cy - 20 * s), "LOCKED" if locked else "ACQUIRING", font=self.mid,
               fill=song.second if locked else WHITE, anchor="la")


class Race(Panel):
    """05 Beat Yesterday (YESTERDAY vs TODAY; today overtakes at the big drop) and 13 The Ghost (YOU vs
    THE GHOST; the ghost stays a step ahead and takes the finish)."""

    def __init__(self, ctx, song, ghost: bool = False):
        super().__init__(ctx, song)
        self.ghost = ghost
        self.names = ("THE GHOST", "YOU") if ghost else ("YESTERDAY", "TODAY")
        hero = song.hero if song.hero is not None else 0.6 * song.total
        self.turn = hero / song.total

    def pace(self, i):
        p = self.song.progress(i)
        if self.ghost:
            return min(1.0, p * 1.04), p * 0.985                                     # it's always just ahead
        return p * 0.97, p * (0.93 + 0.1 * ease("in_out_cubic", (p - self.turn + 0.05) / 0.1))

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        song, s = self.song, self.ctx.s
        a, b = self.pace(i)
        cols = ((170, 120, 255) if self.ghost else GREY, song.accent)
        for k, (name, v) in enumerate(zip(self.names, (a, b))):
            y = self.cy - 90 * s + k * 120 * s
            d.text((self.x, y), name, font=self.label, fill=cols[k], anchor="la")
            d.rectangle((self.x, y + 36 * s, self.x + self.w, y + 54 * s), fill=DIM)
            d.rectangle((self.x, y + 36 * s, self.x + self.w * v, y + 54 * s), fill=rgb(cols[k]))
        ahead = b > a
        msg = ("NOT TODAY" if song.progress(i) > 0.97 else "STAY WITH IT") if self.ghost else ("NEW PR" if ahead else "CHASE IT")
        d.text((self.x, self.cy + 170 * s), msg, font=self.mid, fill=song.accent if ahead or self.ghost else WHITE, anchor="la")


class Plus(Panel):
    """06 One More: every bar a +1 pops off the counter; the rep count runs on through the whole song."""

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        song, ctx, s = self.song, self.ctx, self.ctx.s
        bars = max(0, int(math.floor(song.clock.bar(i))) + 1) if i >= song.clock.anchor else 0
        x = song.clock.bar(i) % 1.0
        d.text((self.x, self.cy - 120 * s), "TOTAL REPS", font=self.label, fill=GREY, anchor="la")
        d.text((self.x, self.cy - 80 * s), f"{bars}", font=self.big, fill=WHITE, anchor="la")
        if bars and x < 0.5:
            a = 1 - x / 0.5
            d.text((self.x + self.w * 0.7, self.cy - 110 * s - 60 * s * x), "+1", font=self.mid,
                   fill=rgb(song.accent, a), anchor="la")
        d.text((self.x, self.cy + 70 * s), "ONE MORE", font=self.mid, fill=song.accent, anchor="la")


class Tach(Panel):
    """07 Redline: a rev counter; the needle rides the loudness, drops pin it into the red with a shake."""

    def needle(self, i):
        song = self.song
        v = float(song.energy[min(i, len(song.energy) - 1)]) * 0.85 + 0.15 * song.kick(i)
        for dr in song.drops:
            x = (i - dr) / (3 * self.ctx.fps)
            if 0 <= x < 1:
                v = max(v, 0.97 + 0.03 * math.sin(i * 2.3))
        return min(1.0, v)

    def geom(self):
        r = 0.42 * self.w
        return (self.cx, self.cy + 0.2 * r), r

    def draw(self, d, i):
        ctx, song = self.ctx, self.song
        (cx, cy), r = self.geom()
        a0, a1 = 150, 390                                                          # degrees, PIL: clockwise from 3 o'clock
        box = (cx - r, cy - r, cx + r, cy + r)
        d.arc(box, a0, a0 + 0.8 * (a1 - a0), fill=rgb(GREY, 0.5), width=max(2, int(6 * ctx.s)))
        d.arc(box, a0 + 0.8 * (a1 - a0), a1, fill=(255, 40, 60), width=max(3, int(10 * ctx.s)))
        a = math.radians(a0 + self.needle(i) * (a1 - a0))
        d.line([(cx, cy), (cx + 0.92 * r * math.cos(a), cy + 0.92 * r * math.sin(a))],
               fill=rgb(song.accent if self.needle(i) < 0.8 else (255, 60, 70)), width=max(2, int(5 * ctx.s)))

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        (cx, cy), r = self.geom()
        s = self.ctx.s
        red = self.needle(i) >= 0.8
        d.text((cx, cy - r - 30 * s), "RPM x1000", font=self.label, fill=GREY, anchor="mm")
        d.text((cx, cy + 0.55 * r), "REDLINE" if red else f"{int(self.needle(i) * 9)}", font=self.mid,
               fill=(255, 60, 70) if red else WHITE, anchor="mm")


class Zones(Panel):
    """08 Zone 2: the five heart-rate zones, the marker calmly holding in zone 2."""

    COLS = [(120, 140, 160), (80, 210, 140), (240, 210, 80), (255, 140, 60), (255, 60, 70)]

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        song, s = self.song, self.ctx.s
        n, gap = 5, 6 * s
        w = (self.w - gap * (n - 1)) / n
        y = self.cy
        d.text((self.x, y - 70 * s), "HEART RATE ZONE", font=self.label, fill=GREY, anchor="la")
        for k in range(n):
            x = self.x + k * (w + gap)
            lit = k == 1
            d.rectangle((x, y, x + w, y + 40 * s), fill=self.COLS[k] if lit else tuple(int(c * 0.3) for c in self.COLS[k]))
            d.text((x + w / 2, y + 20 * s), f"Z{k + 1}", font=self.label, fill=(20, 20, 24) if lit else GREY, anchor="mm")
        e = float(song.energy[min(i, len(song.energy) - 1)])
        mx = self.x + (w + gap) + w * (0.25 + 0.5 * e) + 3 * s * math.sin(i / self.ctx.fps * 2.1)
        d.polygon([(mx, y - 8 * s), (mx - 12 * s, y - 26 * s), (mx + 12 * s, y - 26 * s)], fill=WHITE)
        d.text((self.x, y + 80 * s), "HOLD", font=self.mid, fill=self.COLS[1], anchor="la")


class Smash(Panel):
    """09 No Excuses: an excuse shows up on a downbeat and gets smashed on the next kick."""

    EXCUSES = ["TOO TIRED", "TOMORROW", "NO TIME", "TOO COLD", "MAYBE LATER", "BAD DAY", "TOO HARD", "NOT TODAY"]

    def __init__(self, ctx, song):
        super().__init__(ctx, song)
        fpb = song.clock.frames_per_beat
        self.start = [b for b in song.kicks if round(song.clock.beat(int(b))) % 8 == 4 and b >= song.clock.anchor]
        self.fpb = fpb

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        song, s = self.song, self.ctx.s
        k = int(np.searchsorted(self.start, i, side="right")) - 1
        d.text((self.x, self.cy - 120 * s), "EXCUSE", font=self.label, fill=GREY, anchor="la")
        if k >= 0:
            x = (i - self.start[k]) / self.fpb
            word = self.EXCUSES[k % len(self.EXCUSES)]
            font = fit(word, self.w, int(64 * s), lambda z: hud_font(z, "Bold"))
            y = self.cy - 70 * s
            if x < 2:                                                              # shown, then struck
                d.text((self.x, y), word, font=font, fill=WHITE, anchor="la")
                if x >= 1:
                    tw = d.textlength(word, font=font)
                    d.line([(self.x - 6 * s, y + font.size * 0.55), (self.x + tw + 6 * s, y + font.size * 0.55)],
                           fill=rgb(song.accent), width=max(3, int(8 * s)))
            elif x < 3:
                a = 1 - (x - 2)
                d.text((self.x + 40 * s * (x - 2), y + 30 * s * (x - 2)), word, font=font, fill=rgb(DIM, a * 2), anchor="la")
        d.text((self.x, self.cy + 60 * s), "NO EXCUSES", font=self.mid, fill=song.accent, anchor="la")


class Burn(Panel):
    """10 Good Pain: a burn meter that fills with every kick (and cools slowly); GOOD PAIN when it's full."""

    def __init__(self, ctx, song):
        super().__init__(ctx, song)
        v, out = 0.0, np.zeros(song.total + 1, np.float32)
        kicks = set(int(b) for b in song.kicks)
        for i in range(len(out)):
            v = v * 0.997 + (0.035 if i in kicks else 0.0)
            out[i] = v = min(1.0, v)
        self.level = out

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        song, s = self.song, self.ctx.s
        v = float(self.level[min(i, len(self.level) - 1)])
        h, w = 0.42 * self.ctx.H if not song.portrait else 0.12 * self.ctx.H, 70 * s
        x, y1 = self.x, self.cy + h / 2
        d.text((x, y1 - h - 40 * s), "BURN", font=self.label, fill=GREY, anchor="la")
        d.rectangle((x, y1 - h, x + w, y1), fill=DIM)
        for k in range(int(v * 24)):                                               # cells, orange to red
            u = k / 23
            col = (255, int(170 - 130 * u), int(60 - 40 * u))
            cy = y1 - (k + 1) * h / 24
            d.rectangle((x + 4 * s, cy + 2 * s, x + w - 4 * s, cy + h / 24 - 2 * s), fill=col)
        d.text((x + w + 30 * s, y1 - h / 2), f"{int(v * 100)}%", font=self.mid, fill=WHITE, anchor="lm")
        if v > 0.95:
            d.text((x + w + 30 * s, y1 - h / 2 + 70 * s), "GOOD PAIN", font=self.label, fill=(255, 90, 60), anchor="lm")


class Sunrise(Panel):
    """11 See You Tomorrow: a warm glow rises from the bottom over the song; the outro says DAY 2."""

    def __init__(self, ctx, song):
        super().__init__(ctx, song)
        W, H = ctx.W, ctx.H
        yy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
        self.grad = np.clip(yy, 0, 1) ** 2                                         # 0 at the top, 1 at the bottom
        self.warm = np.array([255, 150, 70], np.float32)

    def overlay(self, img, i):
        song, ctx, s = self.song, self.ctx, self.ctx.s
        p = song.progress(i)
        a = np.asarray(img).astype(np.float32)
        glow = (self.grad * (0.05 + 0.3 * ease("in_out_cubic", p)))[..., None] * self.warm
        a = 255 - (255 - a) * (1 - glow / 255)                                     # screen
        img.paste(Image.fromarray(a.clip(0, 255).astype(np.uint8)))
        d = ImageDraw.Draw(img)
        d.text((self.x, self.cy - 60 * s), "TODAY", font=self.label, fill=GREY, anchor="la")
        d.text((self.x, self.cy - 20 * s), "DONE" if p > 0.9 else f"{int(p * 100)}%", font=self.mid, fill=WHITE, anchor="la")
        end = song.total - 6 * ctx.fps
        if i >= end:
            x = min(1.0, (i - end) / ctx.fps)
            d.text((song.c[0], song.oy + 0.12 * song.L), "SEE YOU TOMORROW", font=fit("SEE YOU TOMORROW", 0.9 * song.L, int(0.1 * song.L)),
                   fill=rgb(WHITE, x), anchor="mm", stroke_width=3, stroke_fill=rgb((255, 150, 70), x))
            d.text((song.c[0], song.oy + 0.21 * song.L), "D A Y   2", font=hud_font(int(40 * s)), fill=rgb((255, 200, 150), x), anchor="mm")


class Crew(Panel):
    """12 Why We Do This: the other heroes join one by one around the ring as the song goes on."""

    def __init__(self, ctx, song, covers):
        super().__init__(ctx, song)
        self.size = int(0.11 * song.L)
        m = Image.new("L", (self.size, self.size), 0)
        ImageDraw.Draw(m).ellipse((0, 0, self.size - 1, self.size - 1), fill=255)
        self.mask = m
        self.faces = []
        for p in covers:
            im = open_art(p).convert("RGB")
            w = min(im.size)
            im = im.crop(((im.width - w) // 2, int(0.08 * im.height), (im.width - w) // 2 + w, int(0.08 * im.height) + w))
            self.faces.append(im.resize((self.size, self.size), Image.LANCZOS))

    def overlay(self, img, i):
        song, ctx = self.song, self.ctx
        n = len(self.faces)
        r = 0.47 * song.L
        for k, face in enumerate(self.faces):
            t0 = (0.08 + 0.8 * k / max(1, n)) * song.total
            if i < t0:
                break
            x = min(1.0, (i - t0) / (0.6 * ctx.fps))
            a = -math.pi / 2 + 2 * math.pi * (k + 0.5) / n
            px, py = song.c[0] + r * math.cos(a), song.c[1] + r * math.sin(a)
            sz = max(4, int(self.size * ease("out_back", x)))
            img.paste(face.resize((sz, sz)), (int(px - sz / 2), int(py - sz / 2)), self.mask.resize((sz, sz)))
        d = ImageDraw.Draw(img)
        s = ctx.s
        joined = sum(1 for k in range(n) if i >= (0.08 + 0.8 * k / max(1, n)) * song.total)
        d.text((self.x, self.cy - 60 * s), "TEAM", font=self.label, fill=GREY, anchor="la")
        d.text((self.x, self.cy - 20 * s), f"{joined + 1} / {n + 1}", font=self.mid, fill=WHITE, anchor="la")


TRACKS = {1: Fuse, 2: Wind, 3: Emom, 4: Lock, 5: Race, 6: Plus, 7: Tach, 8: Zones, 9: Smash, 10: Burn,
          11: Sunrise, 12: Crew, 13: lambda ctx, song: Race(ctx, song, ghost=True)}


# ---- keep up (Shorts) -----------------------------------------------------------------------------------------

# The follow-along move per track and how many beats per rep.
MOVES = {1: ("SQUAT", 2), 2: ("HIGH KNEES", 1), 3: ("KETTLEBELL SWING", 2), 4: ("LUNGE", 2), 5: ("JUMP", 2),
         6: ("PUSH UP", 2), 7: ("PUNCH", 1), 8: ("STEP", 1), 9: ("JUMPING JACK", 2), 10: ("SKATER", 2),
         11: ("DEEP BREATH", 8), 12: ("CLAP", 2), 13: ("BURPEE", 4)}


class KeepUp:
    """A follow-along challenge for a Short: '<MOVE> ON EVERY FLASH' on top, a colour flash on every rep
    from the drop on, the count under the cover, and an end card asking how many you got. No full stops."""

    FLASH, CARD = 0.18, 3.0   # seconds

    def __init__(self, ctx, song: Song):
        from ..render import clip_range
        self.ctx, self.song = ctx, song
        f, fps = ctx.f, ctx.fps
        self.move, per = MOVES.get(song.track, MOVES[1])
        while song.clock.frames_per_beat * per < 0.34 * fps:                      # never more than 3 flashes a second
            per *= 2
        first, end = clip_range(ctx.cfg, f)
        self.card = end - int(self.CARD * fps)
        go = next((d for d in song.drops if first <= d < first + 3 * fps), first + fps)
        beats = [int(b) for b in f.beat_frames if go - 2 <= b < self.card]
        self.reps = np.array(beats[::per], int)
        self.title = f"{self.move} ON EVERY FLASH"
        self.sub = f"{(ctx.cfg.title or '').upper()}   ·   {(ctx.cfg.artist or '').upper()}"
        self.y = (song.oy + song.L + 0.78 * ctx.H) / 2                              # the band under the cover

    def overlay(self, img, i):
        ctx, song, s, W, H = self.ctx, self.song, self.ctx.s, self.ctx.W, self.ctx.H
        n = int(np.searchsorted(self.reps, i, side="right"))
        if i >= self.card:
            img.paste(Image.blend(img, Image.new("RGB", img.size), 0.65))
            d = ImageDraw.Draw(img)
            d.text((W / 2, 0.36 * H), "HOW MANY DID YOU GET", font=fit("HOW MANY DID YOU GET", 0.9 * W, int(110 * s)),
                   fill=WHITE, anchor="mm", stroke_width=int(4 * s), stroke_fill=song.accent)
            d.text((W / 2, 0.5 * H), f"{len(self.reps)}", font=bold_font(int(300 * s)), fill=song.accent, anchor="mm")
            d.text((W / 2, 0.64 * H), "COMMENT YOUR SCORE", font=hud_font(int(54 * s)), fill=WHITE, anchor="mm")
            return
        if n:
            dt = (i - self.reps[n - 1]) / ctx.fps
            if dt < self.FLASH:
                img.paste(Image.blend(img, Image.new("RGB", img.size, song.accent), 0.4 * (1 - dt / self.FLASH)))
        d = ImageDraw.Draw(img)
        d.text((W / 2, 0.055 * H), self.title, font=fit(self.title, 0.92 * W, int(110 * s)), fill=WHITE, anchor="mm",
               stroke_width=int(4 * s), stroke_fill=song.accent)
        d.text((W / 2, 0.095 * H), self.sub, font=hud_font(int(26 * s), "SemiBold"), fill=GREY, anchor="mm")
        if not n:
            d.text((W / 2, self.y), "GET READY", font=bold_font(int(120 * s)), fill=WHITE, anchor="mm")
            return
        pop = 1 + 0.25 * max(0.0, 1 - (i - self.reps[n - 1]) / (0.2 * ctx.fps))
        d.text((W / 2, self.y - 120 * s), "REPS", font=hud_font(int(34 * s), "SemiBold"), fill=GREY, anchor="mm")
        d.text((W / 2, self.y + 20 * s), f"{n}", font=bold_font(int(200 * s * pop)), fill=WHITE, anchor="mm",
               stroke_width=int(5 * s), stroke_fill=song.accent)
