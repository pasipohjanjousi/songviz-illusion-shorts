"""COMPLETE FICTION theme (--theme fiction): ordinary places, one impossible rule, the song as the signal.

The cover sits sharp on a dark blur of itself (protocol's Gym, Song geometry, so Shorts work too). Around it:

Tag      COMPLETE FICTION, the title, the artist and "04 · FOURTH SIGNAL", decoding in from static
Echo     a few lines of the lyrics surface and fade like half-remembered sentences
signal   an oscilloscope line (layers/waveform.py) beside the cover, and film grain (transmission's Grain)
TRACKS   one impossible thing per track number: see the classes below

All pure functions of the frame index (state precomputed), so frames render in any order.
"""
from __future__ import annotations

import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..palette import open_art, rgb
from .motion import ease
from .protocol import GREY, WHITE, Gym, Song, fit, hud_font

ALBUM = "COMPLETE FICTION"
GOLD, BLUE, RED = (222, 186, 120), (110, 150, 255), (255, 70, 70)

# Each track's cover in the album's artwork/cover-source folder; the Epilogue turns through all of them.
COVERS = {1: "01 - Blue Light.png", 2: "02 - Last Broadcast.png", 3: "03 - The Lighthouse.png",
          4: "04 - The Missing Floor.png", 5: "05 - The Passenger.png", 6: "06 - Tomorrows Weather.png",
          7: "07 - The Borrowed Name.png", 8: "08 - Museum of Lost Things.png", 9: "09 - Archive.png",
          10: "10 - The First Morning.png", 11: "The Complete Fiction.png"}
SIGNALS = {1: "FIRST", 2: "SECOND", 3: "THIRD", 4: "FOURTH", 5: "FIFTH", 6: "SIXTH", 7: "SEVENTH",
           8: "EIGHTH", 9: "NINTH", 10: "FINAL"}

# Lines from each song's lyrics that surface on screen, one at a time.
ECHOES = {
    1: ["nobody knows my name", "round and round we go", "shadows on the radio", "if you hear me, you are me",
        "just one loop behind"],
    2: ["a telephone with no wire", "who's on the last broadcast?", "four blue numbers",
        "keeping all the clocks alive", "I was the last broadcast"],
    3: ["a little farther out than yesterday", "every name is crossed out", "I saw the lighthouse call",
        "it was guiding itself to you"],
    4: ["between twelve and fourteen", "a button nobody presses", "take me to the missing floor",
        "every name was me", "welcome home"],
    5: ["the last train home", "same pair of eyes as mine", "there he is again", "time is what chases us"],
    6: ["light confusion in the east", "a chance of old photographs", "heavy nostalgia by evening",
        "a chance of becoming yourself"],
    7: ["it wasn't mine, but I turned anyway", "still taking sugar?", "names are only borrowed light",
        "this time I answered"],
    8: ["the museum opens after everyone goes home", "nothing here was stolen", "only left behind",
        "I thought I'd lost this"],
    9: ["every page arrives a few seconds early", "one folder waits without a name", "the pen was waiting",
        "the world feels unwritten"],
    10: ["nothing unusual happened", "the kettle boiled", "everything ordinary was enough",
         "morning arrives without asking my name"],
    11: [],
}

SERIF = ["C:/Windows/Fonts/georgia.ttf", "/Library/Fonts/Georgia.ttf", "/usr/share/fonts/truetype/msttcorefonts/Georgia.ttf"]
SERIF_I = ["C:/Windows/Fonts/georgiai.ttf", "/Library/Fonts/Georgia Italic.ttf"]
GLYPHS = "#%&@*+=/<>|01"
_fonts: dict = {}


def serif(size: int, italic: bool = False):
    """Georgia: the book-cover voice (any font if it's missing)."""
    key = (size, italic)
    if key not in _fonts:
        path = next((p for p in (SERIF_I if italic else SERIF) if os.path.exists(p)), None)
        _fonts[key] = ImageFont.truetype(path, size) if path else hud_font(size, "Regular")
    return _fonts[key]


def spaced(text: str) -> str:
    return " ".join(text)


def decode(text: str, x: float, seed: int) -> str:
    """text resolving out of static: x 0..1, letters lock in from left to right."""
    rng = np.random.default_rng(seed)
    n = int(len(text) * max(0.0, min(1.0, x)))
    return text[:n] + "".join(c if c == " " else GLYPHS[rng.integers(len(GLYPHS))] for c in text[n:])


def cover_xy(song: Song, u: float, v: float) -> tuple[float, float]:
    return song.ox + u * song.L, song.oy + v * song.L


def band_box(song: Song, side: str):
    """Landscape: the side panel; portrait: its half of the band under the cover."""
    return song.left if side == "left" else song.right


# ---- shared layers -------------------------------------------------------------------------------------------


class Tag:
    """Album, title, artist and the signal number. It decodes in from static at the start and glitches on drops."""

    def __init__(self, ctx, song: Song, track: int):
        self.ctx, self.song = ctx, song
        cfg = ctx.cfg
        self.title = (cfg.title or "").upper()
        self.artist = spaced((cfg.artist or "").upper())
        self.signal = f"{track:02d}  ·  {SIGNALS[track]} SIGNAL" if track in SIGNALS else "EPILOGUE"

    def text(self, s: str, i: int, salt: int) -> str:
        fps = self.ctx.fps
        x = i / (1.6 * fps)
        for dr in self.song.drops:                                                  # a short glitch on each drop
            g = (i - dr) / (0.5 * fps)
            if 0 <= g < 1:
                x = min(x, g)
        return s if x >= 1 else decode(s, x, i * 31 + salt)

    def overlay(self, img, i):
        ctx, song, s = self.ctx, self.song, self.ctx.s
        d = ImageDraw.Draw(img)
        a = min(1.0, i / (0.6 * ctx.fps))
        if song.portrait:
            d.text((ctx.W / 2, 0.05 * ctx.H), self.text(self.title, i, 1), font=fit(self.title, 0.9 * ctx.W, int(84 * s), serif),
                   fill=rgb(WHITE, a), anchor="mm")
            d.text((ctx.W / 2, 0.088 * ctx.H), self.artist + "   ·   " + spaced(ALBUM), font=hud_font(int(22 * s), "SemiBold"),
                   fill=rgb(GOLD, a), anchor="mm")
            return
        x0, y0, x1, _ = song.left
        x, w = x0 + 0.12 * (x1 - x0), 0.8 * (x1 - x0)
        y = 0.1 * ctx.H
        d.text((x, y), spaced(ALBUM), font=hud_font(int(22 * s), "SemiBold"), fill=rgb(GOLD, a), anchor="la")
        d.text((x, y + 40 * s), self.text(self.title, i, 1), font=fit(self.title, w, int(64 * s), serif),
               fill=rgb(WHITE, a), anchor="la")
        d.text((x, y + 130 * s), self.artist, font=hud_font(int(22 * s), "SemiBold"), fill=rgb(GREY, a), anchor="la")
        d.text((x, y + 178 * s), self.text(self.signal, i, 2), font=hud_font(int(26 * s), "SemiBold"),
               fill=rgb(song.accent, a), anchor="la")


class Echo:
    """The song's lines, one at a time on every fourth bar while the song is up: they fade in, hold, fade out."""

    def __init__(self, ctx, song: Song, lines: list[str]):
        self.ctx, self.song, self.lines = ctx, song, lines
        f, fps = ctx.f, ctx.fps
        bar = song.clock.frames_per_beat * 4
        self.life = int(min(5 * fps, 3.6 * bar))
        t, self.events = int(4 * fps), []
        while lines and t < song.total - self.life:
            if song.energy[min(t, len(song.energy) - 1)] > 0.3:
                self.events.append(t)
                t += int(4 * bar)
            else:
                t += int(bar)
        x0, y0, x1, y1 = song.left
        if song.portrait:                                                           # the left half of the band
            self.box = (0.06 * ctx.W, y0 + 0.03 * ctx.H, 0.47 * ctx.W)
        else:
            self.box = (x0 + 0.12 * (x1 - x0), 0.62 * ctx.H, x0 + 0.92 * (x1 - x0))

    def overlay(self, img, i):
        k = int(np.searchsorted(self.events, i, side="right")) - 1
        if k < 0:
            return
        x = (i - self.events[k]) / self.life
        if x >= 1:
            return
        a = min(1.0, x / 0.2, (1 - x) / 0.25)
        line = self.lines[k % len(self.lines)]
        x0, y, x1 = self.box
        s = self.ctx.s
        d = ImageDraw.Draw(img)
        font = serif(int(34 * s), italic=True)
        words, rows = line.split(), [""]
        for w in words:                                                             # wrap to the box
            trial = f"{rows[-1]} {w}".strip()
            rows[-1:] = [trial] if d.textlength(trial, font=font) <= x1 - x0 else [rows[-1], w]
        for n, row in enumerate(rows):
            d.text((x0, y + n * 46 * s + 8 * s * (1 - a)), row, font=font, fill=rgb((235, 228, 245), 0.9 * a), anchor="la")


class Pages:
    """Epilogue background: every cover of the album in turn, like the pages of a book, crossfading."""

    def __init__(self, ctx, song: Song, folder):
        self.ctx, self.song = ctx, song
        paths = [folder / COVERS[11]] + [folder / COVERS[k] for k in range(1, 11)]
        self.pages = [Gym(ctx, song, p).img for p in paths if p.exists()]
        self.span = song.total / max(1, len(self.pages))

    def page(self, i: int) -> int:
        return min(len(self.pages) - 1, int(i / self.span))

    def render(self, i: int) -> Image.Image:
        k = self.page(i)
        x = (i - k * self.span) / (1.2 * self.ctx.fps)                             # crossfade over 1.2 s
        if k == 0 or x >= 1:
            return self.pages[k].copy()
        return Image.blend(self.pages[k - 1], self.pages[k], ease("in_out_cubic", x))


class Panel:
    """Base for the readout beside the cover (portrait: under it, right half)."""

    def __init__(self, ctx, song: Song):
        self.ctx, self.song = ctx, song
        x0, y0, x1, y1 = song.right
        self.x, self.w = x0 + 0.1 * (x1 - x0), 0.8 * (x1 - x0)
        self.cx = (x0 + x1) / 2
        self.cy = y0 + 0.4 * (y1 - y0) if song.portrait else 0.48 * ctx.H
        s = ctx.s
        self.label = hud_font(int(24 * s), "SemiBold")
        self.big = hud_font(int(96 * s), "Bold")
        self.mid = hud_font(int(48 * s), "Bold")

    def fade(self, i):
        return min(1.0, i / (0.8 * self.ctx.fps))

    def bars(self, i) -> int:
        return max(0, int(math.floor(self.song.clock.bar(i)))) if i >= self.song.clock.anchor else 0


# ---- one impossible thing per track --------------------------------------------------------------------------


class BlueLight(Panel):
    """01: a blue light drifts over the city on its own path; a ring loops out of the jacket on every bar."""

    def draw(self, d, i):
        song, ctx = self.song, self.ctx
        t = i / ctx.fps
        u, v = 0.5 + 0.3 * math.sin(t * 0.21) * math.cos(t * 0.07), 0.4 + 0.16 * math.sin(t * 0.33 + 1)
        cx, cy = cover_xy(song, u, v)
        e = float(song.energy[min(i, len(song.energy) - 1)])
        for k in range(6, 0, -1):                                                   # the orb: halo, then a white core
            r = (8 + 9 * k) * ctx.s * (1 + 0.4 * song.kick(i))
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=rgb(BLUE, (0.3 + 0.3 * e) * (7 - k) / 6))
        r = 7 * ctx.s
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(220, 235, 255))
        x = song.clock.bar(i) % 1.0                                                 # round and round
        rx, ry = cover_xy(song, 0.5, 0.72)
        for k in range(2):
            p = (x + k / 2) % 1.0
            r = (0.04 + 0.3 * p) * song.L
            d.ellipse((rx - r, ry - 0.45 * r, rx + r, ry + 0.45 * r), outline=rgb(BLUE, 0.7 * (1 - p) * (0.4 + e)),
                      width=max(1, int(3 * ctx.s)))

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        s, song = self.ctx.s, self.song
        d.text((self.x, self.cy - 60 * s), "LOOP", font=self.label, fill=GREY, anchor="la")
        d.text((self.x, self.cy - 20 * s), f"{self.bars(i) + 1:03d}", font=self.big, fill=rgb(WHITE, self.fade(i)), anchor="la")
        d.text((self.x, self.cy + 100 * s), "ROUND AND ROUND", font=self.label, fill=rgb(BLUE), anchor="la")


class Broadcast(Panel):
    """02: an ON AIR lamp that flickers on the kick, a clock stuck at 4:03, static bursts on the drops."""

    trail = False

    def draw(self, d, i):
        song, ctx = self.song, self.ctx
        for dr in song.drops:
            x = (i - dr) / (0.45 * ctx.fps)
            if 0 <= x < 1:
                rng = np.random.default_rng(i)
                for _ in range(int(60 * (1 - x))):
                    y = rng.uniform(0, ctx.H)
                    x0 = rng.uniform(0, ctx.W)
                    d.line([(x0, y), (x0 + rng.uniform(40, 400) * ctx.s, y)], fill=rgb(WHITE, rng.uniform(0.1, 0.5) * (1 - x)),
                           width=max(1, int(rng.integers(1, 4) * ctx.s)))

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        s, song = self.ctx.s, self.song
        on = 0.35 + 0.65 * song.kick(i)
        bx, by = self.x, self.cy - 150 * s
        d.rounded_rectangle((bx, by, bx + 190 * s, by + 64 * s), radius=int(8 * s), outline=rgb(RED, on), width=max(2, int(3 * s)))
        d.text((bx + 95 * s, by + 32 * s), "ON AIR", font=self.mid, fill=rgb(RED, on), anchor="mm")
        d.text((self.x, self.cy - 30 * s), "LOCAL TIME", font=self.label, fill=GREY, anchor="la")
        d.text((self.x, self.cy + 8 * s), "4:03", font=self.big, fill=rgb((150, 180, 255), self.fade(i)), anchor="la")


class Beam(Panel):
    """03: the lighthouse turns: its beam sweeps out of the lamp every two bars, widest when it faces you."""

    def draw(self, d, i):
        song, ctx = self.song, self.ctx
        lx, ly = cover_xy(song, 0.497, 0.264)                                       # the lantern room
        ph = 2 * math.pi * (song.clock.bar(i) / 2.0)
        face = math.cos(ph)                                                         # 1: facing you, -1: away
        side = 1 if math.sin(ph) >= 0 else -1
        e = float(song.energy[min(i, len(song.energy) - 1)])
        reach = 1.1 * song.L
        for spread, a in ((0.05, 0.22), (0.11, 0.12), (0.2, 0.06)):
            w = spread * (0.35 + 0.65 * abs(face))
            ang = math.atan2(-0.06, side)                                           # tilted up, like the cover's beam
            pts = [(lx, ly)] + [(lx + reach * math.cos(ang + q * w), ly + reach * math.sin(ang + q * w)) for q in (-1, 1)]
            d.polygon(pts, fill=rgb((255, 232, 180), a * (0.3 + 0.7 * max(0.0, face) ** 2) * (0.5 + 0.5 * e)))
        r = (10 + 30 * max(0.0, face) ** 3) * ctx.s
        d.ellipse((lx - r, ly - r, lx + r, ly + r), fill=rgb((255, 240, 200), 0.8))

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        s = self.ctx.s
        d.text((self.x, self.cy - 60 * s), "DISTANCE OFFSHORE", font=self.label, fill=GREY, anchor="la")
        nm = 1.2 + 0.004 * self.bars(i) * 4                                          # a little farther out every bar
        d.text((self.x, self.cy - 20 * s), f"{nm:.2f} NM", font=self.mid, fill=rgb(WHITE, self.fade(i)), anchor="la")
        d.text((self.x, self.cy + 60 * s), "AND RISING", font=self.label, fill=rgb((255, 220, 160)), anchor="la")


class Floors(Panel):
    """04: the elevator counts the floors on the bars, 12 to 14 with nothing between, except on a drop: 13."""

    LIT = 3.0  # seconds 13 shows after a drop

    def floor(self, i) -> int:
        if any(0 <= i - dr < self.LIT * self.ctx.fps for dr in self.song.drops):
            return 13
        n = [10, 11, 12, 14, 15, 16, 15, 14, 12, 11][self.bars(i) % 10]
        return n

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        s, song = self.ctx.s, self.song
        n = self.floor(i)
        d.text((self.x, self.cy - 120 * s), "FLOOR", font=self.label, fill=GREY, anchor="la")
        col = (200, 120, 255) if n == 13 else WHITE
        d.text((self.x, self.cy - 80 * s), f"{n}", font=hud_font(int(150 * s), "Bold"), fill=rgb(col, self.fade(i)), anchor="la")
        up = (self.bars(i) % 10) < 5
        ax, ay = self.x + 200 * s, self.cy - 30 * s
        tri = [(ax, ay + 24 * s), (ax + 20 * s, ay - 10 * s), (ax + 40 * s, ay + 24 * s)] if up else \
              [(ax, ay - 10 * s), (ax + 20 * s, ay + 24 * s), (ax + 40 * s, ay - 10 * s)]
        d.polygon(tri, fill=rgb(GREY))
        if n == 13:
            d.text((self.x, self.cy + 110 * s), "THIS FLOOR DOES NOT EXIST", font=self.label, fill=rgb((200, 120, 255)), anchor="la")


class Train(Panel):
    """05: city lights stream past the window; the platform sign flips on the bars and ends blank."""

    STOPS = ["RIVERSIDE", "YESTERDAY", "SOMEWHERE ELSE", "THE OTHER SIDE", "AGAIN", "A LIFE NOT CHOSEN"]

    def __init__(self, ctx, song):
        super().__init__(ctx, song)
        rng = np.random.default_rng(5)
        n = 36
        self.v = rng.uniform(0.2, 0.62, n)
        self.speed, self.len = rng.uniform(0.5, 1.4, n), rng.uniform(0.04, 0.16, n)
        self.phase = rng.uniform(0, 1, n)
        self.col = [(255, 200, 120) if c else (120, 170, 255) for c in rng.integers(0, 2, n)]

    def draw(self, d, i):
        song, ctx = self.song, self.ctx
        e = float(song.energy[min(i, len(song.energy) - 1)])
        t = i / ctx.fps
        for k in range(len(self.v)):
            if k / len(self.v) > 0.25 + 0.75 * e:
                continue
            u = 1.15 - ((self.phase[k] + t * self.speed[k] * 0.3) % 1.3)
            x0, y = cover_xy(song, u, self.v[k])
            d.line([(x0, y), (x0 + self.len[k] * song.L, y)], fill=rgb(self.col[k], 0.25 + 0.35 * e), width=max(1, int(2 * ctx.s)))

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        s, song = self.ctx.s, self.song
        last = i >= song.total - 8 * self.ctx.fps
        stop = "" if last else self.STOPS[(self.bars(i) // 2) % len(self.STOPS)]
        x = (song.clock.bar(i) / 2) % 1.0
        d.text((self.x, self.cy - 60 * s), "NEXT STOP", font=self.label, fill=GREY, anchor="la")
        shown = stop if x > 0.08 or last else decode(stop, x / 0.08, i)
        d.text((self.x, self.cy - 20 * s), shown, font=fit(stop or " ", self.w, int(48 * s), lambda z: hud_font(z, "Bold")),
               fill=rgb((255, 210, 120), self.fade(i)), anchor="la")


class Forecast(Panel):
    """06: tomorrow's forecast scrolls along the bottom and the clock runs a day ahead of the song."""

    LINES = ["MOSTLY CLEAR BEFORE SUNRISE", "LIGHT CONFUSION IN THE EAST", "A CHANCE OF OLD PHOTOGRAPHS",
             "MEMORIES AFTER MIDNIGHT", "HEAVY NOSTALGIA BY EVENING", "SCATTERED DAYDREAMS ALONG THE COAST",
             "A WARM WIND FROM THE FUTURE", "SUNNY, WITH A CHANCE OF BECOMING YOURSELF"]

    def __init__(self, ctx, song):
        super().__init__(ctx, song)
        self.ticker = "     ·     ".join(self.LINES) + "     ·     "
        self.font = hud_font(int(30 * ctx.s), "SemiBold")
        self.tw = ImageDraw.Draw(Image.new("L", (1, 1))).textlength(self.ticker, font=self.font)
        self.y = (0.955 if not song.portrait else 0.765) * ctx.H

    def overlay(self, img, i):
        ctx, s, song = self.ctx, self.ctx.s, self.song
        d = ImageDraw.Draw(img)
        t = i / ctx.fps
        d.text((self.x, self.cy - 60 * s), "TOMORROW", font=self.label, fill=GREY, anchor="la")
        d.text((self.x, self.cy - 20 * s), f"+1 DAY  {int(t // 60):02d}:{int(t % 60):02d}", font=self.mid,
               fill=rgb(WHITE, self.fade(i)), anchor="la")
        h = 46 * s
        d.rectangle((0, self.y - h / 2, ctx.W, self.y + h / 2), fill=(14, 12, 34))
        x = -((t * 110 * s) % self.tw)
        while x < ctx.W:
            d.text((x, self.y), self.ticker, font=self.font, fill=(200, 205, 255), anchor="lm")
            x += self.tw


class Names(Panel):
    """07: a HELLO MY NAME IS sticker whose name changes every two bars; the last one is the right one."""

    NAMES = ["ELLA", "THOMAS", "STRANGER", "MARIA", "SOMEONE", "JULES", "THE OTHER ONE", "ALEX", "YESTERDAY"]

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        s, song = self.ctx.s, self.song
        last = i >= song.total - 10 * self.ctx.fps
        name = "ME" if last else self.NAMES[(self.bars(i) // 2) % len(self.NAMES)]
        x = (song.clock.bar(i) / 2) % 1.0
        x0, y0, w, h = self.x, self.cy - 110 * s, self.w, 220 * s
        a = self.fade(i)
        d.rounded_rectangle((x0, y0, x0 + w, y0 + h), radius=int(16 * s), fill=rgb((200, 40, 50), a))
        d.text((x0 + w / 2, y0 + 34 * s), "HELLO", font=hud_font(int(40 * s), "Bold"), fill=rgb(WHITE, a), anchor="mm")
        d.text((x0 + w / 2, y0 + 68 * s), "MY NAME IS", font=hud_font(int(20 * s), "SemiBold"), fill=rgb(WHITE, a), anchor="mm")
        d.rectangle((x0 + 10 * s, y0 + 86 * s, x0 + w - 10 * s, y0 + h - 14 * s), fill=rgb((245, 240, 232), a))
        shown = name if x > 0.1 else decode(name, x / 0.1, i)
        d.text((x0 + w / 2, y0 + 150 * s), shown, font=fit(name, w - 40 * s, int(60 * s), serif),
               fill=rgb((30, 30, 60), a), anchor="mm")


class Exhibit(Panel):
    """08: dust sparkles in the gallery light; a museum label names a lost thing, a new one every four bars."""

    ITEMS = ["ONE MISSING EARRING", "A MAP WITH NOWHERE MARKED", "A BIRTHDAY WISH, STILL FOLDED",
             "AN OLD CAFÉ RECEIPT", "HALF A POSTCARD: HOME", "AN UNOPENED LETTER", "AN EMPTY FRAME, RESERVED"]

    def __init__(self, ctx, song):
        super().__init__(ctx, song)
        rng = np.random.default_rng(8)
        self.dust = rng.uniform(0.05, 0.95, (70, 2)), rng.uniform(0, 2 * math.pi, 70), rng.uniform(0.3, 1.0, 70)

    def draw(self, d, i):
        song, ctx = self.song, self.ctx
        t = i / ctx.fps
        (uv, ph, sp), r = self.dust, 2.2 * ctx.s
        for (u, v), p, q in zip(uv, ph, sp):
            a = max(0.0, math.sin(t * 1.7 * q + p)) ** 3
            x, y = cover_xy(song, u, (v - 0.02 * t * q) % 1.0)
            d.ellipse((x - r, y - r, x + r, y + r), fill=rgb((255, 230, 180), a))

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        s = self.ctx.s
        k = self.bars(i) // 4
        x = ((self.song.clock.bar(i) / 4) % 1.0)
        a = self.fade(i) * min(1.0, x / 0.1, (1 - x) / 0.1)
        item = self.ITEMS[k % len(self.ITEMS)]
        d.text((self.x, self.cy - 70 * s), f"EXHIBIT 08.{k % len(self.ITEMS) + 1:02d}", font=self.label, fill=rgb(GREY, a), anchor="la")
        font = serif(int(34 * s))
        words, rows = item.split(), [""]
        for w in words:
            trial = f"{rows[-1]} {w}".strip()
            rows[-1:] = [trial] if d.textlength(trial, font=font) <= self.w else [rows[-1], w]
        for n, row in enumerate(rows):
            d.text((self.x, self.cy - 30 * s + n * 44 * s), row, font=font, fill=rgb((240, 228, 205), a), anchor="la")
        d.text((self.x, self.cy - 30 * s + len(rows) * 44 * s + 16 * s), "LOST · NOT STOLEN", font=self.label,
               fill=rgb(GOLD, a), anchor="la")


class Archive(Panel):
    """09: the filing clock runs three seconds ahead of the song; near the end one line is left empty."""

    AHEAD = 3.0

    def overlay(self, img, i):
        ctx, s, song = self.ctx, self.ctx.s, self.song
        d = ImageDraw.Draw(img)
        t = min(song.total / ctx.fps, i / ctx.fps + self.AHEAD)
        end = song.total - 12 * ctx.fps
        d.text((self.x, self.cy - 110 * s), "FILED AT", font=self.label, fill=GREY, anchor="la")
        d.text((self.x, self.cy - 72 * s), f"{int(t // 60):02d}:{t % 60:05.2f}", font=self.mid, fill=rgb(WHITE, self.fade(i)), anchor="la")
        d.text((self.x, self.cy + 10 * s), "PAGE", font=self.label, fill=GREY, anchor="la")
        d.text((self.x, self.cy + 46 * s), f"{self.bars(i) + 1:04d}", font=self.mid, fill=rgb(GOLD, self.fade(i)), anchor="la")
        if i >= end:                                                                # the empty line, and the pen
            y = self.cy + 150 * s
            d.line([(self.x, y), (self.x + self.w, y)], fill=rgb(GREY), width=max(1, int(2 * s)))
            if (i // (ctx.fps // 2)) % 2:
                d.rectangle((self.x, y - 40 * s, self.x + 4 * s, y - 6 * s), fill=WHITE)
            if i >= song.total - 4 * ctx.fps:
                d.text((self.x, y + 20 * s), "UNWRITTEN", font=self.label, fill=rgb(GOLD), anchor="la")


class Morning(Panel):
    """10: nothing impossible: a warm sunrise rises over the song and the clock walks to seven."""

    def __init__(self, ctx, song):
        super().__init__(ctx, song)
        yy = np.linspace(0, 1, ctx.H, dtype=np.float32)[:, None]
        self.grad = np.clip(yy, 0, 1) ** 1.5
        self.warm = np.array([255, 170, 90], np.float32)

    def overlay(self, img, i):
        ctx, s, song = self.ctx, self.ctx.s, self.song
        p = song.progress(i)
        a = np.asarray(img).astype(np.float32)
        glow = (self.grad * (0.04 + 0.26 * ease("in_out_cubic", p)))[..., None] * self.warm
        img.paste(Image.fromarray((255 - (255 - a) * (1 - glow / 255)).clip(0, 255).astype(np.uint8)))
        d = ImageDraw.Draw(img)
        m = 5 * 60 + 12 + int(p * 108)                                              # 05:12 -> 07:00
        d.text((self.x, self.cy - 60 * s), "THIS MORNING", font=self.label, fill=GREY, anchor="la")
        d.text((self.x, self.cy - 20 * s), f"{m // 60:02d}:{m % 60:02d}", font=self.big, fill=rgb(WHITE, self.fade(i)), anchor="la")
        if p > 0.94:
            d.text((self.x, self.cy + 100 * s), "EVERY DAY IS A FIRST MORNING", font=self.label,
                   fill=rgb((255, 200, 140), min(1.0, (p - 0.94) / 0.02)), anchor="la")


class Book(Panel):
    """11 Epilogue: the page number of the cover on screen (the background turns through them all)."""

    TITLES = ["COMPLETE FICTION", "BLUE LIGHT", "LAST BROADCAST", "THE LIGHTHOUSE", "THE MISSING FLOOR", "THE PASSENGER",
              "TOMORROW'S WEATHER", "THE BORROWED NAME", "THE MUSEUM OF LOST THINGS", "THE ARCHIVE", "THE FIRST MORNING"]

    pages = None  # set by the theme: the Pages background

    def overlay(self, img, i):
        if self.pages is None:
            return
        d = ImageDraw.Draw(img)
        s = self.ctx.s
        k = self.pages.page(i)
        d.text((self.x, self.cy - 60 * s), "PAGE" if k else "COVER", font=self.label, fill=GREY, anchor="la")
        d.text((self.x, self.cy - 20 * s), f"{k:02d} / 10" if k else "∞", font=self.mid, fill=rgb(WHITE, self.fade(i)), anchor="la")
        t = self.TITLES[k] if k < len(self.TITLES) else ""
        d.text((self.x, self.cy + 50 * s), t, font=fit(t or " ", self.w, int(30 * s), serif), fill=rgb(GOLD), anchor="la")


TRACKS = {1: BlueLight, 2: Broadcast, 3: Beam, 4: Floors, 5: Train, 6: Forecast, 7: Names, 8: Exhibit,
          9: Archive, 10: Morning, 11: Book}
