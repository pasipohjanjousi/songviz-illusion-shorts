"""SUMMER OF '88 theme (--theme blackwater): every song a home-video tape from one summer in Blackwater.

The cover sits sharp on a warm blur of itself (protocol's Gym and Song geometry, so Shorts work too). Over it:

Tape     the camcorder's display: PLAY (REC on the intro), the tape counter and the date stamp, one Friday of
         summer 1988 per song; scanlines, a warm light leak and a tracking glitch on every drop
Tag      SUMMER OF '88, the title, the artist and the track number
Typed    lines of the lyrics typed out like a title card, then fading
TRACKS   one set piece per track number: see the classes below

All pure functions of the frame index (state precomputed), so frames render in any order.
"""
from __future__ import annotations

import datetime as dt
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..palette import rgb
from .fiction import Panel, cover_xy
from .motion import ease
from .protocol import GREY, WHITE, Song, fit, hud_font

ALBUM = "SUMMER OF '88"
SUB = "STORIES FROM BLACKWATER"
SUN, CREAM, RED = (255, 150, 60), (246, 232, 205), (255, 60, 50)

COVERS = {0: "00 - Intro.png", 1: "01 Summer rules - Distro.png", 2: "02 - Player five.png",
          3: "03 - Blackwater Tower Spotify.png", 4: "04 - Friday Lights.png", 5: "05 - Exit88 Suno-Spottari.png",
          6: "06 - Radio after midnight (2).png", 7: "07 Lost and.png", 8: "08 - Lake.png", 9: "09 - Photo.png",
          10: "10 - See you.png"}
# The date stamp: a Friday of summer 1988 per song, and the clock when the tape starts.
DATES = {0: (dt.date(1988, 6, 10), (6, 42)), 1: (dt.date(1988, 6, 17), (15, 15)), 2: (dt.date(1988, 6, 24), (20, 5)),
         3: (dt.date(1988, 7, 1), (19, 20)), 4: (dt.date(1988, 7, 8), (20, 30)), 5: (dt.date(1988, 7, 15), (14, 10)),
         6: (dt.date(1988, 7, 22), (23, 59)), 7: (dt.date(1988, 7, 29), (16, 40)), 8: (dt.date(1988, 8, 26), (19, 10)),
         9: (None, None), 10: (dt.date(1988, 9, 2), (20, 0))}

LINES = {
    0: ["Some towns disappear from maps", "Blackwater did neither", "Blackwater is waking up",
        "Welcome to Summer of '88"],
    1: ["School bell died at 3:15", "Four bikes, one sunset", "No plans", "Best summer ever",
        "Write it down forever"],
    2: ["Pixel Palace glowed", "Between Start and Continue?", "One more coin", "Five tickets, four friends",
        "No explanation"],
    3: ["Race you to the top!", "Meet me at Blackwater Tower", "Last one there buys the fries",
        "Some places keep more stories", "See you Friday"],
    4: ["Friday found us like it always did", "Nobody's keeping score", "Fireflies across the outfield",
        "Think the tower's lit tonight?", "See you Friday"],
    5: ["County Road 12", "Some roads lead you home", "Don't blink", "There's another road",
        "It just isn't marked"],
    6: ["If anyone's still listening", "Only the radio stayed awake", "Who are you talking to?",
        "The clock said 12:17", "The voice said almost"],
    7: ["Please ask at the front desk", "Nobody ever came back for it", "Nothing stays gone forever",
        "It might remember you"],
    8: ["The water didn't move", "Neither did we", "We never said goodbye", "Some summers never really end",
        "One more day"],
    9: ["I don't remember taking this", "There we were", "Memories develop slowly", "Five bicycles",
        "I counted again"],
    10: ["I still take Exit 88", "Some things simply wait", "See you next summer", "Leave the light on",
         "I'm right on time"],
}

OSD = ["C:/Windows/Fonts/OCRAEXT.TTF", "/Library/Fonts/OCR A Std Regular.ttf"]
TYPE = ["C:/Windows/Fonts/courbd.ttf", "/Library/Fonts/Courier New Bold.ttf"]
_fonts: dict = {}


def _font(paths, size):
    key = (paths[0], size)
    if key not in _fonts:
        path = next((p for p in paths if os.path.exists(p)), None)
        _fonts[key] = ImageFont.truetype(path, size) if path else hud_font(size)
    return _fonts[key]


def osd_font(size: int):
    """OCR-A: the camcorder's on-screen display."""
    return _font(OSD, size)


def type_font(size: int):
    """Courier bold: a typewriter title card."""
    return _font(TYPE, size)


def stamp(day: dt.date | None) -> str:
    return "-- -- ----" if day is None else day.strftime("%b %d %Y").upper()


def clock(hm, seconds: float) -> str:
    h, m = hm
    t = h * 60 + m + int(seconds // 60)
    h, m = (t // 60) % 24, t % 60
    return f"{'AM' if h < 12 else 'PM'} {(h % 12) or 12}:{m:02d}"


# ---- shared layers -------------------------------------------------------------------------------------------


class Tape:
    """The camcorder layer: scanlines, edge vignette and a warm leak (one precomputed film), the on-screen
    display, and a tracking glitch for a moment after every drop."""

    GLITCH = 0.35  # seconds

    def __init__(self, ctx, song: Song, track: int):
        self.ctx, self.song, self.track = ctx, song, track
        W, H = ctx.W, ctx.H
        a = np.zeros((H, W), np.float32)
        a[::4] = 26                                                                 # scanlines
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2))
        a += np.clip((r - 0.75) * 160, 0, 130)                                      # vignette
        film = np.zeros((H, W, 4), np.uint8)
        film[..., 3] = a.clip(0, 255).astype(np.uint8)
        leak = np.clip(1 - xx / (0.35 * W), 0, 1) ** 2 * 70                         # warm light leak, left edge
        film[..., 0], film[..., 1], film[..., 2] = 255, 120, 40
        film[..., 3] = np.maximum(film[..., 3], leak.astype(np.uint8))
        rgb_ = film.copy()
        rgb_[a.astype(np.uint8) >= leak.astype(np.uint8), :3] = 0                    # dark where it darkens
        self.film = Image.fromarray(rgb_, "RGBA")
        self.day, self.hm = DATES.get(track, DATES[1])
        s = ctx.s
        self.small, self.big = osd_font(int(30 * s)), osd_font(int(40 * s))

    def date(self, i: int) -> str:
        if self.track == 10 and self.day:                                           # the years roll on to now
            year = 1988 + int(self.song.progress(i) * (2026 - 1988))
            return f"{self.day.strftime('%b %d').upper()} {year}"
        return stamp(self.day)

    def glitch(self, img, i):
        fps = self.ctx.fps
        for dr in self.song.drops:
            x = (i - dr) / (self.GLITCH * fps)
            if 0 <= x < 1:
                a = np.asarray(img).copy()
                rng = np.random.default_rng(i)
                H, W = a.shape[:2]
                for _ in range(5):
                    y0 = int(rng.uniform(0, H - 40))
                    h = int(rng.uniform(8, 60) * self.ctx.s)
                    a[y0:y0 + h] = np.roll(a[y0:y0 + h], int(rng.uniform(-60, 60) * (1 - x) * self.ctx.s), axis=1)
                img.paste(Image.fromarray(a))
                return

    def overlay(self, img, i):
        ctx, s, song = self.ctx, self.ctx.s, self.song
        self.glitch(img, i)
        img.paste(self.film, (0, 0), self.film)
        d = ImageDraw.Draw(img)
        W, H = ctx.W, ctx.H
        m = 40 * s
        top = m if not song.portrait else 0.018 * H
        if self.track == 0:
            if (i // (ctx.fps // 2)) % 2 == 0:
                d.ellipse((m, top + 4 * s, m + 26 * s, top + 30 * s), fill=RED)
            d.text((m + 38 * s, top), "REC", font=self.big, fill=WHITE, anchor="la")
        else:
            d.polygon([(m, top + 2 * s), (m, top + 32 * s), (m + 26 * s, top + 17 * s)], fill=WHITE)
            d.text((m + 38 * s, top), "PLAY", font=self.big, fill=WHITE, anchor="la")
        t = i / ctx.fps
        d.text((W - m, top), f"SP {int(t // 3600)}:{int(t // 60) % 60:02d}:{int(t % 60):02d}", font=self.big,
               fill=WHITE, anchor="ra")
        if song.portrait:
            x, y, anchor = 0.06 * W, 0.765 * H, "ls"
        else:
            x, y, anchor = W - m, H - m, "rs"
        d.text((x, y), self.date(i), font=self.big, fill=(255, 220, 120), anchor=anchor)
        if self.hm:                                                                 # 06: with the clock radio, to 12:17
            now = clock((0, 0), song.progress(i) * 17 * 60) if self.track == 6 else clock(self.hm, t)
            d.text((x, y - 50 * s), now, font=self.small, fill=(255, 220, 120), anchor=anchor)


class Tag:
    """SUMMER OF '88, the title, the artist and the track number (portrait: across the top)."""

    def __init__(self, ctx, song: Song, track: int):
        self.ctx, self.song = ctx, song
        cfg = ctx.cfg
        self.title = " ".join((cfg.title or "").upper().split())
        self.artist = " ".join((cfg.artist or "").upper())
        self.num = f"TRACK {track:02d}" if track else "INTRO"

    def overlay(self, img, i):
        ctx, song, s = self.ctx, self.song, self.ctx.s
        d = ImageDraw.Draw(img)
        a = min(1.0, i / (0.8 * ctx.fps))
        if song.portrait:
            d.text((ctx.W / 2, 0.055 * ctx.H), self.title, font=fit(self.title, 0.9 * ctx.W, int(80 * s), lambda z: hud_font(z, "Bold")),
                   fill=rgb(CREAM, a), anchor="mm")
            d.text((ctx.W / 2, 0.09 * ctx.H), f"{self.artist}   ·   SUMMER OF '88", font=hud_font(int(22 * s), "SemiBold"),
                   fill=rgb(SUN, a), anchor="mm")
            return
        x0, _, x1, _ = song.left
        x, w, y = x0 + 0.12 * (x1 - x0), 0.8 * (x1 - x0), 0.15 * ctx.H
        d.text((x, y), " ".join(ALBUM), font=hud_font(int(24 * s), "SemiBold"), fill=rgb(SUN, a), anchor="la")
        d.text((x, y + 40 * s), self.title, font=fit(self.title, w, int(60 * s), lambda z: hud_font(z, "Bold")),
               fill=rgb(CREAM, a), anchor="la")
        d.text((x, y + 116 * s), self.artist, font=hud_font(int(22 * s), "SemiBold"), fill=rgb(GREY, a), anchor="la")
        d.text((x, y + 152 * s), f"{self.num}  ·  {SUB}", font=hud_font(int(20 * s), "SemiBold"), fill=rgb(GREY, a), anchor="la")


class Typed:
    """The song's lines, typed out like a home-video title card every fourth bar while the song is up."""

    def __init__(self, ctx, song: Song, lines: list[str]):
        self.ctx, self.song, self.lines = ctx, song, lines
        fps = ctx.fps
        bar = song.clock.frames_per_beat * 4
        self.life = int(min(5.5 * fps, 4 * bar))
        t, self.events = int(3 * fps), []
        while lines and t < song.total - self.life:
            if song.energy[min(t, len(song.energy) - 1)] > 0.3:
                self.events.append(t)
                t += int(4 * bar)
            else:
                t += int(bar)
        x0, y0, x1, y1 = song.left
        if song.portrait:
            self.box = (0.06 * ctx.W, y0 + 0.03 * ctx.H, 0.47 * ctx.W)
        else:
            self.box = (x0 + 0.12 * (x1 - x0), 0.52 * ctx.H, x0 + 0.92 * (x1 - x0))
        self.font = type_font(int(30 * ctx.s))

    def overlay(self, img, i):
        k = int(np.searchsorted(self.events, i, side="right")) - 1
        if k < 0:
            return
        x = (i - self.events[k]) / self.life
        if x >= 1:
            return
        line = self.lines[k % len(self.lines)]
        n = int(len(line) * min(1.0, x / 0.35))                                     # typed, then held, then gone
        a = min(1.0, (1 - x) / 0.2)
        x0, y, x1 = self.box
        d = ImageDraw.Draw(img)
        words, rows = line[:n].split(" "), [""]
        for w in words:
            trial = f"{rows[-1]} {w}" if rows[-1] else w
            rows[-1:] = [trial] if d.textlength(trial, font=self.font) <= x1 - x0 else [rows[-1], w]
        s = self.ctx.s
        for r, row in enumerate(rows):
            d.text((x0, y + r * 40 * s), row, font=self.font, fill=rgb(CREAM, a), anchor="la")
        if n < len(line) and (i // 8) % 2 == 0:                                     # the cursor while typing
            cx = x0 + d.textlength(rows[-1], font=self.font) + 4 * s
            d.rectangle((cx, y + (len(rows) - 1) * 40 * s, cx + 14 * s, y + (len(rows) - 1) * 40 * s + 30 * s), fill=rgb(CREAM, a))


# ---- one set piece per track ---------------------------------------------------------------------------------


class Welcome(Panel):
    """00: the town sign, and the tape starts recording (REC in the corner)."""

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        s, a = self.ctx.s, self.fade(i)
        d.text((self.x, self.cy - 90 * s), "WELCOME TO", font=self.label, fill=rgb(GREY, a), anchor="la")
        d.text((self.x, self.cy - 56 * s), "BLACKWATER", font=fit("BLACKWATER", self.w, int(64 * s), lambda z: hud_font(z, "Bold")),
               fill=rgb(CREAM, a), anchor="la")
        d.text((self.x, self.cy + 30 * s), "A SMALL TOWN", font=self.label, fill=rgb(SUN, a), anchor="la")
        d.text((self.x, self.cy + 62 * s), "WITH BIG STORIES", font=self.label, fill=rgb(SUN, a), anchor="la")


class Rules(Panel):
    """01: the summer rules, written in one at a time; rule thirteen comes late, in different ink."""

    RULES = [(0.1, "RULE 1", "NEVER LEAVE YOUR FRIENDS BEHIND"), (0.26, "RULE 2", "NOBODY GETS BLAMED BY NAME"),
             (0.42, "RULE 3", "NEVER TELL THE GROWN-UPS EVERYTHING"), (0.58, "RULE 4", "ALWAYS TAKE THE LONGER WAY HOME"),
             (0.8, "RULE 13", "IF THE LIGHTS COME ON AT BLACKWATER TOWER, DON'T LOOK BACK")]

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        s, p = self.ctx.s, self.song.progress(i)
        shown = [r for r in self.RULES if p >= r[0]]
        if not shown:
            return
        at, name, text = shown[-1]
        x = min(1.0, (p - at) * self.song.total / self.ctx.fps / 2.5)                # written over 2.5 s
        red = name == "RULE 13"
        font = type_font(int(28 * s))
        d.text((self.x, self.cy - 90 * s), "SUMMER RULES", font=self.label, fill=GREY, anchor="la")
        d.text((self.x, self.cy - 52 * s), name, font=hud_font(int(44 * s), "Bold"), fill=RED if red else CREAM, anchor="la")
        words, rows = text[:int(len(text) * x)].split(" "), [""]
        for w in words:
            trial = f"{rows[-1]} {w}" if rows[-1] else w
            rows[-1:] = [trial] if d.textlength(trial, font=font) <= self.w else [rows[-1], w]
        for r, row in enumerate(rows):
            d.text((self.x, self.cy + 8 * s + r * 36 * s), row, font=font, fill=(255, 120, 110) if red else CREAM, anchor="la")


class Arcade(Panel):
    """02: the score climbs on the kicks; INSERT COIN blinks; near the end the high score belongs to PLAYER FIVE."""

    def __init__(self, ctx, song):
        super().__init__(ctx, song)
        self.kicks = song.kicks

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        s, song = self.ctx.s, self.song
        score = 100 * int(np.searchsorted(self.kicks, i, side="right"))
        five = song.progress(i) > 0.72
        blink = (i // (self.ctx.fps // 2)) % 2 == 0
        f, big = osd_font(int(28 * s)), osd_font(int(52 * s))
        d.text((self.x, self.cy - 120 * s), "HIGH SCORE", font=f, fill=(255, 80, 80), anchor="la")
        d.text((self.x, self.cy - 84 * s), f"{max(score, 88880) if not five else score + 99000:06d}", font=big, fill=WHITE, anchor="la")
        d.text((self.x, self.cy - 10 * s), "1UP", font=f, fill=(255, 80, 80), anchor="la")
        d.text((self.x, self.cy + 26 * s), f"{score:06d}", font=big, fill=WHITE, anchor="la")
        if five:
            if blink:
                d.text((self.x, self.cy + 110 * s), "PLAYER FIVE", font=fit("PLAYER FIVE", self.w, int(44 * s), osd_font),
                       fill=(255, 70, 210), anchor="la")
        elif blink:
            d.text((self.x, self.cy + 110 * s), "INSERT COIN", font=f, fill=(120, 230, 255), anchor="la")


class Beacon(Panel):
    """03: the tower's red light blinks on the beat; the warning sign gets crossed out, WELCOME BACK below it."""

    def draw(self, d, i):
        song, ctx = self.song, self.ctx
        x, y = cover_xy(song, 0.78, 0.03)
        on = max(0.0, 1 - (song.clock.beat(i) % 1.0) / 0.4) if i >= song.clock.anchor else 0.3
        for k in range(5, 0, -1):
            r = (4 + 6 * k) * ctx.s
            d.ellipse((x - r, y - r, x + r, y + r), fill=rgb(RED, on * (6 - k) / 5))

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        s, song = self.ctx.s, self.song
        crossed = song.progress(i) > 0.55
        f = hud_font(int(56 * s), "Bold")
        d.rectangle((self.x, self.cy - 110 * s, self.x + self.w, self.cy - 20 * s), fill=(200, 40, 30))
        d.text((self.x + self.w / 2, self.cy - 65 * s), "KEEP OUT", font=f, fill=WHITE, anchor="mm")
        if crossed:
            x = min(1.0, (song.progress(i) - 0.55) * song.total / self.ctx.fps / 1.2)
            d.line([(self.x - 8 * s, self.cy - 65 * s), (self.x - 8 * s + (self.w + 16 * s) * x, self.cy - 65 * s)],
                   fill=(20, 20, 20), width=int(10 * s))
            d.text((self.x, self.cy + 20 * s), "WELCOME BACK"[:int(12 * x)], font=type_font(int(36 * s)), fill=CREAM, anchor="la")


class Field(Panel):
    """04: a scoreboard nobody keeps, fireflies over the outfield, the floodlights flaring on the drops and,
    on the last drop, a light on the tower up the hill."""

    LIGHTS = [(0.12, 0.33), (0.87, 0.39)]
    TOWER = (0.68, 0.43)

    def __init__(self, ctx, song):
        super().__init__(ctx, song)
        rng = np.random.default_rng(4)
        self.flies = rng.uniform(0, 1, (40, 2)) * [1, 0.35] + [0, 0.55], rng.uniform(0, 2 * math.pi, 40), rng.uniform(0.4, 1.2, 40)

    def draw(self, d, i):
        song, ctx = self.song, self.ctx
        t = i / ctx.fps
        (uv, ph, sp), r = self.flies, 3 * ctx.s
        for (u, v), p, q in zip(uv, ph, sp):
            a = max(0.0, math.sin(t * 1.3 * q + p)) ** 4
            x, y = cover_xy(song, (u + 0.01 * math.sin(t * 0.4 + p)) % 1, v + 0.01 * math.cos(t * 0.5 * q))
            d.ellipse((x - r, y - r, x + r, y + r), fill=rgb((210, 255, 120), a))
        for dr in song.drops:
            x = (i - dr) / (1.2 * ctx.fps)
            if 0 <= x < 1:
                for u, v in self.LIGHTS:
                    cx, cy = cover_xy(song, u, v)
                    for k in range(6, 0, -1):
                        rr = (20 + 22 * k) * ctx.s
                        d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=rgb((255, 245, 220), (1 - x) * 0.18 * (7 - k) / 6))
        if song.drops and i >= song.drops[-1]:
            cx, cy = cover_xy(song, *self.TOWER)
            for k in range(4, 0, -1):
                rr = (3 + 4 * k) * ctx.s
                d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=rgb(RED, (5 - k) / 4))

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        s = self.ctx.s
        bars = self.bars(i)
        inning, beat = min(9, bars // 8 + 1), int(self.song.clock.beat(i)) if i >= self.song.clock.anchor else 0
        f, big = hud_font(int(24 * s), "SemiBold"), osd_font(int(48 * s))
        d.text((self.x, self.cy - 120 * s), "BLACKWATER FIELD", font=f, fill=GREY, anchor="la")
        for k, (name, val) in enumerate((("HOME", "--"), ("INNING", f"{inning}"), ("GUEST", "--"))):
            x = self.x + k * self.w / 3
            d.text((x, self.cy - 80 * s), name, font=f, fill=(255, 220, 120), anchor="la")
            d.text((x, self.cy - 48 * s), val, font=big, fill=WHITE, anchor="la")
        for k, (name, n, top) in enumerate((("BALL", beat % 4, 3), ("STRIKE", beat % 3, 2), ("OUT", (beat // 3) % 3, 2))):
            y = self.cy + 40 * s + k * 40 * s
            d.text((self.x, y), name, font=f, fill=(255, 220, 120), anchor="la")
            for j in range(top):
                cx = self.x + 120 * s + j * 34 * s
                d.ellipse((cx, y + 2 * s, cx + 22 * s, y + 24 * s), fill=(255, 210, 90) if j < n else (60, 56, 50))


class Exit(Panel):
    """05: the odometer keeps rolling and the exit stays exactly one mile away."""

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        s = self.ctx.s
        miles = 87.0 + self.song.progress(i) * 24
        y = self.cy - 130 * s
        d.rounded_rectangle((self.x, y, self.x + self.w, y + 170 * s), radius=int(14 * s), fill=(20, 110, 60),
                            outline=WHITE, width=max(2, int(4 * s)))
        d.text((self.x + self.w / 2, y + 50 * s), "EXIT 88", font=hud_font(int(54 * s), "Bold"), fill=WHITE, anchor="mm")
        d.text((self.x + self.w / 2, y + 122 * s), "1 MI", font=hud_font(int(48 * s), "Bold"), fill=WHITE, anchor="mm")
        d.text((self.x, self.cy + 70 * s), "ODOMETER", font=self.label, fill=GREY, anchor="la")
        d.text((self.x, self.cy + 104 * s), f"{miles:07.1f}", font=osd_font(int(48 * s)), fill=WHITE, anchor="la")


class Dial(Panel):
    """06: the radio dial drifts between stations, static on the drops; the clock radio walks to 12:17."""

    trail = False

    def draw(self, d, i):
        song, ctx = self.song, self.ctx
        for dr in song.drops:
            x = (i - dr) / (0.45 * ctx.fps)
            if 0 <= x < 1:
                rng = np.random.default_rng(i)
                for _ in range(int(50 * (1 - x))):
                    y, x0 = rng.uniform(0, ctx.H), rng.uniform(0, ctx.W)
                    d.line([(x0, y), (x0 + rng.uniform(40, 360) * ctx.s, y)], fill=rgb(WHITE, rng.uniform(0.1, 0.45) * (1 - x)),
                           width=max(1, int(rng.integers(1, 4) * ctx.s)))

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        s, song, fps = self.ctx.s, self.song, self.ctx.fps
        t = i / fps
        mhz = 98 + 9 * math.sin(t * 0.11) + 0.6 * math.sin(t * 0.9)
        y = self.cy - 90 * s
        d.text((self.x, y - 34 * s), "FM", font=self.label, fill=GREY, anchor="la")
        d.line([(self.x, y + 20 * s), (self.x + self.w, y + 20 * s)], fill=(120, 110, 90), width=max(1, int(2 * s)))
        for f in range(88, 109, 2):
            x = self.x + (f - 88) / 20 * self.w
            d.line([(x, y + 8 * s), (x, y + 20 * s)], fill=(160, 150, 120), width=1)
            if f % 4 == 0:
                d.text((x, y + 26 * s), f"{f}", font=hud_font(int(16 * s)), fill=GREY, anchor="ma")
        nx = self.x + (mhz - 88) / 20 * self.w
        d.line([(nx, y - 10 * s), (nx, y + 22 * s)], fill=RED, width=max(2, int(4 * s)))
        m = int(17 * song.progress(i))                                              # 12:00 -> 12:17 over the song
        d.text((self.x, self.cy + 30 * s), "CLOCK RADIO", font=self.label, fill=GREY, anchor="la")
        d.text((self.x, self.cy + 64 * s), f"12:{m:02d}", font=osd_font(int(72 * s)), fill=(255, 50, 40), anchor="la")


class Claim(Panel):
    """07: a lost-and-found claim tag, a new unclaimed thing every four bars."""

    ITEMS = ["BASEBALL GLOVE, M V INSIDE THE THUMB", "BLUE BICYCLE BELL", "CASSETTE, FRIDAY, SIDE B",
             "BRASS KEY, STAMPED 88", "ONE EMPTY SPACE, TOP SHELF"]

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        s = self.ctx.s
        k = self.bars(i) // 4
        x = (self.song.clock.bar(i) / 4) % 1.0
        a = self.fade(i) * min(1.0, x / 0.08, (1 - x) / 0.08)
        y = self.cy - 110 * s
        d.rounded_rectangle((self.x, y, self.x + self.w, y + 240 * s), radius=int(10 * s), fill=rgb((236, 220, 180), a))
        d.ellipse((self.x + 18 * s, y + 18 * s, self.x + 38 * s, y + 38 * s), fill=rgb((80, 60, 40), a))
        d.text((self.x + 52 * s, y + 16 * s), "LOST & FOUND", font=hud_font(int(26 * s), "Bold"), fill=rgb((120, 40, 30), a), anchor="la")
        d.text((self.x + 18 * s, y + 58 * s), f"ITEM NO {88 + k % len(self.ITEMS):04d}", font=type_font(int(24 * s)),
               fill=rgb((60, 50, 40), a), anchor="la")
        font = type_font(int(28 * s))
        words, rows = self.ITEMS[k % len(self.ITEMS)].split(), [""]
        for w in words:
            trial = f"{rows[-1]} {w}".strip()
            rows[-1:] = [trial] if d.textlength(trial, font=font) <= self.w - 36 * s else [rows[-1], w]
        for r, row in enumerate(rows):
            d.text((self.x + 18 * s, y + 104 * s + r * 36 * s), row, font=font, fill=rgb((30, 26, 22), a), anchor="la")
        d.text((self.x + 18 * s, y + 206 * s), "UNCLAIMED", font=hud_font(int(22 * s), "Bold"), fill=rgb((180, 40, 30), a), anchor="la")


class Sunset(Panel):
    """08: the light goes down over the song; the sunset countdown reaches zero at the end."""

    def overlay(self, img, i):
        ctx, s, song = self.ctx, self.ctx.s, self.song
        p = song.progress(i)
        dusk = 0.35 * ease("in_cubic", p)
        if dusk > 0.01:
            img.paste(Image.blend(img, Image.new("RGB", img.size, (20, 14, 40)), dusk))
        left = max(0.0, (song.total - i) / ctx.fps)
        d = ImageDraw.Draw(img)
        d.text((self.x, self.cy - 60 * s), "SUNSET IN", font=self.label, fill=GREY, anchor="la")
        d.text((self.x, self.cy - 20 * s), f"{int(left // 60):02d}:{int(left % 60):02d}", font=osd_font(int(64 * s)),
               fill=WHITE, anchor="la")
        d.text((self.x, self.cy + 70 * s), "LAST DAY OF SUMMER", font=self.label, fill=rgb(SUN), anchor="la")


class Polaroid(Panel):
    """09: the picture develops from white over the first part of the song; a flash on every drop; at the end
    the count: four friends, five bicycles."""

    def overlay(self, img, i):
        ctx, s, song = self.ctx, self.ctx.s, self.song
        p = song.progress(i)
        dev = ease("out_cubic", min(1.0, p / 0.45))
        x0, y0 = song.ox, song.oy
        box = (int(x0), int(y0), int(x0 + song.L), int(y0 + song.L))
        if dev < 1:
            sq = img.crop(box)
            img.paste(Image.blend(sq, Image.new("RGB", sq.size, (238, 232, 222)), 0.88 * (1 - dev)), box[:2])
        for dr in song.drops:
            x = (i - dr) / (0.35 * ctx.fps)
            if 0 <= x < 1:
                img.paste(Image.blend(img, Image.new("RGB", img.size, (255, 255, 255)), 0.7 * (1 - x)))
        d = ImageDraw.Draw(img)
        d.text((self.x, self.cy - 60 * s), "DEVELOPING" if dev < 1 else "DEVELOPED", font=self.label, fill=GREY, anchor="la")
        d.text((self.x, self.cy - 20 * s), f"{int(dev * 100)}%", font=osd_font(int(64 * s)), fill=WHITE, anchor="la")
        if p > 0.75:
            d.text((self.x, self.cy + 70 * s), "FRIENDS   4", font=type_font(int(30 * s)), fill=CREAM, anchor="la")
            d.text((self.x, self.cy + 110 * s), "BICYCLES  5", font=type_font(int(30 * s)), fill=(255, 120, 110), anchor="la")


class NextSummer(Panel):
    """10: the date stamp rolls on through the years to now (Tape); the readout counts them; it ends on
    SEE YOU NEXT SUMMER."""

    def overlay(self, img, i):
        ctx, s, song = self.ctx, self.ctx.s, self.song
        years = int(song.progress(i) * (2026 - 1988))
        d = ImageDraw.Draw(img)
        d.text((self.x, self.cy - 60 * s), "SUMMERS SINCE", font=self.label, fill=GREY, anchor="la")
        d.text((self.x, self.cy - 20 * s), f"{years:02d}", font=osd_font(int(72 * s)), fill=WHITE, anchor="la")
        end = song.total - 8 * ctx.fps
        if i >= end:
            x = min(1.0, (i - end) / ctx.fps)
            text = "SEE YOU NEXT SUMMER"
            d.text((song.c[0], song.oy + 0.86 * song.L), text, font=fit(text, 0.9 * song.L, int(0.09 * song.L), type_font),
                   fill=rgb(CREAM, x), anchor="mm", stroke_width=max(2, int(4 * s)), stroke_fill=rgb((60, 30, 10), x))


TRACKS = {0: Welcome, 1: Rules, 2: Arcade, 3: Beacon, 4: Field, 5: Exit, 6: Dial, 7: Claim, 8: Sunset,
          9: Polaroid, 10: NextSummer}
