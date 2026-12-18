"""ALIEN ENCOUNTERS theme (--theme encounters): North Arrow's Space Velocity vol 2 as one first-contact mission.

Every track is a MISSION LOG on an 80s cockpit display. The cover is the view through the window (its DepthFlow
plate with --fx depth: artwork/depthflow/NN plate.mp4, as long as the song, one slow move). Left screen: the log
number, title, the track's one GAUGE that changes meaning over the song, and the mission clock. Right screen: the
SIGNAL spectrum and the five CALL dots (they light one per kick after every drop: the album's five-note signature).
On the window: a green glow on the track's main object (OBJECT table, cover shares), and one strong moment on the
big drop (a ring out of the object; 04 a second of static). No lyrics: everything runs on kicks, drops and the
allin1 structure next to the audio (Level from truenorth).
Series link to vol 1 (Space Velocity, theme "space"): its decoding title + artist + info top left, the album
cover badge top right, the corner brackets with the beat dial and T+/BAR/BPM, the timeline, and warp stars behind
everything (with the hyperspace jump on the biggest drop) are vol 1's own layers; the window shrinks to fit."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .background import VideoFrames
from .protocol import Song
from .space import HUD as SpaceHud, WarpStars
from .truenorth import Level, track_of
from .velvet import fit_scale, pixel_mask, ptext

ARTIST = "NORTH ARROW"
INK, PANEL = (5, 6, 18), (12, 14, 38)
GREEN, CYAN, ORANGE, GOLD = (110, 255, 170), (90, 220, 255), (255, 150, 60), (255, 205, 90)
WHITE, DIM, RED = (235, 240, 255), (70, 80, 110), (255, 80, 80)
TITLES = {1: "CARRIER WAVE", 2: "FIRST CONTACT", 3: "THE SILENT SHIP", 4: "MOTHERSHIP", 5: "TRACTOR BEAM",
          6: "DARK SIDE RENDEZVOUS", 7: "SIGNAL LOCK", 8: "ESCORT LIGHTS", 9: "DECODE THE SIGNAL",
          10: "HELLO FROM EARTH", 11: "NEVER ALONE", 12: "EARTHRISE"}
N_TRACKS = len(TITLES)
# The main object per cover (x, y, r as cover shares; read off a 10x10 grid of the covers, 2026-12-03)
OBJECT = {1: (0.42, 0.50, 0.14), 2: (0.72, 0.27, 0.14), 3: (0.56, 0.38, 0.20), 4: (0.65, 0.50, 0.28),
          5: (0.48, 0.50, 0.18), 6: (0.48, 0.48, 0.12), 7: (0.47, 0.71, 0.08), 8: (0.66, 0.55, 0.10),
          9: (0.81, 0.50, 0.09), 10: (0.52, 0.55, 0.18), 11: (0.50, 0.62, 0.14), 12: (0.58, 0.50, 0.15)}
# 09's decoded line (approved by the user 2026-12-04)
MESSAGE = "WE HEAR YOU"
GLYPHS = "?#%&@*"


class Mission(Level):
    """Level (go = first drop, voice = breakdown, finale = the big drop) plus the kick progress go -> finale."""

    def __init__(self, ctx, song: Song, track: int):
        super().__init__(ctx, song, track)
        k = song.kicks
        a, b = np.searchsorted(k, self.go), np.searchsorted(k, self.finale, side="right")
        steps = np.searchsorted(k, np.arange(song.total), side="right") - a
        self.p = (steps / max(1, b - a)).clip(0, 1)                                 # 0 before go, 1 from the finale
        self.p[:self.go] = 0
        self.p[self.finale:] = 1
        # 12: the cockpit switches off piece by piece from the breakdown to the end card (6 pieces)
        self.off = np.linspace(min(self.voice, self.end - ctx.fps), self.end - ctx.fps, 6).astype(int)

    def calls(self, i) -> int:
        """Kicks since the latest drop (the five call dots light one per kick)."""
        d = [x for x in self.song.drops if x <= i]
        if not d:
            return -1
        k = self.song.kicks
        return int(np.searchsorted(k, i, side="right") - np.searchsorted(k, d[-1]))

    def on(self, i, piece) -> bool:
        """12 only: is HUD piece 0..5 still on? (a short flicker just before it goes)"""
        if self.track != N_TRACKS:
            return True
        t = self.off[piece]
        return i < t - 6 or (t - 6 <= i < t and (i // 2) % 2 == 0)


class Scene:
    """Starfield, the window (cover or its plate) with the glow on the main object and the big-drop moment."""

    def __init__(self, ctx, level: Mission, path):
        self.ctx, self.level, self.song = ctx, level, level.song
        L, n = level.song.L, level.track
        cover = Image.open(path).convert("RGB") if path and Path(path).exists() else Image.new("RGB", (64, 64), PANEL)
        self.plate, self.depth = cover.resize((L, L), Image.LANCZOS), None
        plate = Path(path).parent / "depthflow" / f"{n:02d} plate.mp4" if path else None
        if "depth" in {x.strip() for x in ctx.cfg.fx.split(",")} and plate and plate.exists():
            self.depth = VideoFrames(plate, L, L, ctx.fps, 0)
        rng = np.random.default_rng(7)
        self.warp = WarpStars(ctx, count=220, seed=5)                                 # vol 1's star field
        self.ox, self.oy, self.orr = OBJECT.get(n, (0.5, 0.5, 0.15))
        self.noise = rng.integers(0, 255, (8, 96, 96), np.uint8)

    def glow(self, sq, i):
        lv, L = self.level, sq.width
        e = float(self.song.energy[min(i, len(self.song.energy) - 1)])
        k = float(self.song.kick(i)) if lv.chorus(i) else 0.0                        # kicks only in the loud parts
        a = 0.14 + 0.26 * e + 0.18 * k
        col = GOLD if (lv.track in (5, 11) and i >= lv.finale) or lv.track == 10 else GREEN
        q = 8
        g = Image.new("L", (L // q, L // q))
        cx, cy, r = self.ox * L / q, self.oy * L / q, self.orr * L / q * (1.3 + 0.25 * k)
        ImageDraw.Draw(g).ellipse((cx - r, cy - r, cx + r, cy + r), fill=int(255 * a))
        g = g.filter(ImageFilter.GaussianBlur(float(r) * 0.6)).resize((L, L), Image.BILINEAR)
        light = np.asarray(g, np.float32)[..., None] / 255 * np.array(col, np.float32)
        base = np.asarray(sq).astype(np.float32)
        return Image.fromarray((255 - (255 - base) * (1 - light / 255)).astype(np.uint8))

    def moment(self, sq, i):
        """The big drop: two rings out of the object (2 s); 04: one second of static first (the HUD fails)."""
        lv, L, fps = self.level, sq.width, self.ctx.fps
        x = (i - lv.finale) / fps
        if lv.track == 4 and 0 <= x < 1:
            n = Image.fromarray(self.noise[int(i) % 8]).resize((L, L), Image.NEAREST).convert("RGB")
            return Image.blend(sq, n, 0.55 * (1 - x))
        x = (x - (1 if lv.track == 4 else 0)) / 2
        if 0 <= x < 1:
            d = ImageDraw.Draw(sq)
            col = GOLD if lv.track in (5, 10, 11) else GREEN
            for lag in (0.0, 0.25):
                y = x - lag
                if 0 <= y < 1:
                    r = self.orr * L * (0.8 + 4 * y)
                    cx, cy = self.ox * L, self.oy * L
                    w = max(1, int(8 * L / 1080 * (1 - y)))
                    d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=tuple(int(c * (1 - y)) for c in col), width=w)
        return sq

    def render(self, i):
        song, ctx = self.song, self.ctx
        img = Image.new("RGB", (ctx.W, ctx.H), INK)
        d, s = ImageDraw.Draw(img), ctx.s
        self.warp.draw(d, i)
        sq = Image.fromarray(self.depth.frame(i)) if self.depth is not None else self.plate.copy()
        sq = self.moment(self.glow(sq, i), i)
        img.paste(sq, (int(song.ox), int(song.oy)))
        w = max(1, int(3 * s))                                                       # the window frame
        d.rectangle((song.ox - w, song.oy - w, song.ox + song.L + w - 1, song.oy + song.L + w - 1), outline=CYAN, width=w)
        return img


def gauge(lv: Mission, i, fps):
    """The track's one readout: (label, value, bar 0..1 or None, status, status colour)."""
    n, p, after = lv.track, float(lv.p[min(i, len(lv.p) - 1)]), i >= lv.finale
    if n == 1:
        return "SIGNAL", f"{int(100 * p)}%", p, "ORIGIN  NOT EARTH" if after else "ORIGIN  UNKNOWN", GREEN if after else ORANGE
    if n == 2:
        return "CONTACT", "ANSWERED" if after else "CALLING", None, "5 PULSES SENT", CYAN
    if n == 3:
        return "LIFE SIGNS", "1" if after else "0", (i / fps / 4) % 1.0, "SCANNING HULL", GREEN if after else DIM
    if n == 4:
        if after:
            return "OBJECT SIZE", "ERROR", None, "SENSOR OVERLOAD", RED
        km = 10 ** (3 * p)                                                          # 1 km -> 1000 km
        return "OBJECT SIZE", f"{km:,.0f} KM", p, "RESCALING", ORANGE
    if n == 5:
        if after:
            return "ENGINE", "0%", 0.0, "BEAM FRIENDLY", GOLD
        return "ENGINE", f"{int(100 * (1 - p))}%", 1 - p, f"ALTITUDE {int(9000 * (1 - p)):,} M", RED
    if n == 6:
        if i < lv.go:
            return "COMMS", "NO LINE", None, "OF SIGHT", DIM
        return "CHANNEL", "OPEN" if after else f"{int(100 * p)}%", p, "HANDSHAKE OK" if after else "DARK SIDE RELAY", GREEN if after else CYAN
    if n == 7:
        return "TARGET", "LOCKED" if after else f"LOCKING {int(100 * p)}%", p, "SIGNAL LOCK", GREEN if after else ORANGE
    if n == 8:
        e = float(lv.song.energy[min(i, len(lv.song.energy) - 1)])
        esc = 0 if i < lv.go else 3 if after else 1 + int(2 * p)
        return "ESCORT", f"{esc}", esc / 3, f"MACH {4 + 6 * e:.1f}", CYAN
    if n == 9:
        shown = int(round(len(MESSAGE) * p))
        txt = "".join(c if k < shown or c == " " else GLYPHS[(i // 3 + k) % len(GLYPHS)] for k, c in enumerate(MESSAGE))
        return "DECODING", f"{int(100 * p)}%", p, txt, GREEN if after else ORANGE
    if n == 10:
        return "TRANSMIT", "SENT" if after else f"{int(100 * p)}%", p, "TO  THEM" if after else "FROM  EARTH", GOLD
    if n == 11:
        return "CREW", "2" if after else "1", None, "NOT ALONE" if after else "SOLO FLIGHT", GOLD if after else CYAN
    return "SYSTEMS", "HOME", None, "POWERING DOWN" if i >= lv.voice else "ORBIT STABLE", CYAN


class Hud:
    """Left: log, title, gauge, clock. Right: SIGNAL spectrum and the five call dots. Cards at start and end."""

    def __init__(self, ctx, level: Mission, album=None):
        self.ctx, self.level, self.song = ctx, level, level.song
        self.badge = None
        if album and Path(album).exists():                                         # vol 1's corner cover
            b, m = max(24, int(0.1 * ctx.M)), int(0.035 * ctx.M)
            self.badge = Image.open(album).convert("RGB").resize((b, b), Image.LANCZOS), (ctx.W - m - b, m)

    def screen(self, d, box):
        x0, y0, x1, y1 = box
        m, s = 0.07 * (x1 - x0), self.ctx.s
        d.rectangle((x0 + m, y0 + m, x1 - m, y1 - m), fill=PANEL, outline=CYAN, width=max(1, int(3 * s)))
        for k in range(int(y0 + m), int(y1 - m), max(2, int(4 * s))):                 # faint CRT lines
            d.line((x0 + m + 3, k, x1 - m - 3, k), fill=(16, 19, 48))
        return x0 + 1.9 * m, y0 + 1.8 * m, x1 - 1.9 * m, y1 - 1.8 * m

    def wrap(self, text, width, scale):
        rows = [""]
        for wd in text.split():
            trial = f"{rows[-1]} {wd}".strip()
            if pixel_mask(trial, 1).width * max(1, round(scale)) <= width or not rows[-1]:
                rows[-1] = trial
            else:
                rows.append(wd)
        return rows

    def left(self, img, d, i):
        lv, s, song, fps = self.level, self.ctx.s, self.song, self.ctx.fps
        if not lv.on(i, 0):
            return
        x0, y0, x1, y1 = self.screen(d, song.left_box)
        w, sc = x1 - x0, (3 if not song.portrait else 2) * s
        y = y0
        head = f"LOG {lv.track:02d}/{N_TRACKS}"
        ptext(img, (x0, y), "MISSION", CYAN, fit_scale("MISSION", w, sc * 0.6))
        ptext(img, (x0, y + 16 * sc), head, GREEN, fit_scale(head, w, sc))
        y += 64 * sc
        if lv.on(i, 2):
            label, value, bar, status, col = gauge(lv, i, fps)
            ptext(img, (x0, y), label, CYAN, fit_scale(label, w, sc * 0.6))
            ptext(img, (x0, y + 18 * sc), value, WHITE, fit_scale(value, w, sc))
            by = y + 50 * sc
            if bar is not None:
                d.rectangle((x0, by, x1, by + 9 * sc), outline=CYAN, width=max(1, int(2 * s)))
                d.rectangle((x0 + 3 * s, by + 3 * s, x0 + 3 * s + (w - 6 * s) * max(0.0, min(1.0, bar)), by + 9 * sc - 3 * s), fill=col)
            yy = by + 22 * sc
            for row in self.wrap(status, w, sc * 0.66):                              # the story line: readable
                ptext(img, (x0, yy), row, col, fit_scale(row, w, sc * 0.66))
                yy += 20 * sc

    def right(self, img, d, i):
        lv, s, song = self.level, self.ctx.s, self.song
        if not lv.on(i, 4):
            return
        x0, y0, x1, y1 = self.screen(d, song.right_box)
        w, sc = x1 - x0, (3 if not song.portrait else 2) * s
        ptext(img, (x0, y0), "CALL", CYAN, fit_scale("CALL", w, sc * 0.6))
        rows = 2 if lv.track == 2 else 1                                             # 02: the call and the answer
        c, r = lv.calls(i), w / 10 * 0.8
        for row in range(rows):
            cy = y0 + (30 + 26 * row) * sc
            for k in range(5):
                lit = 0 <= c - 5 * row and k <= c - 5 * row and c < 5 * rows + 4         # light up, hold a beat, go out
                col = (GOLD if lv.track == 11 and i >= lv.finale else GREEN) if lit else DIM
                cx = x0 + r + k * w / 5
                d.ellipse((cx - r * 0.6, cy - r * 0.6, cx + r * 0.6, cy + r * 0.6), fill=col if lit else None, outline=col,
                          width=max(1, int(2 * s)))
        y = y0 + (30 + 26 * rows + 20) * sc
        if lv.on(i, 5) and y1 - y > 70 * sc:                                         # room for the bars
            ptext(img, (x0, y), "SIGNAL", CYAN, fit_scale("SIGNAL", w, sc * 0.6))
            spec = self.ctx.f.spectrum[min(i, len(self.ctx.f.spectrum) - 1)]
            nb, n = len(spec), 14
            top, bot = y + 24 * sc, y1 - 30 * sc
            bw = w / n
            for k in range(n):
                v = float(spec[min(nb - 1, int(k / n * 0.8 * nb))]) ** 1.2
                h = (bot - top) * max(0.03, min(1.0, v))
                d.rectangle((x0 + k * bw + 0.2 * bw, bot - h, x0 + (k + 1) * bw - 0.2 * bw, bot), fill=GREEN)
        ptext(img, (x0, y1 - 18 * sc), ARTIST, DIM, fit_scale(ARTIST, w, sc * 0.5))

    def card(self, img, i):
        lv, song, s, fps = self.level, self.song, self.ctx.s, self.ctx.fps
        L, ox, oy = song.L, song.ox, song.oy
        cx, box = ox + L / 2, (int(ox), int(oy), int(ox + L), int(oy + L))
        if i < 3 * fps:
            a = min(1.0, (3 * fps - i) / (0.8 * fps))
            lines = [(f"MISSION LOG {lv.track:02d}", GREEN, 5), (TITLES[lv.track], WHITE, 3)]
        elif i >= lv.end:
            a = min(1.0, (i - lv.end) / (0.6 * fps))
            if lv.track == N_TRACKS:
                lines = [("MISSION COMPLETE", GREEN, 5), ("", WHITE, 3), ("BACK TO LOG 01", CYAN, 3), (TITLES[1], WHITE, 3)]
            else:
                nxt = lv.track + 1
                lines = [(f"LOG {lv.track:02d} CLOSED", GREEN, 5), ("", WHITE, 3), (f"NEXT  LOG {nxt:02d}", CYAN, 3), (TITLES[nxt], WHITE, 3)]
        else:
            return
        region = img.crop(box)
        img.paste(Image.blend(region, Image.new("RGB", region.size, INK), 0.65 * a), box[:2])
        y = oy + (0.42 if len(lines) == 2 else 0.32) * L
        for text, col, sz in lines:
            if text:
                ptext(img, (cx, y), text, col, fit_scale(text, 0.85 * L, sz * s), "mm", alpha=a)
            y += (0.13 if sz == 5 else 0.09) * L

    def overlay(self, img, i):
        if self.badge is not None and not self.song.portrait:
            img.paste(*self.badge)
        self.left(img, ImageDraw.Draw(img), i)
        self.right(img, ImageDraw.Draw(img), i)
        self.card(img, i)


def setup(r):
    ctx, cfg = r.ctx, r.ctx.cfg
    n = track_of(cfg.audio)
    song = Song(ctx, n)
    W, H = ctx.W, ctx.H
    song.left_box, song.right_box = song.left, song.right
    if not song.portrait:                      # room for vol 1's title block (top) and dial + timeline (bottom)
        song.L = L = int(0.778 * H)
        song.ox, song.oy = (W - L) / 2, 0.176 * H
        song.left_box = (0, 0.215 * H, song.ox, song.oy + L)
        song.right_box = (song.ox + L, song.oy, W, 0.81 * H)
    level = Mission(ctx, song, n)
    r.bg = Scene(ctx, level, cfg.bg)
    r.looks, r.look_of[:] = [([], [], 0.0)], 0
    album = Path(cfg.bg).parent / "Cover.jpg" if cfg.bg else None
    keep = [o for o in r.overlays if type(o).__name__ in ("Text", "Timeline", "Caption")]   # vol 1's own layers
    r.overlays = [Hud(ctx, level, album), SpaceHud(ctx)] + keep
