"""TRUE NORTH theme (--theme truenorth): North Arrow's instrumental album, a pixel hero carrying a banner north.

Every song is a region of the map. The cover sits square in the middle (portrait: on top) with two game screens
beside it. Left: LEVEL, region, DISTANCE TO TRUE NORTH (counts down by kicks across the whole album: 1000 km at
the start of 01, 0 on the biggest drop of 10), a compass that settles on north when the music is loud, and the
region's own readout. Right: the INVENTORY of acoustic voices; each region's voice is collected in its breakdown
(the quietest stretch after the first drop), and on 10 all nine light up on the final drop.
On the square: chunky 8-bit spectrum blocks along the bottom edge, a gold glow around the hero (HERO table, cover
shares; effects stay on the hero), one pixel burst on the biggest drop, and the region touches (06 lightning on
the drops, 07 the ice cracking on the drops). No lyrics, so no cue list: everything comes from the audio.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .background import VideoFrames
from .protocol import Song
from .velvet import fit_scale, pixel_mask, ptext

ALBUM, ARTIST = "TRUE NORTH", "NORTH ARROW"
INK, NAVY = (8, 10, 24), (18, 24, 52)
GOLD, RED, TEAL, WHITE, DIM, GREEN = (255, 200, 70), (225, 50, 50), (60, 200, 190), (240, 240, 235), (90, 95, 120), (120, 255, 150)
TITLES = {1: "PIXEL BANNER", 2: "WIND OVER THE RIDGE", 3: "LANTERN MARKET", 4: "CLOCKWORK VALLEY", 5: "CAMPFIRE SAVE POINT",
          6: "STORM GATE", 7: "FROZEN LAKE", 8: "IRON FORTRESS", 9: "LAST LIGHT CLIMB", 10: "TRUE NORTH"}
COVERS = {k: f"{k:02d} {v.title().replace('Over The', 'Over the')}.jpg" for k, v in TITLES.items()}
VOICES = {1: "GRAND PIANO", 2: "NYLON GUITAR", 3: "KALIMBA", 4: "MUSIC BOX", 5: "CELLO", 6: "TAIKO", 7: "HARP",
          8: "STRING QUARTET", 9: "TIN WHISTLE"}
# Hero centre and size per cover, as cover shares (read off a 10x10 grid of the real covers, 2026-11-21)
HERO = {1: (0.32, 0.73, 0.12), 2: (0.48, 0.67, 0.11), 3: (0.50, 0.75, 0.11), 4: (0.66, 0.71, 0.11), 5: (0.46, 0.80, 0.09),
        6: (0.39, 0.81, 0.12), 7: (0.49, 0.76, 0.08), 8: (0.47, 0.85, 0.08), 9: (0.53, 0.58, 0.10), 10: (0.74, 0.75, 0.11)}
HERO_DEFAULT = (0.36, 0.72, 0.12)
# Region particles over the cover (pixel squares snapped to their own size; streaks are short lines):
# n, colours, drift (cover shares per second), size px at 1080, wobble, blink, streak (dx, dy).
PARTICLES = {
    1: dict(n=24, cols=[(255, 170, 200), (255, 232, 240)], v=(0.035, 0.02), size=6, wob=0.02),        # petals
    2: dict(n=20, cols=[(235, 245, 255)], v=(0.24, 0.0), size=3, wob=0.008, streak=(0.06, 0.0)),        # wind
    3: dict(n=28, cols=[(255, 170, 60), (255, 220, 120)], v=(0.0, -0.04), size=6, wob=0.015, blink=True),  # sparks
    4: dict(n=32, cols=[(230, 220, 180)], v=(0.008, -0.006), size=3, wob=0.02),                         # dust
    5: dict(n=28, cols=[(200, 255, 120), (255, 170, 60)], v=(0.0, -0.012), size=4, wob=0.03, blink=True),  # fireflies
    6: dict(n=60, cols=[(170, 180, 230)], v=(-0.12, 0.9), size=2, streak=(-0.012, 0.05)),              # rain
    7: dict(n=48, cols=[(240, 248, 255)], v=(0.01, 0.06), size=6, wob=0.02),                            # snow
    8: dict(n=34, cols=[(255, 120, 50), (150, 140, 140)], v=(0.01, -0.05), size=4, wob=0.02, blink=True),  # embers
    9: dict(n=24, cols=[(255, 220, 140)], v=(0.0, -0.02), size=6, wob=0.02, blink=True),               # light motes
    10: dict(n=40, cols=[(255, 255, 230), (255, 210, 120)], v=(0.0, 0.0), size=4, blink=True),          # star twinkle
}
FX = ("depth",)                                     # --fx depth: the square is a DepthFlow orbit of the cover

# 9x9 pixel icons for the inventory ("#" = ink, "o" = accent)
ICONS = {
    1: ["#########", "#o#o#o#o#", "#o#o#o#o#", "#########", "#########", "#########", "#.......#", "#.......#", "#.......#"],
    2: ["......##.", ".....##..", "....##...", "...##....", ".oooo....", "oo##oo...", "o####o...", "oo##oo...", ".oooo...."],
    3: ["#########", "#o.o.o.o#", "#o.o.o.o#", "#o.o.o.o#", "#.......#", "#..ooo..#", "#..ooo..#", "#.......#", "#########"],
    4: ["...o.o...", "....o....", "#########", "#ooooooo#", "#o.....o#", "#o.....o#", "#ooooooo#", "#########", "........."],
    5: ["....#....", "....#....", "...ooo...", "..ooooo..", "...o#o...", "..ooooo..", ".ooo#ooo.", "..ooooo..", "....#...."],
    6: [".ooooooo.", "o#######o", "o#.....#o", "o#.....#o", "o#######o", ".ooooooo.", "..#...#..", ".#.....#.", "#.......#"],
    7: ["oooooooo.", "o#.....o.", "o.#....o.", "o..#...o.", "o...#..o.", "o....#.o.", "o.....#o.", "o......o.", "ooooooooo"],
    8: ["...#.....", "...#..o..", "..ooo.o..", ".ooooo...", "..o#o....", ".ooooo...", ".oo#oo...", "..ooo....", "...#....."],
    9: [".........", ".........", "#########", "o#o#o#o##", "#########", ".........", ".........", ".........", "........."],
}


def track_of(audio) -> int:
    m = re.match(r"\d+", Path(audio).stem)
    return int(m[0]) if m else 1


class Level:
    """What the layers share: the song, the first drop, the breakdown (voice moment), the distance curve."""

    def __init__(self, ctx, song: Song, track: int):
        self.ctx, self.song, self.track = ctx, song, track
        fps, total = ctx.fps, song.total
        self.go = next((d for d in song.drops if d >= 4 * fps), song.drops[0] if song.drops else int(8 * fps))
        self.end = total - int(5 * fps)                                             # the region-clear card
        # The voice moment: the breakdown, where the acoustic voice plays alone in every arrangement. From the
        # allin1 structure next to the audio (structure/<song>.json: the first break/solo after the first drop);
        # without one, the quietest 4 s after the first drop, before the last fifth.
        e, win = song.energy, max(1, int(4 * fps))
        seg = Path(ctx.cfg.audio).parent / "structure" / f"{Path(ctx.cfg.audio).stem}.json"
        brk = None
        if seg.exists():
            segs = json.loads(seg.read_text(encoding="utf-8")).get("segments", [])
            for want in ("break", "solo"):
                brk = next((int(s["start"] * fps) for s in segs if s["label"] == want and s["start"] * fps > self.go), None)
                if brk is not None:
                    break
        a, b = self.go + int(2 * fps), max(self.go + int(3 * fps), int(0.8 * total) - win)
        avg = np.convolve(e, np.ones(win) / win, mode="same")[a:b] if b > a + 1 else []
        if brk is not None and brk < total:
            self.voice = brk
        elif len(avg):
            self.voice = a + int(np.argmin(avg))
        else:                                                                       # too short: just after the drop
            self.voice = min(total - 1, self.go + int(2 * fps))
        # The big moment: the first drop after the breakdown (the hook returns bigger); else the loudest drop.
        self.finale = next((d for d in song.drops if d >= self.voice + 4 * fps),
                           song.hero if song.hero is not None else int(0.75 * total))
        # Distance: 100 km per region, one step per kick; region 10 reaches 0 on its biggest drop.
        start, stop = 1000 - 100 * (track - 1), 900 - 100 * (track - 1)
        k = song.kicks
        last = self.finale if track == 10 else total
        n = max(1, int(np.searchsorted(k, last, side="right")))
        steps = np.searchsorted(k, np.arange(total), side="right").clip(0, n)
        self.km = (start - (start - stop) * steps / n).round().astype(int)

    def chorus(self, i) -> bool:
        return self.song.energy[min(i, len(self.song.energy) - 1)] > 0.62

    def collected(self, i) -> int:
        """How many voices are in the inventory at frame i (earlier regions + this one after its breakdown)."""
        if self.track >= 10:
            return 9
        return self.track - 1 + (i >= self.voice)

    def drops_after_go(self, i) -> int:
        return sum(1 for d in self.song.drops if self.go <= d <= i)


class Scene:
    """Night sky with twinkling pixel stars; the cover (or its DepthFlow orbit) in its square, drifting slowly;
    8-bit spectrum blocks on its bottom edge; the hero's glow and the burst."""

    def __init__(self, ctx, level: Level, path):
        self.ctx, self.level, self.song = ctx, level, level.song
        L, n = level.song.L, level.track
        self.big = int(L * 1.06)
        cover = Image.open(path).convert("RGB") if path and Path(path).exists() else self._placeholder()
        self.plate = cover.resize((self.big, self.big), Image.LANCZOS)
        self.depth = None
        orbit = Path(path).parent / "artwork" / "depthflow" / f"{n:02d} orbit.mp4" if path else None
        if "depth" in {x.strip() for x in ctx.cfg.fx.split(",")} and orbit and orbit.exists():
            self.depth = VideoFrames(orbit, L, L, ctx.fps, 0)
        rng = np.random.default_rng(11)
        self.stars = np.c_[rng.uniform(0, ctx.W, 160), rng.uniform(0, ctx.H, 160), rng.uniform(0, 6.3, 160)]
        self.hx, self.hy, self.hr = HERO.get(n, HERO_DEFAULT)
        self.burst = rng.uniform(0, 2 * math.pi, 48), rng.uniform(0.5, 1.0, 48)
        self.cracks = [self._crack(rng) for _ in range(6)] if n == 7 else []
        cfg = PARTICLES.get(n)
        self.parts = (cfg, rng.uniform(0, 1, (cfg["n"], 2)), rng.uniform(0, 6.3, cfg["n"]),
                      rng.integers(0, len(cfg["cols"]), cfg["n"])) if cfg else None

    @staticmethod
    def _placeholder():
        """No cover yet: a pixel night gradient, so previews still run."""
        a = np.zeros((64, 64, 3), np.uint8)
        a[..., 2] = np.linspace(80, 20, 64)[:, None]
        a[..., 1] = np.linspace(40, 10, 64)[:, None]
        return Image.fromarray(a)

    def _crack(self, rng):
        x, y, pts = rng.choice([rng.uniform(0.05, 0.3), rng.uniform(0.7, 0.95)]), rng.uniform(0.6, 0.95), []
        for _ in range(7):
            pts.append((x, y))
            x, y = x + math.copysign(rng.uniform(0.0, 0.07), x - 0.5), y + rng.uniform(-0.07, 0.02)   # outward
        return pts

    def square(self, i) -> Image.Image:
        L, t = self.song.L, i / self.ctx.fps
        if self.depth is not None:
            return Image.fromarray(self.depth.frame(i))
        m = (self.big - L) / 2
        ox, oy = int(m + m * 0.7 * math.sin(t * 0.21)), int(m + m * 0.5 * math.sin(t * 0.13 + 1))
        return self.plate.crop((ox, oy, ox + L, oy + L))

    def glow(self, sq: Image.Image, i: int) -> Image.Image:
        """A soft gold glow around the hero: breathes with the energy, kicks only inside the loud parts."""
        lv, L = self.level, sq.width
        e = float(self.song.energy[min(i, len(self.song.energy) - 1)])
        k = float(self.song.kick(i)) if lv.chorus(i) else 0.0
        a = 0.18 + 0.32 * e + 0.2 * k
        if lv.track == 10 and i >= lv.finale:
            a = min(1.0, a + 0.3)
        q = 8                                                                       # blur at 1/8 size, then scale up
        g = Image.new("L", (L // q, L // q))
        cx, cy, r = self.hx * L / q, self.hy * L / q, self.hr * L / q * (1.6 + 0.3 * k)
        ImageDraw.Draw(g).ellipse((cx - r, cy - r, cx + r, cy + r), fill=int(255 * a))
        g = g.filter(ImageFilter.GaussianBlur(float(r) * 0.5)).resize((L, L), Image.BILINEAR)
        light = np.asarray(g, np.float32)[..., None] / 255 * np.array(GOLD, np.float32)
        base = np.asarray(sq).astype(np.float32)
        return Image.fromarray((255 - (255 - base) * (1 - light / 255)).astype(np.uint8))

    def pixel_burst(self, sq: Image.Image, i: int) -> Image.Image:
        """The one big moment: gold pixels fly out of the hero on the biggest drop (3 s)."""
        lv, L, fps = self.level, sq.width, self.ctx.fps
        x = (i - lv.finale) / (3.0 * fps)
        if not 0 <= x < 1:
            return sq
        d, s = ImageDraw.Draw(sq), L / 1080
        ang, spd = self.burst
        for a, v in zip(ang, spd):
            dist = (0.05 + 0.45 * v * (1 - (1 - x) ** 2)) * L
            px, py = self.hx * L + dist * math.cos(a), self.hy * L + dist * math.sin(a) * 0.8
            sz = max(2, int(14 * s * (1 - x)))
            d.rectangle((px - sz, py - sz, px + sz, py + sz), fill=GOLD if v > 0.75 else WHITE)
        return sq

    def particles(self, sq: Image.Image, i: int) -> Image.Image:
        """The region's drifting pixels; brighter with the energy, kept out of the title band at the top."""
        if self.parts is None:
            return sq
        cfg, xy, ph, ci = self.parts
        L, t = sq.width, i / self.ctx.fps
        s = L / 1080
        e = float(self.song.energy[min(i, len(self.song.energy) - 1)])
        d = ImageDraw.Draw(sq)
        vx, vy = cfg["v"]
        wob, z = cfg.get("wob", 0.0), max(1, int(cfg["size"] * s))
        for (x0, y0), p, c in zip(xy, ph, ci):
            x = (x0 + vx * t + wob * math.sin(t * 0.9 + p)) % 1.0
            y = (y0 + vy * t + wob * math.cos(t * 0.7 + p)) % 1.0
            if y < 0.15:                                                            # the cover's title lives there
                continue
            a = 0.45 + 0.55 * e
            if cfg.get("blink"):
                a *= 0.5 + 0.5 * math.sin(t * 2.2 + 3 * p)
            col = tuple(int(v * a) for v in cfg["cols"][c])
            px, py = (x * L // z) * z, (y * L // z) * z                              # snap to the pixel grid
            if "streak" in cfg:
                dx, dy = cfg["streak"]
                d.line((px, py, px + dx * L, py + dy * L), fill=col, width=z)
            else:
                d.rectangle((px, py, px + z - 1, py + z - 1), fill=col)
        return sq

    def shockwave(self, sq: Image.Image, i: int) -> Image.Image:
        """A square pixel ring from the hero on every drop (the big drop has the burst instead), 0.7 s."""
        lv, L, fps = self.level, sq.width, self.ctx.fps
        for dr in self.song.drops:
            x = (i - dr) / (0.7 * fps)
            if dr != lv.finale and 0 <= x < 1:
                ring = sq.copy()
                r = self.hr * L * (0.6 + 3.2 * x)
                cx, cy = self.hx * L, self.hy * L
                ImageDraw.Draw(ring).rectangle((cx - r, cy - r, cx + r, cy + r), outline=GOLD,
                                               width=max(2, int(10 * L / 1080 * (1 - x))))
                return Image.blend(sq, ring, 0.8 * (1 - x))
        return sq

    def mosaic(self, sq: Image.Image, i: int) -> Image.Image:
        """Game-style pixel resolve: big blocks to sharp over the first 1.5 s, back to blocks over the last 1.2 s."""
        fps, total = self.ctx.fps, self.song.total
        a = max(0.0, 1 - i / (1.5 * fps), 1 - (total - 1 - i) / (1.2 * fps))
        block = int(1 + 47 * a * a)
        if block < 2:
            return sq
        L = sq.width
        return sq.resize((max(1, L // block),) * 2, Image.BILINEAR).resize((L, L), Image.NEAREST)

    def ice(self, sq: Image.Image, i: int) -> Image.Image:
        """07: a new crack in the ice on each drop after the first."""
        n = min(len(self.cracks), self.level.drops_after_go(i))
        if n:
            d, L = ImageDraw.Draw(sq), sq.width
            for pts in self.cracks[:n]:
                d.line([(x * L, y * L) for x, y in pts], fill=(220, 245, 255), width=max(1, int(3 * L / 1080)))
        return sq

    def render(self, i: int) -> Image.Image:
        song, lv, ctx = self.song, self.level, self.ctx
        img = Image.new("RGB", (ctx.W, ctx.H), INK)
        d, t, s = ImageDraw.Draw(img), i / ctx.fps, ctx.s
        for x, y, ph in self.stars:                                                  # twinkling square stars
            v = int(60 + 120 * (0.5 + 0.5 * math.sin(t * 1.3 + ph)))
            z = max(1, int(3 * s))
            d.rectangle((x, y, x + z, y + z), fill=(v, v, min(255, v + 40)))
        sq = self.square(i)
        sq = self.glow(sq, i)
        if lv.track == 7:
            sq = self.ice(sq, i)
        sq = self.particles(sq, i)
        sq = self.shockwave(sq, i)
        sq = self.pixel_burst(sq, i)
        sq = self.mosaic(sq, i)
        img.paste(sq, (int(song.ox), int(song.oy)))
        if lv.track == 6:                                                            # 06: lightning on the drops
            for dr in song.drops:
                x = (i - dr) / (0.35 * ctx.fps)
                if 0 <= x < 1:                                                       # on the cover only
                    box = (int(song.ox), int(song.oy), int(song.ox + song.L), int(song.oy + song.L))
                    region = img.crop(box)
                    img.paste(Image.blend(region, Image.new("RGB", region.size, (230, 220, 255)), 0.55 * (1 - x) ** 2), box[:2])
                    break
        return img


def blocks(d, ctx, box, i, n=12, rows=10):
    """Chunky 8-bit spectrum in a box (the right screen; the covers' heroes stand too low for bottom-edge bars):
    n columns of stacked squares, red at the bottom, gold up top, bass in the middle."""
    x0, y0, x1, y1 = box
    spec = ctx.f.spectrum[min(i, len(ctx.f.spectrum) - 1)]
    nb, bw, rh = len(spec), (x1 - x0) / n, (y1 - y0) / rows
    for k in range(n):
        u = abs(2 * (k + 0.5) / n - 1)
        v = float(spec[min(nb - 1, int(u * 0.8 * (nb - 1)))]) ** 1.3
        for r in range(int(1 + (rows - 1) * v)):
            col = tuple(int(c0 + (c1 - c0) * r / (rows - 1)) for c0, c1 in zip(RED, GOLD))
            y = y1 - (r + 1) * rh
            d.rectangle((x0 + k * bw + 0.15 * bw, y + 0.15 * rh, x0 + (k + 1) * bw - 0.15 * bw, y + rh - 0.15 * rh), fill=col)


class Hud:
    """The two game screens beside the square, the level card at the start and the region-clear card."""

    def __init__(self, ctx, level: Level):
        self.ctx, self.level, self.song = ctx, level, level.song

    def screen(self, d, box):
        x0, y0, x1, y1 = box
        m = 0.06 * (x1 - x0)
        s = self.ctx.s
        d.rectangle((x0 + m, y0 + m, x1 - m, y1 - m), fill=NAVY, outline=WHITE, width=max(1, int(4 * s)))
        d.rectangle((x0 + m + 6 * s, y0 + m + 6 * s, x1 - m - 6 * s, y1 - m - 6 * s), outline=TEAL, width=max(1, int(2 * s)))
        return x0 + 2.2 * m, y0 + 2 * m, x1 - 2.2 * m, y1 - 2 * m

    def compass(self, d, cx, cy, r, i):
        lv, t = self.level, i / self.ctx.fps
        e = float(self.song.energy[min(i, len(self.song.energy) - 1)])
        wander = 38 * math.sin(t * 0.7) + 14 * math.sin(t * 1.9 + 1)
        deg = 0.0 if (lv.track == 10 and i >= lv.finale) else wander * (1 - e) ** 1.5
        a = math.radians(deg - 90)
        w = max(1, int(3 * self.ctx.s))
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=WHITE, width=w)
        tip = (cx + r * 0.85 * math.cos(a), cy + r * 0.85 * math.sin(a))
        tail = (cx - r * 0.6 * math.cos(a), cy - r * 0.6 * math.sin(a))
        side = (math.cos(a + math.pi / 2) * r * 0.16, math.sin(a + math.pi / 2) * r * 0.16)
        d.polygon([tip, (cx + side[0], cy + side[1]), (cx - side[0], cy - side[1])], fill=RED)
        d.polygon([tail, (cx + side[0], cy + side[1]), (cx - side[0], cy - side[1])], fill=WHITE)

    def region(self, i) -> tuple[str, str, float | None]:
        """Each region's own readout: label, value, bar fill (or None)."""
        lv, song = self.level, self.song
        k = song.kicks
        since = int(np.searchsorted(k, i, side="right") - np.searchsorted(k, lv.go, side="left")) if i >= lv.go else 0
        to_hero = max(1, int(np.searchsorted(k, lv.finale, side="right") - np.searchsorted(k, lv.go, side="left")))
        e = float(song.energy[min(i, len(song.energy) - 1)])
        n = lv.track
        if n == 2:
            return "WIND", f"{int(12 + 60 * e)} KM/H", e
        if n == 3:
            lit = min(24, round(24 * since / to_hero))
            return "LANTERNS", f"{lit}/24", lit / 24
        if n == 4:
            return "CLOCK", f"{int(i / self.ctx.fps // 60):02d}:{int(i / self.ctx.fps % 60):02d}", (i % self.ctx.fps) / self.ctx.fps
        if n == 5:
            return "STATUS", "SAFE", None
        if n == 6:
            return "STORM", f"{int(100 * e)}%", e
        if n == 7:
            return "ICE", "CRACKING" if lv.drops_after_go(i) else "STABLE", None
        if n == 8:
            hp = max(0.0, 1 - since / to_hero)
            return "FORTRESS", f"{int(100 * hp)}%", hp
        if n == 9:
            p = min(1.0, since / to_hero)
            return "ALTITUDE", f"{int(3200 + 1610 * p)} M", p
        if n == 10:
            return "BANNER", "PLANTED" if i >= lv.finale else "CARRIED", None
        return "BANNER", "RAISED" if i >= lv.go else "READY", None

    def left(self, img, d, i):
        lv, s, song = self.level, self.ctx.s, self.song
        x0, y0, x1, y1 = self.screen(d, song.left)
        w = x1 - x0
        sc = (3 if not song.portrait else 2) * s
        y = y0
        ptext(img, (x0, y), f"LEVEL {lv.track:02d}", GOLD, fit_scale(f"LEVEL {lv.track:02d}", w, sc))
        y += 30 * sc
        for row in self._wrap(TITLES.get(lv.track, ""), w, sc * 0.66):
            ptext(img, (x0, y), row, WHITE, sc * 0.66)
            y += 20 * sc
        y += 14 * sc
        ptext(img, (x0, y), "DISTANCE TO", TEAL, fit_scale("DISTANCE TO", w, sc * 0.5))
        y += 15 * sc
        ptext(img, (x0, y), "TRUE NORTH", TEAL, fit_scale("TRUE NORTH", w, sc * 0.5))
        y += 16 * sc
        km = f"{lv.km[min(i, len(lv.km) - 1)]:4d} KM"
        ptext(img, (x0, y), km, WHITE, fit_scale(km, w, sc))
        y += 34 * sc
        r = min(w * 0.28, (y1 - y) * 0.22)
        if r > 8 * s:
            self.compass(d, x0 + r, y + r, r, i)
            ptext(img, (x0 + r, y - 4 * s), "N", RED, max(1, int(sc * 0.5)), "ma")
            y += 2 * r + 14 * sc
        label, value, bar = self.region(i)
        if y + 40 * sc < y1:
            ptext(img, (x0, y), label, GOLD, fit_scale(label, w, sc * 0.66))
            ptext(img, (x0, y + 20 * sc), value, WHITE, fit_scale(value, w, sc * 0.8))
            if bar is not None:
                by = y + 46 * sc
                d.rectangle((x0, by, x1, by + 8 * sc), outline=WHITE, width=max(1, int(2 * s)))
                d.rectangle((x0 + 3 * s, by + 3 * s, x0 + 3 * s + (w - 6 * s) * max(0.0, min(1.0, bar)), by + 8 * sc - 3 * s), fill=TEAL)

    def icon(self, img, n, x, y, px, lit, glow=False):
        d, x, y = ImageDraw.Draw(img), int(x), int(y)
        ink, acc = (WHITE, GOLD) if lit else (DIM, DIM)
        if glow:
            ink = acc = GOLD
        for r, row in enumerate(ICONS[n]):
            for c, ch in enumerate(row):
                if ch != ".":
                    d.rectangle((x + c * px, y + r * px, x + (c + 1) * px - 1, y + (r + 1) * px - 1), fill=ink if ch == "#" else acc)

    def right(self, img, d, i):
        lv, s, song, fps = self.level, self.ctx.s, self.song, self.ctx.fps
        x0, y0, x1, y1 = self.screen(d, song.right)
        w = x1 - x0
        sc = (3 if not song.portrait else 2) * s
        ptext(img, (x0, y0), "INVENTORY", GOLD, fit_scale("INVENTORY", w, sc * 0.66))
        y = y0 + 26 * sc
        cell = w / 3
        px = max(1, int(cell * 0.7 / 9))
        have = lv.collected(i)
        finale = lv.track == 10 and i >= lv.finale and int((i - lv.finale) / fps * 4) % 2 == 0
        for k in range(1, 10):
            cx, cy = x0 + ((k - 1) % 3) * cell, y + ((k - 1) // 3) * cell
            if cy + cell > y1:
                break
            new = k == lv.track and lv.voice <= i < lv.voice + 4 * fps and int((i - lv.voice) / fps * 4) % 2 == 0
            d.rectangle((cx + 2 * s, cy + 2 * s, cx + cell - 2 * s, cy + cell - 2 * s), outline=GOLD if new else DIM,
                        width=max(1, int(2 * s)))
            self.icon(img, k, cx + (cell - 9 * px) / 2, cy + (cell - 9 * px) / 2, px, k <= have, glow=new or finale)
        y += 3 * cell + 10 * sc
        eq = (x0, y + 64 * sc, x1, y1 - 26 * sc)                                   # under the message slot
        if eq[3] - eq[1] > 20 * s:
            blocks(d, self.ctx, eq, i)
        if lv.track <= 9 and lv.voice <= i < lv.voice + 4 * fps and y + 40 * sc < y1:   # the pick-up message
            a = min(1.0, (i - lv.voice) / (0.3 * fps), (lv.voice + 4 * fps - i) / (0.4 * fps))
            ptext(img, (x0, y), "NEW VOICE", GREEN, fit_scale("NEW VOICE", w, sc * 0.66), alpha=a)
            for row in self._wrap(VOICES[lv.track], w, sc * 0.5):
                y += 18 * sc
                ptext(img, (x0, y), row, WHITE, sc * 0.5, alpha=a)
        elif lv.track == 10 and i >= lv.finale and y + 40 * sc < y1:
            ptext(img, (x0, y), "ALL VOICES", GREEN, fit_scale("ALL VOICES", w, sc * 0.66))
            ptext(img, (x0, y + 18 * sc), "TOGETHER", WHITE, fit_scale("TOGETHER", w, sc * 0.5))
        ptext(img, (x0, y1 - 18 * sc), ARTIST, DIM, fit_scale(ARTIST, w, sc * 0.5))

    def _wrap(self, text, width, scale):
        rows = [""]
        for wd in text.split():
            trial = f"{rows[-1]} {wd}".strip()
            if pixel_mask(trial, 1).width * max(1, round(scale)) <= width or not rows[-1]:
                rows[-1] = trial
            else:
                rows.append(wd)
        return rows

    def card(self, img, i):
        """Level card over the first 3 s, region-clear card over the last 5 s."""
        lv, song, s, fps = self.level, self.song, self.ctx.s, self.ctx.fps
        L, ox, oy = song.L, song.ox, song.oy
        cx = ox + L / 2
        box = (int(ox), int(oy), int(ox + L), int(oy + L))
        if i < 3 * fps:
            a = min(1.0, (3 * fps - i) / (0.8 * fps))
            region = img.crop(box)
            img.paste(Image.blend(region, Image.new("RGB", region.size, INK), 0.4 * a), box[:2])
            dlg = (int(ox + 0.12 * L), int(oy + 0.33 * L), int(ox + 0.88 * L), int(oy + 0.6 * L))   # game dialog box
            reg = img.crop(dlg)
            img.paste(Image.blend(reg, Image.new("RGB", reg.size, NAVY), 0.92 * a), dlg[:2])
            if a > 0.5:
                ImageDraw.Draw(img).rectangle(dlg, outline=WHITE, width=max(1, int(4 * s)))
            ptext(img, (cx, oy + 0.4 * L), f"LEVEL {lv.track:02d}", GOLD, fit_scale(f"LEVEL {lv.track:02d}", 0.8 * L, 6 * s), "mm", alpha=a)
            t = TITLES[lv.track]
            ptext(img, (cx, oy + 0.53 * L), t, WHITE, fit_scale(t, 0.85 * L, 3 * s), "mm", alpha=a)
        elif i >= lv.end:
            a = min(1.0, (i - lv.end) / (0.6 * fps))
            region = img.crop(box)
            img.paste(Image.blend(region, Image.new("RGB", region.size, INK), 0.7 * a), box[:2])
            if lv.track == 10:
                lines = [("TRUE NORTH REACHED", GREEN), ("", WHITE), ("THE BANNER STANDS", GOLD), ("THANKS FOR PLAYING", WHITE)]
            elif lv.track == 5:
                lines = [("GAME SAVED", GREEN), ("", WHITE), ("NEXT  LEVEL 06", GOLD), (TITLES[6], WHITE)]
            else:
                nxt = lv.track + 1
                lines = [("REGION CLEAR", GREEN), ("", WHITE), (f"NEXT  LEVEL {nxt:02d}", GOLD), (TITLES[nxt], WHITE)]
            y = oy + 0.3 * L
            for k, (text, col) in enumerate(lines):
                if text:
                    ptext(img, (cx, y), text, col, fit_scale(text, 0.85 * L, (6 if k == 0 else 3) * s), "mm", alpha=a)
                y += (0.14 if k == 0 else 0.1) * L

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        self.left(img, d, i)
        self.right(img, ImageDraw.Draw(img), i)
        self.card(img, i)
