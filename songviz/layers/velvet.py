"""VELVET GALAXY theme (--theme velvet): Duskglass's two-player space game, every song a level.

The cover is the level, square in the middle (portrait: on top), with two cockpit screens beside it for the
HUD (protocol's Song geometry, so Shorts work too). On covers where the girl stands free she is cut out
(artwork/cutouts/NN hero.png + NN plate.png next to the covers): she floats on her own layer, the scene drifts
and the stars pass behind her. Every level has its own mechanic:

01 boot-up and launch   PRESS START, a 3-2-1 countdown, IGNITION on the first drop, warp
02 split screen         a lobby finds Player Two; the screen splits in the verses and merges on the choruses
03 speedrun timer       a run timer, splits turning green or red, a ghost run that's passed on the last stretch
04 death loop           every drop crashes: glass cracks, black, RESPAWNING 3 2 1, the lives going down and up

System lines come from a cue list next to the audio ("<song> cues.txt", lines "mm:ss.xx TEXT"); without one,
each level's intro lines spread over its intro. All pure functions of the frame index.
"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..palette import rgb
from .background import VideoFrames
from .motion import ease
from .protocol import Song

ALBUM = "VELVET GALAXY"
PINK, CYAN, AMBER, WHITE, VIOLET = (255, 80, 200), (90, 230, 255), (255, 190, 90), (245, 240, 255), (90, 60, 140)
INK = (10, 6, 22)
COVERS = {1: "01 Galaxy Girl.jpg", 2: "02 Player Two Has Joined.jpg", 3: "03 Speedrun to saturn.jpg", 4: "04 RESPAWN.jpg",
          5: "05 Boss Level Black Hole.jpg", 6: "06 SAVE POINT.jpg",
          7: "07 High Score Nebula.jpg", 8: "08 Credits Roll.jpg", 9: "09 Player Zero.jpg",
          10: "10 Glitch in the Matrix.jpg", 11: "11 Ghost in the Save File.jpg",
          12: "12 Destination Unknown.jpg"}
TITLES = {1: "GALAXY GIRL", 2: "PLAYER TWO HAS JOINED", 3: "SPEEDRUN TO SATURN", 4: "RESPAWN", 5: "BOSS LEVEL: BLACK HOLE", 6: "SAVE POINT", 7: "HIGH SCORE NEBULA", 8: "CREDITS ROLL", 9: "PLAYER ZERO", 10: "GLITCH IN THE MATRIX", 11: "GHOST IN THE SAVE FILE", 12: "DESTINATION: UNKNOWN"}
EYE = "Eye detail.jpg"                             # level 5's whisper: into the galaxy in her eye (if the image is there)
HOLE = (0.51, 0.33)
STILLS = {7: [("07 Warp gate lineup.jpg", "RIVALS AT THE WARP GATE", 6.5),          # extra images cut in on a cue
              ("07 Rank one crystal.jpg", "SECRET RANK UNLOCKED: BEYOND HUMAN", 12.0)],
          8: [("08 Exit door.jpg", "WHY'S THE EXIT SIGN LEADING BACK?", 6.0),
              ("08 Who's playing us.jpg", "\"WHO'S PLAYING US?\"", 8.5)],
          9: [("09 This is ours.jpg", "BUT THIS?", 7.0),
              ("09 The others.jpg", "\"YOU HAVEN'T MET THE OTHERS\"", 9.5)],
          10: [("10 First memory.jpg", "THE STARS, THE CONTROLLER", 11.0),
               ("10 Left behind.jpg", "THIRD LIFE-SIGN DETECTED", 8.0, 0.0)],
          11: [("11 Ghost train.jpg", "TWO EMPTY SEATS ON A GHOST TRAIN", 9.0),
               ("BLACK", "THE SCREEN TURNS BLACK", 1.4, 0.0),                     # BLACK: a black screen
               ("11 Hand on the screen.jpg", "THEN SHOWS A FACE", 7.5)],
          12: [("12 Memories orbit.jpg", "MAYBE THERE WAS NO WAY OUT", 19.0),
               ("12 Edge of the map.jpg", "TWO PLAYER NAMES IN AN OPEN SKY", 11.0, 0.08),
               ("Road to the door.jpg", "NAVIGATION OFFLINE", 14.5, 0.1),
               ("Level select.jpg", "NEW GAME AVAILABLE", 9.0, 0.0)]}
# level 9: the voices. Player Zero's lines are shown in red (hers stay green)
RED_LINES = {"\"YOU WEREN'T SUPPOSED TO FIND ME\"", "I MADE YOUR GALAXY", "I CHOSE YOUR STARS", "I GAVE YOU ENEMIES",
             "I BROUGHT YOU TOGETHER", "WAS ANY OF IT REAL?", "\"YOU THINK YOU WON?\"", "\"YOU HAVEN'T MET THE OTHERS\"",
             "\"DON'T TRUST THE OTHER YOU\"", "\"THE VERSION NEXT TO YOU ISN'T MINE\"",
             "\"PLAYER ONE, YOU'RE RUNNING OUT OF TIME\"",   # level 10: the copies
             "\"SHE'S JUST A COPY FROM ANOTHER PATH\"", "\"YOU LEFT ME BEHIND\""}
# level 11: the ghost's voice, pale blue
GHOST_LINES = {"\"DON'T FORGET ME\"", "\"DON'T FORGET, DON'T FORGET\"", "\"WHO I WAS BEFORE THE RESET\"", "\"REMEMBER US\"",
               "\"REMEMBER ME\"", "\"I WAS THERE INSIDE THE DREAM\"", "\"YOU FINALLY REMEMBERED\""}
# level 8's credits roll: (role, name) pairs; after SIMULATION INTEGRITY: COMPROMISED every other name turns red
CREDITS = [("PILOT", "PLAYER ONE"), ("CO-PILOT", "PLAYER TWO"), ("MUSIC", "DUSKGLASS"), ("LEVEL DESIGN", "THE STARS"),
           ("SPECIAL THANKS", "SATURN'S RINGS"), ("FINAL BOSS", "THE BLACK HOLE"), ("FILMED IN", "A CITY WE NEVER SAW"),
           ("LOCATION", "PLANET FORGOTTEN FLAW"), ("GAME DIRECTOR", "???"), ("THANKS FOR", "PLAYING")]
ZERO = {5: "SENDER: PLAYER ZERO", 8: "PLAYER ZERO: ALREADY CONNECTED", 9: "UNKNOWN USER DETECTED"}  # 0P appears
ZERO = {**ZERO, 10: "THIRD LIFE-SIGN DETECTED", 11: "A THIRD SET OF FOOTSTEPS"}
ZERO_END = {9: "ADMINISTRATOR ACCESS REVOKED"}                               # ... and is gone
GHOST = {10: "3P", 11: "3P"}
END = {10: "THIRD LIFE-SIGN DETECTED", 12: "PASSENGER DETECTED"}
WHISPERS = [("\"DESTINATION?\"", (255, 80, 200)), ("\"UNKNOWN\"", (120, 255, 150)), ("\"PASSENGER?\"", (255, 80, 200)),
            ("\"YOU\"", (245, 240, 255))]                          # level 12's last words, on the black screen   # the level-clear card starts here (else 5 s before the end), lighter                                                  # the flickering extra player's tag (else 0P)
RIVALS = ("ZORG", "K-9X", "NOVA-7", "BEEP")                                       # level 7's leaderboard                                # level 5: the black hole on the cover (stars fall into it)
CUT = {1}                                          # covers where she's cut out (she stands free of the scene);
                                                   # 02 sits in the cockpit seat: the cut-out didn't hold up
INTRO = {1: ["SYSTEM ONLINE", "DUSKGLASS SYSTEMS", "THREE TWO ONE"],
         2: ["SYSTEM ONLINE", "PLAYER ONE DETECTED", "SEARCHING FOR PLAYER TWO..."],
         3: ["NAVIGATION LOCKED", "SATURN IN SIGHT", "SPEED LIMIT..."],
         4: ["WARNING", "HULL INTEGRITY 0%", "OXYGEN 3 SECONDS"],
         5: ["WARNING", "FINAL BOSS DETECTED", "YOU'RE NOT SUPPOSED TO BE HERE"],
         6: ["ENGINES OFF", "STARS ON", "STILL HERE"],
         7: ["LEADERBOARD CONNECTED", "RIVALS DETECTED", "LET 'EM WATCH"],
         8: ["CONGRATULATIONS, PLAYERS", "CAMPAIGN COMPLETE", "WOULD YOU LIKE TO EXIT?"],
         9: ["UNKNOWN USER DETECTED", "PLAYER ID: ZERO", "ADMINISTRATOR"],
         10: ["REALITY SYNCHRONIZATION: FAILED", "TIMELINE INTEGRITY: 12%", "MULTIPLE INSTANCES DETECTED"],
         11: ["OLD DATA RECOVERED", "LAST PLAYED: UNKNOWN", "MEMORY STATUS: INCOMPLETE"],
         12: ["NAVIGATION DATABASE CLEARED", "KNOWN DESTINATIONS: ZERO", "FLIGHT PATH: UNRESTRICTED"]}
GO = {1: "IGNITION", 2: "PLAYER TWO HAS JOINED", 3: "WHAT SPEED LIMIT?", 4: "RESPAWN", 5: "BLACK HOLE!", 6: "SAVE POINT", 7: "HIGH SCORE!", 8: "ROLL THE CREDITS!", 9: "ZERO! ZERO!", 10: "GLITCH! GLITCH!", 11: "GHOST IN THE SAVE FILE", 12: "DESTINATION UNKNOWN"}
FX = ("depth",)                                     # --fx depth: DepthFlow orbit + porthole spectrum ring
# depth ring (x, y, r) as cover shares: the porthole, her dome, the black hole's shadow
RING = {1: (0.5, 0.5, 0.475), 3: (0.555, 0.405, 0.115), 5: (0.51, 0.33, 0.13), 6: (0.6, 0.42, 0.31),
        7: (0.6, 0.47, 0.21), 8: (0.5, 0.68, 0.22),
        9: (0.5, 0.25, 0.15), 10: (0.49, 0.73, 0.11),
        11: (0.665, 0.37, 0.22), 12: (0.5, 0.18, 0.12)}  # 6: the couple; 7: her canopy; 8: her and her reflection;
                                                         # 9: Player Zero himself; 10: their held hands;
                                                         # 11: the TV screen with all three of them; 12: Player Three
SPLITS = ["LAUNCH", "MOON 3", "ASTEROIDS", "WARP GATE", "SATURN RINGS", "FINISH"]

OCR = ["C:/Windows/Fonts/OCRAEXT.TTF", "/Library/Fonts/OCR A Std Regular.ttf"]
_font = None
_masks: dict = {}


def pixel_mask(text: str, scale: int) -> Image.Image:
    """8-bit type without a pixel font: OCR-A drawn small, scaled up with hard edges (cached)."""
    global _font
    key = (text, scale)
    if key not in _masks:
        if _font is None:
            path = next((p for p in OCR if os.path.exists(p)), None)
            _font = ImageFont.truetype(path, 22) if path else ImageFont.load_default()
        w = int(ImageDraw.Draw(Image.new("L", (1, 1))).textlength(text, font=_font)) + 4
        m = Image.new("L", (max(1, w), 28))
        ImageDraw.Draw(m).text((2, 2), text, font=_font, fill=255)
        _masks[key] = m.resize((m.width * scale, 28 * scale), Image.NEAREST)
    return _masks[key]


def ptext(img, xy, text, col, scale, anchor="la", alpha=1.0):
    scale = max(1, int(round(scale)))
    m = pixel_mask(text, scale)
    x, y = xy
    if anchor[0] == "r":
        x -= m.width
    elif anchor[0] == "m":
        x -= m.width / 2
    if anchor[1] == "m":
        y -= m.height / 2
    if alpha < 1:
        m = m.point(lambda v: int(v * alpha))
    img.paste(Image.new("RGB", m.size, col), (int(x), int(y)), m)


def fit_scale(text: str, width: float, scale: float) -> float:
    """The largest pixel scale <= scale at which text fits the width. The width limit is floored: ptext rounds
    the scale, and rounding a fitted 2.6 up to 3 would run the text past the panel edge."""
    w = pixel_mask(text, 1).width
    return max(1, min(scale, math.floor(width / max(1, w))))


def read_cues(audio) -> list[tuple[float, str]]:
    path = Path(audio).with_name(f"{Path(audio).stem} cues.txt")
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*(\d+):(\d+(?:\.\d+)?)\s+(.+)", line)
        if m:
            out.append((int(m[1]) * 60 + float(m[2]), m[3].strip().upper()))
    return out


class Level:
    """What every layer shares: the song, the moment the game starts (the first drop), choruses, crashes."""

    def __init__(self, ctx, song: Song, track: int):
        self.ctx, self.song, self.track = ctx, song, track
        fps = ctx.fps
        self.go = next((d for d in song.drops if d >= 4 * fps), song.drops[0] if song.drops else int(8 * fps))
        self.chorus = song.energy > 0.62                                            # loud = merged / speed lines
        self.crashes = [d for d in song.drops if d >= self.go] if track == 4 else []
        self.end = song.total - int(5 * fps)                                        # the level-clear card
        self.cues = [(int(t * fps), s) for t, s in read_cues(ctx.cfg.audio)]
        self.end = self.cue(END.get(track, ""), self.end)
        # The big start word flashes when it's sung, if the cue list has it; the game itself starts on the drop.
        self.flash = next((f for f, s in self.cues if s == GO.get(track)), self.go)
        self.hp = self._boss_hp() if track == 5 else None
        self.control = self._control() if track == 9 else None
        self.timeline = self._timeline() if track == 10 else None
        self.memory = self._memory() if track == 11 else None

    def cue(self, text, default=None):
        return next((f for f, s in self.cues if s == text), default)

    def _boss_hp(self) -> np.ndarray:
        """Level 5's boss health per frame (0..1, -1 = not shown yet): it fills on BOSS HEALTH RISING, the kicks
        chip it down to the LAST RED PIXEL, it refills for phase 2 on UNKNOWN LIFE-FORM, and the kicks from ONE LAST
        LIFE take it to zero on FINAL BOSS DEFEATED. Without cues the song's proportions stand in."""
        n, fps, T = self.song.total + 1, self.ctx.fps, self.song.total
        rise = self.cue("BOSS HEALTH RISING", int(0.29 * T))
        first = self.cue("BLACK HOLE!", self.go)
        last = self.cue("LAST RED PIXEL", int(0.53 * T))
        phase2 = self.cue("UNKNOWN LIFE-FORM DETECTED", int(0.65 * T))
        final = self.cue("ONE LAST LIFE!", int(0.76 * T))
        dead = self.cue("FINAL BOSS DEFEATED", int(0.86 * T))
        hp = np.full(n, -1.0)
        idx = np.arange(n)

        def chip(a, b, top, bottom):                           # one step down per kick between a and b
            k = self.song.kicks[(self.song.kicks >= a) & (self.song.kicks < b)]
            steps = np.searchsorted(k, idx[a:b], side="right")
            hp[a:b] = top - (top - bottom) * steps / max(1, len(k))

        hp[rise:first] = np.clip((idx[rise:first] - rise) / (2.8 * fps), 0, 1)
        chip(first, last, 1.0, 0.01)
        hp[last:phase2] = 0.01
        hp[phase2:final] = 0.01 + 0.99 * np.clip((idx[phase2:final] - phase2) / (4.0 * fps), 0, 1)
        chip(final, dead, 1.0, 0.0)
        hp[dead:] = 0.0
        return hp

    def _control(self) -> np.ndarray:
        """Level 9: Player Zero's control of the system, 1 -> 0, one step per kick from the first drop to
        ADMINISTRATOR ACCESS REVOKED."""
        n = self.song.total + 1
        a, b = self.go, self.cue("ADMINISTRATOR ACCESS REVOKED", int(0.86 * self.song.total))
        k = self.song.kicks[(self.song.kicks >= a) & (self.song.kicks < b)]
        idx = np.arange(n)
        c = np.ones(n)
        c[a:b] = 1 - np.searchsorted(k, idx[a:b], side="right") / max(1, len(k))
        c[b:] = 0.0
        return c

    def _timeline(self) -> np.ndarray:
        """Level 10: timeline integrity, 12 % chipped to 0 by the kicks from the first drop to SIMULATION COLLAPSE
        IMMINENT, rebuilt to 100 % from there to TIMELINE RECONSTRUCTION COMPLETE."""
        n, T = self.song.total + 1, self.song.total
        a = self.go
        b = self.cue("SIMULATION COLLAPSE IMMINENT", int(0.6 * T))
        c = self.cue("TIMELINE RECONSTRUCTION COMPLETE", int(0.93 * T))
        k = self.song.kicks[(self.song.kicks >= a) & (self.song.kicks < b)]
        idx = np.arange(n)
        v = np.full(n, 0.12)
        v[a:b] = 0.12 * (1 - np.searchsorted(k, idx[a:b], side="right") / max(1, len(k)))
        v[b:c] = np.clip((idx[b:c] - b) / max(1, c - b), 0, 1)
        v[c:] = 1.0
        return v

    def _memory(self) -> np.ndarray:
        """Level 11: the save file's memory, 0 -> 1, one step per kick from the first drop to MEMORY RESTORED."""
        n = self.song.total + 1
        a, b = self.go, self.cue("MEMORY RESTORED", int(0.8 * self.song.total))
        k = self.song.kicks[(self.song.kicks >= a) & (self.song.kicks < b)]
        idx = np.arange(n)
        m = np.zeros(n)
        m[a:b] = np.searchsorted(k, idx[a:b], side="right") / max(1, len(k))
        m[b:] = 1.0
        return m

    def rewind(self, i):
        """Level 11: 'bring the lost years running back' - the tape rewinds through the covers, 10 back to 1.
        (index into those covers, 0..1 through the rewind) or None."""
        c = self.cue("BRING THE LOST YEARS RUNNING BACK")
        if c is None:
            return None
        a, b = c - int(2.4 * self.ctx.fps), c + int(2.8 * self.ctx.fps)
        return (i - a) / (b - a) if a <= i < b else None

    def off(self, i, cue) -> float:
        """Level 12: how far a part of the game has switched off (0 on .. 1 gone), over 1.5 s from its cue."""
        c = self.cue(cue)
        return 0.0 if c is None else min(1.0, max(0.0, (i - c) / (1.5 * self.ctx.fps)))

    def instances(self, i) -> int:
        """Level 10: how many of them there are: two, more every kick, a thousand in verse 2, two again when
        the image breaks, then the third life-sign."""
        if i >= self.cue("THIRD LIFE-SIGN DETECTED", 10 ** 9):
            return 3
        if i >= self.cue("YOU PULL THE TRIGGER, THE IMAGE BREAKS", 10 ** 9):
            return 2
        if i >= self.cue("A THOUSAND SHIPS IN A THOUSAND SKIES", 10 ** 9):
            return 1000
        if not self.started(i):
            return 2
        return 2 + int(np.searchsorted(self.song.kicks, i, side="right") - np.searchsorted(self.song.kicks, self.go)) // 4

    def universe(self, i) -> tuple[str, tuple]:
        """Level 10: which universe this is."""
        if i >= self.cue("ALTERNATIVE UNIVERSE: ACCEPTED", 10 ** 9):
            return "ALTERNATIVE", (120, 255, 150)
        if i >= self.cue("SIMULATION COLLAPSE IMMINENT", 10 ** 9):
            return "COLLAPSING", (255, 80, 80)
        return "UNSTABLE", WHITE

    def phase(self, i) -> int:
        return 2 if i >= self.cue("UNKNOWN LIFE-FORM DETECTED", int(0.65 * self.song.total)) else 1

    def started(self, i) -> bool:
        return i >= self.go

    def lives(self, i) -> int:
        """Level 4: one life lost per crash, an extra life eight bars later (never above five)."""
        n, bar = 5, self.song.clock.frames_per_beat * 4
        for c in self.crashes:
            if i >= c:
                n -= 1
            if i >= c + 8 * bar:
                n = min(5, n + 1)
        return max(0, n)

    def crash(self, i):
        """(index of the last crash, frames since it) or None."""
        k = int(np.searchsorted(self.crashes, i, side="right")) - 1
        return (k, i - self.crashes[k]) if k >= 0 else None


# ---- the scene (background) ---------------------------------------------------------------------------------


class Scene:
    """Dark cockpit, a star field flying at the camera, and the cover in its square: cut out (the plate drifts,
    she floats) or whole (the picture drifts). Level 2 splits it into two players' views."""

    def __init__(self, ctx, level: Level, path):
        self.ctx, self.level, self.song = ctx, level, level.song
        song, L = level.song, level.song.L
        self.big = int(L * 1.08)
        cover = Image.open(path).convert("RGB") if path and Path(path).exists() else Image.new("RGB", (64, 64), (40, 20, 60))
        cut = Path(path).parent / "artwork" / "cutouts" if path else None
        n = level.track
        hero, plate = (cut / f"{n:02d} hero.png", cut / f"{n:02d} plate.png") if cut else (None, None)
        self.hero = self.depth = None
        # --fx depth: the square is a looping DepthFlow orbit (artwork/depthflow/NN orbit.mp4, whole cover in 3D)
        # with a spectrum ring of light on the porthole rim, instead of the cut-out / drifting cover.
        orbit = Path(path).parent / "artwork" / "depthflow" / f"{n:02d} orbit.mp4" if path else None
        if "depth" in {x.strip() for x in ctx.cfg.fx.split(",")} and orbit and orbit.exists():
            self.depth = VideoFrames(orbit, L, L, ctx.fps, 0)
            self.plate = cover.resize((self.big, self.big), Image.LANCZOS)
        elif n in CUT and hero and hero.exists() and plate.exists():
            self.plate = Image.open(plate).convert("RGB").resize((self.big, self.big), Image.LANCZOS)
            self.hero = Image.open(hero).convert("RGBA").resize((int(L * 1.04),) * 2, Image.LANCZOS)
            a = self.hero.split()[3].filter(ImageFilter.GaussianBlur(18 * ctx.s)).point(lambda v: v // 3)
            self.glow = a
        else:
            self.plate = cover.resize((self.big, self.big), Image.LANCZOS)
        rng = np.random.default_rng(7)
        self.sxy, self.sz = rng.uniform(-1, 1, (300, 2)), rng.uniform(0.0, 1.0, 300)
        self.base = Image.new("RGB", (ctx.W, ctx.H), (6, 4, 14))
        eye = Path(path).parent / EYE if path else None
        self.eye = None
        if n == 5 and eye and eye.exists():                                          # the whisper's insert
            self.eye = Image.open(eye).convert("RGB").resize((L, L), Image.LANCZOS)
            self.eye_in = level.cue("IT KNOWS OUR NAMES", int(0.71 * song.total))
            self.eye_out = level.cue("ONE LAST LIFE!", int(0.76 * song.total))
        self.stills = []                                                  # (image, first, last): level 7's inserts
        for name, cue, secs, *push in (STILLS.get(n, []) if path else []):           # optional 4th: push-in amount
            f, a = Path(path).parent / name, level.cue(cue)
            if (f.exists() or name == "BLACK") and a is not None:
                im = Image.new("RGB", (L, L)) if name == "BLACK" else Image.open(f).convert("RGB").resize((L, L), Image.LANCZOS)
                self.stills.append((im, a, a + int(secs * ctx.fps), push[0] if push else 0.12))
        self.tapes = []                                                   # level 11's rewind: covers 10 .. 1
        if n == 11 and path:
            for k in range(10, 0, -1):
                f = Path(path).parent / COVERS[k]
                if f.exists():
                    self.tapes.append(Image.open(f).convert("RGB").resize((L, L), Image.LANCZOS))
        self.scan = None
        if n == 11:                                                       # CRT: every third row a little darker
            rows = np.ones((L, 1, 1), np.float32)
            rows[::3] = 0.82
            self.scan = rows

    def warp(self, i) -> float:
        lv = self.level
        if not lv.started(i):
            return 0.0
        w = min(1.0, (i - lv.go) / (0.6 * self.ctx.fps)) * (0.35 + 0.65 * float(self.song.energy[min(i, len(self.song.energy) - 1)]))
        return w * (1.5 if lv.track == 3 else 1.3 if lv.track == 7 else 0.3 if lv.track == 6 else 0.5 if lv.track == 11 else 1.0)   # 6: the stars turn slow

    def stars(self, d, i, w, h, ox=0.0, oy=0.0, seed=0.0):
        t = i / self.ctx.fps + seed
        warp = self.warp(i)
        s = self.ctx.s
        inward = self.level.track == 5                                              # falling into the black hole
        for (x, y), z in zip(self.sxy, self.sz):
            k = (z + (-1 if inward else 1) * t * 0.04 * (1 + 7 * warp)) % 1.0
            f = 0.1 + k * k * 1.7
            px, py = ox + w / 2 + x * w * f, oy + h / 2 + y * h * f
            n = abs(x) + abs(y) + 1e-6
            ln = (2 + warp * 70 * k * k) * s
            v = int(255 * min(1.0, k * 1.6))
            d.line([(px, py), (px + x / n * ln, py + y / n * ln)], fill=(v, v, min(255, v + 40)), width=max(1, int((1 + 2.5 * k) * s)))

    def square(self, i) -> Image.Image:
        L, t, lv = self.song.L, i / self.ctx.fps, self.level
        m = (self.big - L) / 2
        if self.depth is not None:
            sq = Image.fromarray(self.depth.frame(i))
        else:
            ox, oy = int(m + m * 0.7 * math.sin(t * 0.37)), int(m + m * 0.5 * math.sin(t * 0.23 + 1))
            sq = self.plate.crop((ox, oy, ox + L, oy + L))
        over = Image.new("RGB", sq.size)
        hx, hy = ((HOLE[0] - 0.5) * L, (HOLE[1] - 0.5) * L) if lv.track == 5 else (0.0, 0.0)
        self.stars(ImageDraw.Draw(over), i, L, L, hx, hy, seed=3.0)
        sq = Image.fromarray(np.maximum(np.asarray(sq), np.asarray(over)))
        if self.eye is not None and self.eye_in - 0.5 * self.ctx.fps <= i < self.eye_out:
            sq = self.eye_zoom(sq, i)
        many = lv.cue("A THOUSAND VERSIONS OF US") if lv.track == 9 else None
        if many is not None and many <= i < many + 3.5 * self.ctx.fps:
            small = sq.resize((L // 4, L // 4), Image.BILINEAR)
            grid = Image.new("RGB", sq.size)
            for gx in range(4):
                for gy in range(4):
                    grid.paste(small, (gx * (L // 4), gy * (L // 4)))
            a = min(1.0, (i - many) / (0.3 * self.ctx.fps), (many + 3.5 * self.ctx.fps - i) / (0.3 * self.ctx.fps))
            sq = Image.blend(sq, grid, a)
        if lv.track == 10:
            sq = self.glitch(sq, i)
        still_on = False
        rw = lv.rewind(i) if lv.track == 11 and self.tapes else None
        if rw is not None:
            sq, still_on = self.rewind(sq, i, rw), True
        for img, a, b, push in self.stills:
            if a <= i < b:
                sq, still_on = self.still(sq, i, img, a, b, push), True
        if not lv.started(i):
            sq = Image.blend(sq, Image.new("RGB", sq.size), 0.45)                     # the title screen
        if lv.track == 6:
            sq = self.mood(sq, i)
        eye_on = self.eye is not None and self.eye_in - 0.5 * self.ctx.fps <= i < self.eye_out
        if self.depth is not None and not eye_on and not still_on:                                  # the ring belongs to the cover
            sq = self.ring(sq, i)
        if self.scan is not None:
            sq = Image.fromarray((np.asarray(sq) * self.scan).astype(np.uint8))
        if self.hero is not None:
            k = self.song.kick(i) if lv.started(i) else 0.0
            z = 1.0 + 0.03 * k
            hr = self.hero if z == 1.0 else self.hero.resize((int(self.hero.width * z),) * 2, Image.BILINEAR)
            gl = self.glow if z == 1.0 else self.glow.resize(hr.size, Image.BILINEAR)
            hx = (L - hr.width) / 2 + 10 * self.ctx.s * math.sin(t * 1.1)
            hy = (L - hr.height) / 2 + 8 * self.ctx.s * math.sin(t * 1.7 + 1)
            sq.paste(Image.new("RGB", hr.size, PINK), (int(hx), int(hy)), gl)
            sq.paste(hr, (int(hx), int(hy)), hr)
        return sq

    def rewind(self, sq: Image.Image, i: int, p: float) -> Image.Image:
        """Level 11's VHS rewind: each earlier level's cover for a moment, a tracking band rolling down."""
        L = sq.width
        k = min(len(self.tapes) - 1, int(p * len(self.tapes)))
        a = np.asarray(self.tapes[k]).astype(np.float32)
        y0 = int((p * 7 % 1) * L)                                                 # the tracking band
        h = int(0.06 * L)
        band = a[y0:y0 + h]
        a[y0:y0 + h] = np.roll(band, int(0.04 * L), axis=1) * 0.6 + 60
        fade = min(1.0, p / 0.06, (1 - p) / 0.06)
        out = np.asarray(sq).astype(np.float32) * (1 - fade) + a * fade
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

    def glitch(self, sq: Image.Image, i: int) -> Image.Image:
        """Level 10's other versions: on the chorus kicks, a cyan and a pink copy of the picture slip out to the
        sides and a few bands tear sideways; 3 s of it on A THOUSAND SHIPS. Calm in between."""
        lv, fps, L = self.level, self.ctx.fps, sq.width
        many = lv.cue("A THOUSAND SHIPS IN A THOUSAND SKIES", -10 ** 9)
        k = 0.0
        if lv.started(i) and lv.chorus[min(i, len(lv.chorus) - 1)]:
            k = self.song.kick(i)
        if 0 <= i - many < 3 * fps:
            k = max(k, 0.8 * (1 - (i - many) / (3 * fps)) + 0.2)
        if k < 0.08:
            return sq
        a = np.asarray(sq).astype(np.float32)
        sh = max(1, int(0.045 * L * k))
        cy, pk = np.roll(a, -sh, axis=1) * (0.35, 0.9, 1.0), np.roll(a, sh, axis=1) * (1.0, 0.35, 0.8)
        out = a * (1 - 0.4 * k) + 0.4 * k * np.maximum(cy, pk)
        rng = np.random.default_rng(i // 3)                                       # the tears hold for 3 frames
        for _ in range(int(1 + 4 * k)):
            y0 = int(rng.uniform(0, L - 8))
            h = int(rng.uniform(0.01, 0.05) * L)
            out[y0:y0 + h] = np.roll(out[y0:y0 + h], int(rng.uniform(-0.06, 0.06) * L * k), axis=1)
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

    def mood(self, sq: Image.Image, i: int) -> Image.Image:
        """Level 6's light: the red warning lights fade to blue on WARNING LIGHTS: OFF, and the stars turn gold
        in the final chorus (18 s after NO MORE RUNNING)."""
        lv, fps = self.level, self.ctx.fps
        off = lv.cue("WARNING LIGHTS: OFF", int(0.17 * self.song.total))
        gold = lv.cue("NO MORE RUNNING", int(0.55 * self.song.total)) + int(18 * fps)
        red, blue, warm = np.array((255, 40, 60)), np.array((60, 110, 255)), np.array((255, 190, 90))
        a = min(1.0, max(0.0, (i - off) / (4 * fps)))
        col, k = red * (1 - a) + blue * a, 0.14 - 0.04 * a
        g = min(1.0, max(0.0, (i - gold) / (6 * fps)))
        col, k = col * (1 - g) + warm * g, k + 0.04 * g
        return Image.blend(sq, Image.new("RGB", sq.size, tuple(int(c) for c in col)), k)

    def still(self, sq, i, img, a, b, push=0.12) -> Image.Image:
        """An extra image over the square: fades in, a slow push in, fades out."""
        fps, L = self.ctx.fps, sq.width
        p = (i - a) / max(1, b - a)
        z = 1.0 + push * ease("in_out_cubic", p)
        w = L / z
        x0 = y0 = (L - w) / 2
        frame = img.resize((L, L), Image.BICUBIC, box=(x0, y0, x0 + w, y0 + w))
        return Image.blend(sq, frame, max(0.0, min(1.0, (i - a) / (0.5 * fps), (b - i) / (0.5 * fps))))

    def eye_zoom(self, sq: Image.Image, i: int) -> Image.Image:
        """Her eye fades in and the camera sinks slowly into the galaxy in the iris; out on ONE LAST LIFE."""
        fps, L = self.ctx.fps, sq.width
        a, b = self.eye_in - 0.5 * fps, self.eye_out
        p = (i - a) / max(1, b - a)
        z = 1.0 + 1.6 * ease("in_out_cubic", p)
        cx, cy = 0.43 * L, 0.53 * L                                                # the iris centre
        w = L / z
        x0, y0 = min(max(cx - w / 2, 0), L - w), min(max(cy - w / 2, 0), L - w)
        eye = self.eye.resize((L, L), Image.BICUBIC, box=(x0, y0, x0 + w, y0 + w))
        fade = min(1.0, (i - a) / fps, (b - i) / (0.25 * fps))
        return Image.blend(sq, eye, max(0.0, fade))

    def ring(self, sq: Image.Image, i: int) -> Image.Image:
        """Ticks of light radiating from the porthole rim: the spectrum, mirrored left/right, bass at the sides;
        the rim itself glows on the kick. Screened in with a soft glow."""
        L, f = sq.width, self.ctx.f
        spec = f.spectrum[min(i, len(f.spectrum) - 1)]
        nb = len(spec)
        ov = Image.new("RGB", sq.size)
        d = ImageDraw.Draw(ov)
        s = L / 1080
        dusk = [(120, 70, 255), (200, 70, 230), (255, 80, 170), (255, 140, 90), (255, 200, 110)]

        def tone(u, v):                                                            # u 0 bass .. 1 treble
            q = u * (len(dusk) - 1)
            j = min(int(q), len(dusk) - 2)
            return tuple(int((p0 + (p1 - p0) * (q - j)) * (0.3 + 0.7 * v)) for p0, p1 in zip(dusk[j], dusk[j + 1]))

        e = int(30 + 150 * self.song.kick(i))
        if self.level.track in RING:
            fx, fy, fr = RING[self.level.track]
            cx, cy, r0 = fx * L, fy * L, fr * L
            big = fr > 0.3
            n, reach, gam = (96, 1.0, 1.3) if big else (60, 0.75, 0.8)            # small rings: bolder, to read
            for k in range(n):                                                     # over a busy picture
                a = 2 * math.pi * k / n - math.pi / 2
                u = 1 - abs((2 * k / n) % 2 - 1)                                   # bass at the sides
                v = float(spec[min(nb - 1, int(u * 0.8 * (nb - 1)))]) ** gam
                ln = (6 + 120 * v) * s * reach
                ca, sa = math.cos(a), math.sin(a)
                d.line((cx + r0 * ca, cy + r0 * sa, cx + (r0 + ln) * ca, cy + (r0 + ln) * sa),
                       fill=tone(u, v if big else 0.4 + 0.6 * v), width=max(1, int((7 if big else 8) * s)))
            if not big:
                e = int(110 + 145 * self.song.kick(i))
            d.ellipse((cx - r0, cy - r0, cx + r0, cy + r0), outline=(e, int(e * 0.45), e),
                      width=max(1, int((3 if big else 4) * s)))
        else:                                                   # no porthole: bars rise from the bottom edge
            n = 64
            bw = L / n
            for k in range(n):
                u = abs(2 * (k + 0.5) / n - 1)                                     # bass in the middle
                v = float(spec[min(nb - 1, int(u * 0.8 * (nb - 1)))]) ** 1.3
                h = (4 + 0.13 * L * v)
                x = k * bw
                d.rounded_rectangle((x + bw * 0.22, L - h, x + bw * 0.78, L + 4), radius=bw * 0.28, fill=tone(u, v))
            d.line((0, L - 2 * s, L, L - 2 * s), fill=(e, int(e * 0.45), e), width=max(1, int(3 * s)))
        glow = ov.filter(ImageFilter.GaussianBlur(14 * s))
        light = np.maximum(np.asarray(ov), np.asarray(glow)).astype(np.float32)
        a = np.asarray(sq).astype(np.float32)
        return Image.fromarray((255 - (255 - a) * (1 - light / 255)).astype(np.uint8))

    def split(self, sq: Image.Image) -> Image.Image:
        """Two players' views of the same scene: 1P blue on the left, 2P pink on the right."""
        L = sq.width
        out = Image.new("RGB", sq.size)
        for k, (shift, col) in enumerate(((-0.14, (60, 120, 255)), (0.14, (255, 70, 190)))):
            x0 = int(L / 4 + shift * L)
            half = sq.crop((x0, 0, x0 + L // 2, L))
            out.paste(Image.blend(half, Image.new("RGB", half.size, col), 0.18), (k * L // 2, 0))
        d = ImageDraw.Draw(out)
        d.rectangle((L // 2 - 3, 0, L // 2 + 3, L), fill=INK)
        return out

    def render(self, i: int) -> Image.Image:
        song, lv, ctx = self.song, self.level, self.ctx
        img = self.base.copy()
        over = Image.new("RGB", img.size)
        self.stars(ImageDraw.Draw(over), i, ctx.W, ctx.H)                           # space beyond the cockpit
        img = Image.fromarray(np.maximum(np.asarray(img), np.asarray(over)))
        sq = self.square(i)
        if lv.track == 2 and lv.started(i) and not lv.chorus[min(i, len(lv.chorus) - 1)]:
            sq = self.split(sq)
        img.paste(sq, (int(song.ox), int(song.oy)))
        for dr in (song.drops if lv.track != 6 else []):                           # chromatic split on the drops
            x = (i - dr) / (0.3 * ctx.fps)
            if 0 <= x < 1:
                a = np.asarray(img).copy()
                sh = max(1, int(10 * ctx.s * (1 - x)))
                a[..., 0] = np.roll(a[..., 0], sh, axis=1)
                a[..., 2] = np.roll(a[..., 2], -sh, axis=1)
                img = Image.fromarray(a)
                break
        return img


# ---- the HUD (overlay) --------------------------------------------------------------------------------------


class Hud:
    """The two cockpit screens: LEVEL, title, SCORE, LIVES and the player on the left; the level's own
    readout on the right. Messages, the countdown and the level-clear card go over the square."""

    def __init__(self, ctx, level: Level):
        self.ctx, self.level, self.song = ctx, level, level.song
        rng = np.random.default_rng(4)
        self.cracks = [self._crack(rng) for _ in range(8)]
        lv, fps = level, ctx.fps
        if lv.cues:
            self.msgs = lv.cues
        else:                                                                       # the intro lines, spread out
            lines = INTRO.get(lv.track, [])
            span = max(1, lv.go - int(1.0 * fps))
            self.msgs = [(int(0.4 * fps + k * span / max(1, len(lines))), s) for k, s in enumerate(lines)]
        self.mframes = [m[0] for m in self.msgs]
        if lv.track == 7:
            final = lv.cue("WE OWN THIS MINUTE!", int(0.7 * self.song.total))
            self.rivals = [(nm, self.score(lv.go + (final - lv.go) * k // 4) - 50) for k, nm in zip((4, 3, 2, 1), RIVALS)]
            self.deleted = lv.cue("PREVIOUS CHAMPIONS: DELETED", final + 20 * fps)

    def roll(self, i) -> float:
        """Level 8: how far the credits have rolled (px), from ROLL THE CREDITS on."""
        return max(0, i - self.level.go) * 1.6 * self.ctx.s

    def credit(self, i, k):
        """Level 8: the k-th credit on screen now: (role, name, red). After the system is compromised,
        every other name reads PLAYER ZERO."""
        lv = self.level
        step = 36 * (3 * self.ctx.s if not self.song.portrait else 2 * self.ctx.s)
        n = int(self.roll(i) // step) + k if not self.song.portrait else int((i - lv.go) / (3 * self.ctx.fps)) if lv.started(i) else 0
        role, name = CREDITS[n % len(CREDITS)]
        broken = lv.cue("SIMULATION INTEGRITY: COMPROMISED")
        if broken is not None and i >= broken and n % 2:
            return role, "PLAYER ZERO", True
        return role, name, False

    def three(self, i) -> float:
        """Level 12: Player Three's tag, fading out over 6 s from PLAYER THREE, A FADING LIGHT (0 = gone)."""
        c = self.level.cue("PLAYER THREE, A FADING LIGHT") if self.level.track == 12 else None
        return 0.0 if c is None or i < c else max(0.0, 1 - (i - c) / (6 * self.ctx.fps))

    def loading(self, i):
        """Level 12: the loading bar - it never finishes, and stops on NO MORE LOADING. (fill 0..1, or None = stopped)."""
        lv = self.level
        if i >= lv.cue("NO MORE LOADING", 10 ** 9):
            return None
        return (i / self.ctx.fps / 4.0) % 1.0

    def slot3(self, i):
        """Level 11: the third save slot - corrupted until the record is found, then PLAYER THREE."""
        lv = self.level
        if i >= lv.cue("PLAYER THREE", 10 ** 9):
            return "PLAYER THREE", PINK
        rng = np.random.default_rng(i // 4)
        return "".join(rng.choice(list("?#%&*@?")) for _ in range(6)), (150, 140, 175)

    def board(self, i):
        """Level 7: the leaderboard, best first: [(name, score, is_us)]."""
        rows = [(nm, sc, False) for nm, sc in self.rivals] if i < self.deleted else []
        return sorted(rows + [("1P 2P", self.score(i), True)], key=lambda r: -r[1])

    def _crack(self, rng):
        """One spider crack: lines out from a point, each a few jagged steps (in square fractions)."""
        cx, cy = rng.uniform(0.2, 0.8, 2)
        lines = []
        for a in rng.uniform(0, 2 * math.pi, 9):
            pts, x, y = [(cx, cy)], cx, cy
            for _ in range(int(rng.integers(3, 7))):
                a += rng.uniform(-0.5, 0.5)
                st = rng.uniform(0.03, 0.09)
                x, y = x + st * math.cos(a), y + st * math.sin(a)
                pts.append((x, y))
            lines.append(pts)
        return lines

    def screen(self, d, box):
        x0, y0, x1, y1 = box
        m = 0.06 * (x1 - x0)
        d.rounded_rectangle((x0 + m, y0 + m, x1 - m, y1 - m), radius=int(16 * self.ctx.s), outline=VIOLET,
                            width=max(1, int(3 * self.ctx.s)), fill=INK)
        return x0 + 2.2 * m, y0 + 2 * m, x1 - 2.2 * m, y1 - 2 * m

    def score(self, i, mult=100) -> int:
        lv = self.level
        if not lv.started(i):
            return 0
        k = self.song.kicks
        return mult * int(np.searchsorted(k, i, side="right") - np.searchsorted(k, lv.go, side="left"))

    def readout(self, img, x0, y, w, label, value, lcol, vcol):
        """A compact label + value pair for the vertical screens: 28 px label, value up to 56 px tall."""
        ptext(img, (x0, y), label, lcol, 1)
        ptext(img, (x0, y + 32), value, vcol, max(1, int(fit_scale(value, w, 2))))

    def left_short(self, img, d, i):
        """Vertical (Shorts): LEVEL, title, SCORE, and lives + players along the bottom."""
        lv, song = self.level, self.song
        x0, y0, x1, y1 = self.screen(d, song.left)
        w = x1 - x0
        ptext(img, (x0, y0), f"LEVEL {lv.track:02d}", CYAN, 2)
        title = TITLES.get(lv.track, "")
        ptext(img, (x0, y0 + 62), title, WHITE, 1)
        score = "OFF" if lv.track == 12 and lv.off(i, "NO FINAL SCORE") >= 1 else f"{self.score(i):07d}"
        self.readout(img, x0, y0 + 100, w, *(("STATUS", "SAFE") if lv.track == 6 else ("SCORE", score)),
                     AMBER, (130, 120, 160) if score == "OFF" else WHITE)
        n = lv.lives(i) if lv.track == 4 else 0 if lv.track == 12 and lv.off(i, "NO GAME TO BEAT") >= 1 else 3
        for k in range(n):
            rx, ry = x0 + k * 20, y1 - 20
            d.polygon([(rx, ry + 16), (rx + 7, ry), (rx + 14, ry + 16)], fill=PINK)
        players = "1P 2P" if lv.track in (2, 5, 6, 7, 8, 9, 10, 11, 12) and lv.started(i) else "1P"
        zero = lv.cue(ZERO.get(lv.track, ""))
        if zero is not None and zero <= i < lv.cue(ZERO_END.get(lv.track, ""), 10 ** 9) and int(i / self.ctx.fps * 3) % 3:
            players += " " + GHOST.get(lv.track, "0P")
        ptext(img, (x1, y1 - 28), players, PINK, 1, "ra")
        fade = self.three(i)
        if fade > 0:
            ptext(img, (x1, y1 - 58), "3P", (150, 140, 175), 1, "ra", alpha=fade)

    def right_short(self, img, d, i):
        """Vertical (Shorts): the level's two key readouts."""
        lv, song, fps = self.level, self.song, self.ctx.fps
        x0, y0, x1, y1 = self.screen(d, song.right)
        w = x1 - x0
        if lv.track == 1:
            warp = min(1.0, (song.energy[min(i, len(song.energy) - 1)] + 0.1)) if lv.started(i) else 0.05
            ptext(img, (x0, y0), "WARP", CYAN, 1)
            d.rectangle((x0, y0 + 34, x1, y0 + 52), outline=VIOLET, width=2)
            d.rectangle((x0 + 3, y0 + 37, x0 + 3 + (w - 6) * warp, y0 + 49), fill=PINK)
            self.readout(img, x0, y0 + 80, w, "DESTINATION", "UNKNOWN", AMBER, WHITE)
        elif lv.track == 2:
            merged = lv.started(i) and lv.chorus[min(i, len(lv.chorus) - 1)]
            self.readout(img, x0, y0, w, "2P SCORE", f"{int(self.score(i) * 1.3):07d}", (255, 150, 230), WHITE)
            mode = ("CO-OP" if merged else "SPLIT") if lv.started(i) else "LOBBY"
            self.readout(img, x0, y0 + 110, w, "MODE", mode, AMBER, PINK if merged else WHITE)
        elif lv.track == 3:
            run = max(0.0, (i - lv.go) / fps)
            ptext(img, (x0, y0), f"{int(run // 60)}:{run % 60:05.2f}", (120, 255, 150), max(1, int(fit_scale("0:00.00", w, 2))))
            p = song.progress(i)
            ghost, you = min(1.0, p * 1.06), min(1.0, p * (0.96 + 0.12 * ease("in_out_cubic", (p - 0.72) / 0.15)))
            for k, (name, v, col) in enumerate((("GHOST", ghost, (150, 140, 190)), ("YOU", you, PINK))):
                yy = y0 + 76 + k * 56
                ptext(img, (x0, yy), name, col, 1)
                d.rectangle((x0, yy + 32, x0 + w * v, yy + 40), fill=col)
        elif lv.track == 4:
            c = lv.crash(i)
            hull = 100 if c is None else min(100, int(100 * c[1] / (2 * fps)))
            self.readout(img, x0, y0, w, "HULL", f"{hull}%", CYAN, (255, 90, 90) if hull < 30 else WHITE)
            self.readout(img, x0, y0 + 110, w, "CRASHES", f"{0 if c is None else c[0] + 1}", AMBER, WHITE)
        elif lv.track == 5:
            hp = lv.hp[min(i, len(lv.hp) - 1)]
            self.readout(img, x0, y0, w, "BOSS", "???" if hp < 0 else f"{int(math.ceil(hp * 100))}%", (255, 80, 80),
                         (255, 80, 80) if 0 <= hp < 0.2 else WHITE)
            self.readout(img, x0, y0 + 110, w, "PHASE", str(lv.phase(i)), AMBER, WHITE)
        elif lv.track == 9:
            c = lv.control[min(i, len(lv.control) - 1)]
            self.readout(img, x0, y0, w, "ADMIN", "PLAYER ZERO" if c > 0 else "1P 2P", CYAN, (255, 80, 80) if c > 0 else PINK)
            self.readout(img, x0, y0 + 110, w, "ZERO CONTROL", f"{int(math.ceil(c * 100))}%", AMBER, (255, 80, 80) if c > 0 else WHITE)
        elif lv.track == 12:
            self.readout(img, x0, y0, w, "DESTINATION", "UNKNOWN", CYAN, WHITE)
            ld = self.loading(i)
            self.readout(img, x0, y0 + 110, w, "LOADING", "STOPPED" if ld is None else f"{int(ld * 99)}%", AMBER,
                         (130, 120, 160) if ld is None else WHITE)
        elif lv.track == 11:
            m = lv.memory[min(i, len(lv.memory) - 1)]
            self.readout(img, x0, y0, w, "MEMORY", "RESTORED" if m >= 1 else f"{int(m * 100)}%", CYAN,
                         (120, 255, 150) if m >= 1 else WHITE)
            name, col = self.slot3(i)
            self.readout(img, x0, y0 + 110, w, "SLOT 03", name, AMBER, col)
        elif lv.track == 10:
            v = lv.timeline[min(i, len(lv.timeline) - 1)]
            self.readout(img, x0, y0, w, "TIMELINE", f"{int(round(v * 100))}%", CYAN, (255, 80, 80) if v < 0.05 else WHITE)
            self.readout(img, x0, y0 + 110, w, "INSTANCES", str(lv.instances(i)), AMBER, PINK if lv.instances(i) == 3 else WHITE)
        elif lv.track == 8:
            role, name, red = self.credit(i, 0)
            self.readout(img, x0, y0, w, "CREDITS", role, CYAN, AMBER)
            ptext(img, (x0, y0 + 110), name, (255, 80, 80) if red else WHITE, max(1, int(fit_scale(name, w, 2))))
        elif lv.track == 7:
            rows = self.board(i)
            k = next(n for n, r in enumerate(rows) if r[2])
            self.readout(img, x0, y0, w, "RANK", f"#{k + 1}", AMBER, PINK if k == 0 else WHITE)
            self.readout(img, x0, y0 + 110, w, "TO BEAT", rows[k - 1][0] if k else "NOBODY", CYAN, WHITE)
        elif lv.track == 6:
            self.readout(img, x0, y0, w, "LOCATION", "UNKNOWN", CYAN, WHITE)
            self.readout(img, x0, y0 + 110, w, "MISSION", "SUSPENDED", AMBER, (150, 190, 255))

    def left(self, img, d, i):
        lv, s = self.level, self.ctx.s
        if self.song.portrait:
            return self.left_short(img, d, i)
        x0, y0, x1, y1 = self.screen(d, self.song.left)
        w, sc = x1 - x0, 3 * s if not self.song.portrait else 2 * s
        y = y0
        ptext(img, (x0, y), f"LEVEL {lv.track:02d}", CYAN, sc)
        y += 34 * sc
        for word in self._wrap(TITLES.get(lv.track, ""), w, sc * 0.66):
            ptext(img, (x0, y), word, WHITE, sc * 0.66)
            y += 22 * sc
        y += 18 * sc
        label, value = ("STATUS", "SAFE") if lv.track == 6 else ("SCORE", f"{self.score(i):07d}")
        off = lv.track == 12 and lv.off(i, "NO FINAL SCORE") >= 1
        ptext(img, (x0, y), label, AMBER, sc * 0.66)
        ptext(img, (x0, y + 20 * sc), "OFF" if off else value, (130, 120, 160) if off else WHITE, fit_scale("0000000", w, sc))
        y += 64 * sc
        ptext(img, (x0, y), "LIVES", AMBER, sc * 0.66)
        n = lv.lives(i) if lv.track == 4 else 0 if lv.track == 12 and lv.off(i, "NO GAME TO BEAT") >= 1 else 3
        for k in range(n):
            rx, ry = x0 + k * 16 * sc, y + 22 * sc
            d.polygon([(rx, ry + 12 * sc), (rx + 5 * sc, ry), (rx + 10 * sc, ry + 12 * sc)], fill=PINK)
        ptext(img, (x0, y1 - 26 * sc), "1P", PINK, sc * 1.2)
        if lv.track in (2, 5, 6, 7, 8, 9, 10, 11, 12) and lv.started(i):
            gap = pixel_mask("1P", max(1, int(round(sc * 1.2)))).width + 12 * sc
            ptext(img, (x0 + gap, y1 - 26 * sc), "2P", (255, 150, 230), sc * 1.2)
            zero = lv.cue(ZERO.get(lv.track, ""))                                   # a third player, flickering
            if zero is not None and zero <= i < lv.cue(ZERO_END.get(lv.track, ""), 10 ** 9) and int(i / self.ctx.fps * 3) % 3:
                ptext(img, (x0, y1 - 62 * sc), GHOST.get(lv.track, "0P"), (120, 110, 140), sc * 1.2)
            fade = self.three(i)
            if fade > 0:                                                    # level 12: player three, a fading light
                ptext(img, (x0, y1 - 62 * sc), "3P", (150, 140, 175), sc * 1.2, alpha=fade)

    def _wrap(self, text, width, scale):
        rows = [""]
        for wd in text.split():
            trial = f"{rows[-1]} {wd}".strip()
            if pixel_mask(trial, 1).width * max(1, round(scale)) <= width or not rows[-1]:
                rows[-1] = trial
            else:
                rows.append(wd)
        return rows

    def right(self, img, d, i):
        lv, s, song, fps = self.level, self.ctx.s, self.song, self.ctx.fps
        if song.portrait:
            return self.right_short(img, d, i)
        x0, y0, x1, y1 = self.screen(d, song.right)
        w, sc = x1 - x0, 3 * s if not song.portrait else 2 * s
        t = i / fps
        if lv.track == 1:
            ptext(img, (x0, y0), "WARP", CYAN, sc)
            warp = min(1.0, (song.energy[min(i, len(song.energy) - 1)] + 0.1)) if lv.started(i) else 0.05
            d.rectangle((x0, y0 + 34 * sc, x1, y0 + 44 * sc), outline=VIOLET, width=max(1, int(2 * s)))
            d.rectangle((x0 + sc, y0 + 35 * sc, x0 + sc + (w - 2 * sc) * warp, y0 + 43 * sc), fill=PINK)
            ptext(img, (x0, y0 + 64 * sc), "DESTINATION", AMBER, sc * 0.66)
            ptext(img, (x0, y0 + 84 * sc), "UNKNOWN", WHITE, fit_scale("UNKNOWN", w, sc))
            ptext(img, (x0, y0 + 124 * sc), "PLAYER 2", AMBER, sc * 0.66)
            if song.progress(i) > 0.8 and int(t * 2) % 2 == 0:
                ptext(img, (x0, y0 + 144 * sc), "SEARCHING", WHITE, sc * 0.66)
        elif lv.track == 2:
            merged = lv.started(i) and lv.chorus[min(i, len(lv.chorus) - 1)]
            ptext(img, (x0, y0), "2P", (255, 150, 230), sc)
            ptext(img, (x0, y0 + 34 * sc), "SCORE", AMBER, sc * 0.66)
            ptext(img, (x0, y0 + 54 * sc), f"{int(self.score(i) * 1.3):07d}", WHITE, fit_scale("0000000", w, sc))
            ptext(img, (x0, y0 + 98 * sc), "MODE", AMBER, sc * 0.66)
            ptext(img, (x0, y0 + 118 * sc), ("CO-OP" if merged else "SPLIT") if lv.started(i) else "LOBBY",
                  PINK if merged else WHITE, sc)
            if merged:
                ptext(img, (x0, y0 + 160 * sc), "TEAM", AMBER, sc * 0.66)
                ptext(img, (x0, y0 + 180 * sc), f"{int(self.score(i) * 2.3):07d}", PINK, fit_scale("0000000", w, sc))
        elif lv.track == 3:
            run = max(0.0, (i - lv.go) / fps)
            ptext(img, (x0, y0), f"{int(run // 60)}:{run % 60:05.2f}", (120, 255, 150), fit_scale("0:00.00", w, sc * 1.3))
            fr = [lv.go + f * (song.total - lv.go) for f in (0.0, 0.18, 0.36, 0.55, 0.74, 0.95)]
            deltas = [-0.4, -1.1, 0.8, -0.6, -1.9, -2.7]
            y = y0 + 48 * sc
            rs = fit_scale("SATURN RINGS   -0.0", w, sc * 0.66)                      # names and times both fit
            for k, name in enumerate(SPLITS):
                done = i >= fr[k] + fps
                ptext(img, (x0, y), name, WHITE if done else (130, 120, 160), rs)
                if done:
                    dl = deltas[k]
                    ptext(img, (x1, y), f"{dl:+.1f}", (90, 255, 140) if dl < 0 else (255, 90, 90), rs, "ra")
                y += 34 * rs
            p = song.progress(i)                                                    # you vs the ghost
            ghost, you = min(1.0, p * 1.06), min(1.0, p * (0.96 + 0.12 * ease("in_out_cubic", (p - 0.72) / 0.15)))
            ls = max(1, int(round(sc * 0.5)))                                      # the label's real pixel scale
            th = 28 * ls                                                            # its height
            for k, (name, v, col) in enumerate((("GHOST", ghost, (150, 140, 190)), ("YOU", you, PINK))):
                yy = y + 10 * sc + k * (th + 14 * sc)
                ptext(img, (x0, yy), name, col, ls)
                d.rectangle((x0, yy + th + 2 * sc, x0 + w * v, yy + th + 7 * sc), fill=col)   # bar under the label
        elif lv.track == 4:
            c = lv.crash(i)
            hull = 100 if c is None else min(100, int(100 * c[1] / (2 * fps)))
            ptext(img, (x0, y0), "HULL", CYAN, sc)
            ptext(img, (x0, y0 + 34 * sc), f"{hull}%", (255, 90, 90) if hull < 30 else WHITE, sc * 1.2)
            ptext(img, (x0, y0 + 84 * sc), "CRASHES", AMBER, sc * 0.66)
            ptext(img, (x0, y0 + 104 * sc), f"{0 if c is None else c[0] + 1}", WHITE, sc * 1.2)
            if song.progress(i) > 0.5:
                ptext(img, (x0, y0 + 150 * sc), "CHEAT CODE", AMBER, sc * 0.55)
                ptext(img, (x0, y0 + 168 * sc), "UUDDLRLR", WHITE, sc * 0.55)
                ptext(img, (x0, y0 + 186 * sc), "SPEED X90", PINK, sc * 0.55)
        elif lv.track == 5:
            hp = lv.hp[min(i, len(lv.hp) - 1)]
            ptext(img, (x0, y0), "BOSS", (255, 80, 80), sc)
            ptext(img, (x0, y0 + 34 * sc), "???" if hp < 0 else f"{int(math.ceil(hp * 100))}%",
                  (255, 80, 80) if 0 <= hp < 0.2 else WHITE, sc * 1.2)
            ptext(img, (x0, y0 + 84 * sc), "PHASE", AMBER, sc * 0.66)
            ptext(img, (x0, y0 + 104 * sc), str(lv.phase(i)), WHITE, sc * 1.2)
            g = 1.0 + 8.0 * float(song.energy[min(i, len(song.energy) - 1)])         # the pull, with the music
            ptext(img, (x0, y0 + 150 * sc), "GRAVITY", AMBER, sc * 0.55)
            ptext(img, (x0, y0 + 168 * sc), f"{g:.1f} G", WHITE, sc * 0.55)
            ptext(img, (x0, y0 + 196 * sc), "TARGET", AMBER, sc * 0.55)
            friend = lv.cue("TARGETING SYSTEM: FRIEND")
            ptext(img, (x0, y0 + 214 * sc), "FRIEND?" if friend is not None and i >= friend else "LOCKING", PINK, sc * 0.55)
        elif lv.track == 6:
            self.right6(img, x0, y0, w, sc)
        elif lv.track == 9:
            c = lv.control[min(i, len(lv.control) - 1)]
            ptext(img, (x0, y0), "ACCESS", CYAN, sc)
            ptext(img, (x0, y0 + 40 * sc), "ADMIN", AMBER, sc * 0.66)
            who = "PLAYER ZERO" if c > 0 else "1P 2P"
            ptext(img, (x0, y0 + 62 * sc), who, (255, 80, 80) if c > 0 else PINK, fit_scale(who, w, sc))
            ptext(img, (x0, y0 + 110 * sc), "ZERO CONTROL", AMBER, sc * 0.55)
            d.rectangle((x0, y0 + 132 * sc, x1, y0 + 142 * sc), outline=VIOLET, width=max(1, int(2 * s)))
            if c > 0:
                d.rectangle((x0 + sc, y0 + 133 * sc, x0 + sc + (w - 2 * sc) * c, y0 + 141 * sc), fill=(235, 40, 60))
            ptext(img, (x0, y0 + 152 * sc), f"{int(math.ceil(c * 100))}%", WHITE, sc * 0.66)
        elif lv.track == 12:
            ptext(img, (x0, y0), "NAVIGATION", CYAN, fit_scale("NAVIGATION", w, sc * 0.8))
            ptext(img, (x0, y0 + 40 * sc), "DESTINATION", AMBER, sc * 0.4)
            ptext(img, (x0, y0 + 52 * sc), "UNKNOWN", WHITE, fit_scale("UNKNOWN", w, sc))
            ptext(img, (x0, y0 + 92 * sc), "KNOWN DESTINATIONS", AMBER, sc * 0.4)
            ptext(img, (x0, y0 + 104 * sc), "0", WHITE, sc)
            ptext(img, (x0, y0 + 144 * sc), "LOADING", AMBER, sc * 0.4)
            ld = self.loading(i)
            d.rectangle((x0, y0 + 158 * sc, x1, y0 + 166 * sc), outline=VIOLET, width=max(1, int(2 * s)))
            if ld is None:
                ptext(img, (x0, y0 + 172 * sc), "STOPPED", (130, 120, 160), sc * 0.55)
            else:
                d.rectangle((x0 + sc, y0 + 159 * sc, x0 + sc + (w - 2 * sc) * ld, y0 + 165 * sc), fill=CYAN)
            ptext(img, (x0, y0 + 196 * sc), "SIGNALS", AMBER, sc * 0.4)
            ptext(img, (x0, y0 + 208 * sc), "2", PINK, sc)
        elif lv.track == 11:
            ptext(img, (x0, y0), "SAVE FILES", CYAN, fit_scale("SAVE FILES", w, sc * 0.8))
            name, col = self.slot3(i)
            for k, (slot, who, c) in enumerate((("SLOT 01", "PLAYER ONE", WHITE), ("SLOT 02", "PLAYER TWO", (255, 150, 230)),
                                                ("SLOT 03", name, col))):
                y = y0 + 40 * sc + k * 44 * sc
                ptext(img, (x0, y), slot, AMBER, sc * 0.4)
                ptext(img, (x0, y + 12 * sc), who, c, fit_scale("PLAYER THREE", w, sc))
            m = lv.memory[min(i, len(lv.memory) - 1)]
            y = y0 + 40 * sc + 3 * 44 * sc + 4 * sc
            ptext(img, (x0, y), "MEMORY", AMBER, sc * 0.55)
            d.rectangle((x0, y + 20 * sc, x1, y + 30 * sc), outline=VIOLET, width=max(1, int(2 * s)))
            d.rectangle((x0 + sc, y + 21 * sc, x0 + sc + (w - 2 * sc) * m, y + 29 * sc),
                        fill=(120, 255, 150) if m >= 1 else (170, 220, 255))
            ptext(img, (x0, y + 36 * sc), "RESTORED" if m >= 1 else f"{int(m * 100)}%",
                  (120, 255, 150) if m >= 1 else WHITE, sc * 0.55)
        elif lv.track == 10:
            v = lv.timeline[min(i, len(lv.timeline) - 1)]
            ptext(img, (x0, y0), "TIMELINE", CYAN, fit_scale("TIMELINE", w, sc))
            d.rectangle((x0, y0 + 34 * sc, x1, y0 + 44 * sc), outline=VIOLET, width=max(1, int(2 * s)))
            d.rectangle((x0 + sc, y0 + 35 * sc, x0 + sc + (w - 2 * sc) * v, y0 + 43 * sc),
                        fill=(235, 40, 60) if v < 0.13 else (120, 255, 150))
            ptext(img, (x0, y0 + 52 * sc), f"{int(round(v * 100))}%", WHITE, sc * 0.66)
            ptext(img, (x0, y0 + 90 * sc), "INSTANCES", AMBER, sc * 0.66)
            n = lv.instances(i)
            ptext(img, (x0, y0 + 110 * sc), str(n), PINK if n == 3 else WHITE, fit_scale("1000", w, sc * 1.2))
            uni, col = lv.universe(i)
            ptext(img, (x0, y0 + 160 * sc), "UNIVERSE", AMBER, sc * 0.55)
            ptext(img, (x0, y0 + 180 * sc), uni, col, fit_scale(uni, w, sc * 0.66))
        elif lv.track == 8:
            ptext(img, (x0, y0), "CREDITS", CYAN, sc * 0.8)
            top, bottom, step = y0 + 40 * sc, y1, 36 * sc
            clip = Image.new("RGB", (int(x1 - x0) + 4, int(bottom - top)), INK)          # rolls up, clipped to the screen
            for k in range(-1, int((bottom - top) / step) + 2):
                role, name, red = self.credit(i, k)
                yy = k * step - self.roll(i) % step
                ptext(clip, (0, yy), role, AMBER, 1)
                ptext(clip, (0, yy + 32), name, (255, 80, 80) if red else WHITE, max(1, int(fit_scale(name, x1 - x0, 2))))
            img.paste(clip, (int(x0), int(top)))
        elif lv.track == 7:
            ptext(img, (x0, y0), "LEADERBOARD", CYAN, fit_scale("LEADERBOARD", w, sc * 0.8))
            rs = fit_scale("#5 NOVA-7", w, sc * 0.7)                       # name big, the score small under it
            for k, (nm, val, us) in enumerate(self.board(i)):
                y = y0 + 44 * sc + k * (28 * rs + 40 * s)
                col = PINK if us else (200, 190, 230)
                ptext(img, (x0, y), f"#{k + 1} {nm}", col, rs)
                ptext(img, (x0, y + 28 * rs + 2 * s), f"{max(0, val):07d}", (130, 120, 160) if not us else col, 1)

    def right6(self, img, x0, y0, w, sc):
        """Level 6 (landscape): no mission, nowhere to be."""
        ptext(img, (x0, y0), "LOCATION", CYAN, sc * 0.66)
        ptext(img, (x0, y0 + 22 * sc), "UNKNOWN", WHITE, fit_scale("UNKNOWN", w, sc))
        ptext(img, (x0, y0 + 64 * sc), "MISSION", AMBER, sc * 0.66)
        ptext(img, (x0, y0 + 86 * sc), "SUSPENDED", (150, 190, 255), fit_scale("SUSPENDED", w, sc))
        ptext(img, (x0, y0 + 128 * sc), "GAME STATE", AMBER, sc * 0.55)
        ptext(img, (x0, y0 + 146 * sc), "PRESERVED", (120, 255, 150), sc * 0.55)

    def boss_bar(self, img, i):
        """Level 5: the boss's health bar across the top of the square, as in every boss fight."""
        lv, song, s = self.level, self.song, self.ctx.s
        hp = lv.hp[min(i, len(lv.hp) - 1)]
        if hp < 0:
            return
        L, ox, oy = song.L, song.ox, song.oy
        d = ImageDraw.Draw(img)
        x0, x1 = ox + 0.08 * L, ox + 0.92 * L
        sc = max(1, int(round(fit_scale("BLACK HOLE  PHASE 2", 0.8 * L, 2 * s))))
        name = "BLACK HOLE" if lv.phase(i) == 1 else "BLACK HOLE  PHASE 2"
        ytxt = oy + 0.025 * L
        ptext(img, (x0, ytxt), name, (255, 120, 120), sc)
        y = ytxt + 30 * sc
        h = 14 * s
        d.rectangle((x0, y, x1, y + h), fill=INK, outline=(255, 120, 120), width=max(1, int(2 * s)))
        if hp > 0:
            blink = hp < 0.05 and int(i / self.ctx.fps * 4) % 2
            if not blink:
                d.rectangle((x0 + 2 * s, y + 2 * s, x0 + 2 * s + max(2 * s, (x1 - x0 - 4 * s) * hp), y + h - 2 * s),
                            fill=(235, 40, 60))

    def square_fx(self, img, i):
        """Countdown, GO text and flash, messages, crashes, the level-clear card: over the square."""
        lv, song, ctx = self.level, self.song, self.ctx
        L, ox, oy, s, fps = song.L, song.ox, song.oy, ctx.s, ctx.fps
        cx = ox + L / 2
        if lv.track == 1 and not lv.started(i):                                     # PRESS START, then 3 2 1
            beat = song.clock.frames_per_beat
            n = int(math.ceil((lv.go - i) / beat))
            if 1 <= n <= 3:
                ptext(img, (cx, oy + 0.42 * L), str(n), WHITE, 9 * s, "mm")
            elif int(i / fps * 2) % 2 == 0:
                ptext(img, (cx, oy + 0.78 * L), "PRESS START", AMBER, 4 * s, "mm")
        x = (i - lv.flash) / (1.0 * fps)
        if 0 <= x < 1 and lv.track != 4:                                            # the start word, flashed
            sq = img.crop((int(ox), int(oy), int(ox + L), int(oy + L)))
            img.paste(Image.blend(sq, Image.new("RGB", sq.size, WHITE), (0.3 if lv.track == 6 else 0.7) * (1 - x)), (int(ox), int(oy)))
            word = GO[lv.track]
            ptext(img, (cx, oy + 0.45 * L), word, WHITE, fit_scale(word, 0.9 * L, 7 * s), "mm")
        if i >= lv.end:
            self.clear_card(img, i)
        self.message(img, i)
        if lv.track == 4:
            self.crash_fx(img, i)
        if lv.track == 7 and lv.cue("INSERT COIN!", -1) <= i < lv.cue("WE OWN THIS MINUTE!", 0) and song.kick(i) > 0.4:
            ptext(img, (cx, oy + 0.14 * L), "INSERT COIN", AMBER, fit_scale("INSERT COIN", 0.7 * L, 5 * s), "mm")
        if lv.track == 5 and i < lv.end:
            self.boss_bar(img, i)
        if lv.track == 11 and lv.rewind(i) is not None and int(i / fps * 4) % 2 == 0:
            ptext(img, (ox + 0.05 * L, oy + 0.05 * L), "<< REWIND", WHITE, fit_scale("<< REWIND", 0.5 * L, 3 * s))

    def message(self, img, i):
        """The latest system message, typed out in its box at the bottom of the square."""
        lv, song, ctx = self.level, self.song, self.ctx
        L, ox, oy, s, fps = song.L, song.ox, song.oy, ctx.s, ctx.fps
        cx = ox + L / 2
        k = int(np.searchsorted(self.mframes, i, side="right")) - 1                 # system messages
        if k >= 0:
            t0, msg = self.msgs[k]
            x = (i - t0) / (2.6 * fps)
            if x < 1 and not (0 <= i - lv.flash < fps) and msg != GO.get(lv.track) and msg not in dict(WHISPERS):
                n = int(len(msg) * min(1.0, x / 0.3))
                rows = [msg]
                sc = fit_scale(msg, 0.8 * L, 2.4 * s)
                if sc < 1.8 * s and " " in msg:                                     # too small: two rows instead
                    sp = [k for k, c in enumerate(msg) if c == " "]
                    cut = min(sp, key=lambda k: abs(k - len(msg) / 2))
                    rows = [msg[:cut], msg[cut + 1:]]
                    sc = min(fit_scale(r, 0.8 * L, 2.4 * s) for r in rows)
                sc = max(1, int(round(sc)))
                y = oy + (0.5 if lv.track == 10 and i >= lv.end else 0.88) * L
                d = ImageDraw.Draw(img)
                half = 15 * sc * len(rows) + 7 * sc
                d.rectangle((ox + 0.06 * L, y - half, ox + 0.94 * L, y + half), fill=INK, outline=VIOLET)
                col = (255, 80, 80) if msg in RED_LINES else (180, 225, 255) if msg in GHOST_LINES else (140, 255, 170)
                for k, row in enumerate(rows):
                    shown = row[:max(0, n - sum(len(r) + 1 for r in rows[:k]))]
                    ptext(img, (cx, y + (k - (len(rows) - 1) / 2) * 30 * sc), shown or " ", col, sc, "mm")

    def crash_fx(self, img, i):
        lv, song, ctx = self.level, self.song, self.ctx
        L, ox, oy, s, fps = song.L, song.ox, song.oy, ctx.s, ctx.fps
        c = lv.crash(i)
        d = ImageDraw.Draw(img)
        n = 0 if c is None else c[0] + 1
        for k in range(min(n, len(self.cracks))):                                  # cracks stay, more each crash
            a = 0.5 if k < n - 1 else 0.9
            for pts in self.cracks[k]:
                d.line([(ox + u * L, oy + v * L) for u, v in pts], fill=rgb(WHITE, a), width=max(1, int(2 * s)))
        if c is None:
            return
        f = c[1] / fps
        sq = (int(ox), int(oy), int(ox + L), int(oy + L))
        if f < 0.12:
            img.paste(Image.new("RGB", (sq[2] - sq[0], sq[3] - sq[1]), WHITE), sq[:2])
        elif f < 0.6:
            img.paste(Image.new("RGB", (sq[2] - sq[0], sq[3] - sq[1]), (0, 0, 0)), sq[:2])
            ptext(img, (ox + L / 2, oy + L / 2), "CRASH", (255, 70, 70), 6 * s, "mm")
        elif f < 1.8:
            region = img.crop(sq)
            img.paste(Image.blend(region, Image.new("RGB", region.size), 0.5), sq[:2])
            ptext(img, (ox + L / 2, oy + 0.4 * L), "RESPAWNING", WHITE, fit_scale("RESPAWNING", 0.8 * L, 4 * s), "mm")
            ptext(img, (ox + L / 2, oy + 0.55 * L), str(3 - int((f - 0.6) / 0.4)), PINK, 8 * s, "mm")
        bar = song.clock.frames_per_beat * 4
        e = (c[1] - 8 * bar) / fps
        if 0 <= e < 1.5:
            ptext(img, (ox + L / 2, oy + 0.2 * L), "EXTRA LIFE +1", (120, 255, 150), fit_scale("EXTRA LIFE +1", 0.8 * L, 4 * s), "mm")

    def clear_card(self, img, i):
        lv, song, ctx = self.level, self.song, self.ctx
        L, ox, oy, s, fps = song.L, song.ox, song.oy, ctx.s, ctx.fps
        if lv.track == 12:
            return self.last_words(img, i)
        x = min(1.0, (i - lv.end) / (0.6 * fps))
        sq = (int(ox), int(oy), int(ox + L), int(oy + L))
        region = img.crop(sq)
        img.paste(Image.blend(region, Image.new("RGB", region.size, INK), (0.45 if lv.track in END else 0.75) * x), sq[:2])
        cx = ox + L / 2
        if lv.track == 4:
            lines = [("ACHIEVEMENT UNLOCKED", AMBER), ("SURVIVED THE IMPOSSIBLE", WHITE), ("CAUSE OF FAILURE", AMBER),
                     ("ROMANTIC DISTRACTION", PINK), ("PLAY AGAIN?  ALWAYS", (120, 255, 150))]
        elif lv.track == 11:
            lines = [("MEMORY RESTORED", (120, 255, 150)), ("", WHITE), ("SAVE SLOT 03", AMBER), ("PLAYER THREE", PINK)]
        elif lv.track == 10:
            lines = [("UNIVERSE ACCEPTED", (120, 255, 150)), ("", WHITE), ("LIFE-SIGNS DETECTED  3", AMBER),
                     ("ONE LEFT BEHIND", PINK)]
        elif lv.track == 9:
            lines = [("ACCESS GRANTED", (120, 255, 150)), ("", WHITE), ("HIDDEN FACTION DETECTED", AMBER),
                     ("PLAYERS REMAINING  UNKNOWN", WHITE)]
        elif lv.track == 8:
            lines = [("NEW GAME +", (120, 255, 150)), ("", WHITE), ("TRACK 08 COMPLETE", AMBER), ("NEXT  UNKNOWN", WHITE)]
        elif lv.track == 7:
            lines = [("NEW RECORD", (120, 255, 150)), ("", WHITE), ("SECRET RANK  BEYOND HUMAN", AMBER),
                     ("NEXT  UNKNOWN SECTOR", WHITE)]
        elif lv.track == 6:
            lines = [("STAY TOGETHER", PINK), ("", WHITE), ("GAME SAVED", (120, 255, 150)), ("SLOT 06  VELVET GALAXY", WHITE)]
        elif lv.track == 5:
            lines = [("GAME COMPLETE", (120, 255, 150)), ("", WHITE), ("PLAYERS ON THIS SHIP", AMBER),
                     ("1P  2P  0P?", PINK)]
        else:
            nxt = lv.track + 1
            lines = [("LEVEL CLEAR", (120, 255, 150)), ("", WHITE), (f"NEXT  LEVEL {nxt:02d}", AMBER),
                     (TITLES.get(nxt, "TO BE CONTINUED"), WHITE)]
        y = oy + (0.08 if lv.track in END else 0.3) * L
        for k, (text, col) in enumerate(lines):
            if text:
                big = k == 0 and lv.track != 4
                ptext(img, (cx, y), text, col, fit_scale(text, 0.85 * L, (6 if big else 3) * s), "mm", alpha=x)
            y += (0.14 if k == 0 and lv.track != 4 else 0.1) * L

    def last_words(self, img, i):
        """Level 12's end: the screen goes black, the four whispered words appear one by one; on NEW GAME
        AVAILABLE the black lifts off the level-select screen and PRESS START blinks - the game starts over."""
        lv, song, ctx = self.level, self.song, self.ctx
        L, ox, oy, s, fps = song.L, song.ox, song.oy, ctx.s, ctx.fps
        new = lv.cue("NEW GAME AVAILABLE", song.total)
        dark = 0.92 * min(1.0, (i - lv.end) / (1.0 * fps))
        if i >= new:
            dark *= max(0.15, 1 - (i - new) / (1.5 * fps))
        sq = (int(ox), int(oy), int(ox + L), int(oy + L))
        region = img.crop(sq)
        img.paste(Image.blend(region, Image.new("RGB", region.size, (0, 0, 0)), dark), sq[:2])
        cx = ox + L / 2
        for k, (text, col) in enumerate(WHISPERS):
            c = lv.cue(text)
            if c is not None and c <= i < new:
                a = min(1.0, (i - c) / (0.6 * fps), (new - i) / (0.6 * fps))
                ptext(img, (cx, oy + (0.22 + 0.14 * k) * L), text, col,
                      fit_scale(text, 0.8 * L, (6 if k == 3 else 4) * s), "mm", alpha=max(0.0, a))
        if i >= new + 2.8 * fps and int(i / fps * 2) % 2 == 0:
            ptext(img, (cx, oy + 0.78 * L), "PRESS START", AMBER, 4 * s, "mm")

    def overlay(self, img, i):
        d = ImageDraw.Draw(img)
        k = self.level.off(i, "NO FINAL SCREEN") if self.level.track == 12 else 0.0
        before = img.copy() if k > 0 else None
        self.left(img, d, i)
        self.right(img, ImageDraw.Draw(img), i)
        if before is not None:                                              # level 12: no final screen - the HUD goes
            img.paste(Image.blend(img, before, k))
        self.square_fx(img, i)
