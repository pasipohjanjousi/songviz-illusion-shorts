"""Devil on the Backbeat theme (--theme devil): a worn 1950s record sleeve that swings on 2 and 4.

Sunburst  the covers' ray burst behind everything: each ray follows a slice of the spectrum, the whole
          burst slowly turns and flares on every backbeat
Smoke     cigarette-smoke curls drifting up from the bottom, billowing on the kicks
Paper     full-frame print grade: warm ink tones, paper grain, a little ink misregistration, vignette,
          and the backbeat jolt (a downward knock of the frame on 2 and 4)
Meters    two needle VU meters, bottom corners: DEVIL (the highs: flute, hats) against SOUL (the low mids:
          guitar, voice); the louder one lights its lamp
Beatbox   comic sound words popping on the hits: TSS-KA on the backbeat, BOOM on strong downbeat kicks,
          a big one on each drop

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
from .text import load_font

POSTER_FONTS = ["C:/Windows/Fonts/COOPBL.TTF", "C:/Windows/Fonts/ROCKEB.TTF", "/Library/Fonts/Cooper Black.ttf"]
INK = (26, 18, 20)
CREAM = (242, 230, 201)


def poster_font(size: int):
    for path in POSTER_FONTS:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return load_font(size)


def band_of(f, hz: float) -> int:
    """Spectrum band holding `hz` (bands are log-spaced 30 Hz .. 16 kHz)."""
    n = f.spectrum.shape[1]
    return int(np.clip(n * math.log(hz / 30.0) / math.log(16000 / 30.0), 0, n - 1))


def backbeats(ctx) -> list[int]:
    """Frames of the snare on 2 and 4: the bar clock's backbeat slots, each snapped to the strongest
    high-band onset within a quarter beat (so tempo drift doesn't pile up), kept only where there is one."""
    if hasattr(ctx, "_backbeats"):
        return ctx._backbeats
    f = ctx.f
    clock = BarClock(f)
    hi = f.spectrum[:, band_of(f, 1500):band_of(f, 7000) + 1].mean(axis=1)
    onset = np.maximum(0, np.diff(hi, prepend=hi[:1]))
    floor = np.percentile(onset, 85) if len(onset) else 0
    fpb, win = clock.frames_per_beat, max(1, int(clock.frames_per_beat / 4))
    out = []
    k = math.ceil(-clock.anchor / fpb)
    while clock.anchor + k * fpb < f.n_frames:
        if k % 2:                                                                 # beats 2 and 4 (the anchor is beat 1)
            c = int(round(clock.anchor + k * fpb))
            lo, hi_ = max(0, c - win), min(f.n_frames, c + win + 1)
            if hi_ > lo:
                j = lo + int(np.argmax(onset[lo:hi_]))
                if onset[j] > floor:
                    out.append(j)
        k += 1
    ctx._backbeats = out
    return out


def pulse(events, i: int, length: float) -> float:
    """1 at the latest event at or before i, decaying to 0 over `length` frames."""
    k = np.searchsorted(events, i, side="right") - 1
    if k < 0:
        return 0.0
    age = i - events[k]
    return max(0.0, 1 - age / length) ** 2


class Sunburst:
    """Ray burst around the centre: alternating wide and thin rays, lengths from the spectrum, turning
    slowly; every backbeat flares it."""

    RAYS = 28

    def __init__(self, ctx):
        self.ctx = ctx
        self.bb = backbeats(ctx)
        n = ctx.f.spectrum.shape[1]
        self.slices = np.linspace(0, n, self.RAYS // 2 + 1).astype(int)

    def draw(self, d, i: int):
        ctx, f = self.ctx, self.ctx.f
        R = 0.62 * math.hypot(ctx.W, ctx.H)
        spin = 0.04 * float(f.tau[i])
        flare = pulse(self.bb, i, ctx.fps * 0.25)
        spec = f.spectrum[i]
        for k in range(self.RAYS):
            j = k % (self.RAYS // 2)                                              # mirrored: bass at both ends of the burst
            lvl = float(spec[self.slices[j]:self.slices[j + 1]].mean())
            a = spin + 2 * math.pi * k / self.RAYS
            half = (0.045 if k % 2 == 0 else 0.018) * (1 + 0.6 * flare)
            r = R * (0.35 + 0.65 * lvl)
            pts = [(ctx.cx, ctx.cy),
                   (ctx.cx + r * math.cos(a - half), ctx.cy + r * math.sin(a - half)),
                   (ctx.cx + r * math.cos(a + half), ctx.cy + r * math.sin(a + half))]
            col = ctx.palette.at(j / (self.RAYS // 2), i / ctx.fps)
            d.polygon(pts, fill=rgb(col, 0.16 + 0.3 * lvl + 0.35 * flare))


class Smoke:
    """A few smoke curls rising from the bottom: sine-wobbled lines, thicker and brighter on kicks."""

    CURLS = 7

    def __init__(self, ctx, seed: int = 61):
        self.ctx = ctx
        rng = np.random.default_rng(seed)
        self.x0 = rng.uniform(0.05, 0.95, self.CURLS)
        self.phase = rng.uniform(0, 2 * math.pi, self.CURLS)
        self.speed = rng.uniform(0.6, 1.2, self.CURLS)

    def draw(self, d, i: int):
        ctx, f, s = self.ctx, self.ctx.f, self.ctx.s
        t = i / ctx.fps
        b = float(f.beat[i])
        smoke = (200, 190, 175)
        for k in range(self.CURLS):
            y = np.linspace(ctx.H * 1.05, ctx.H * 0.15, 40)
            u = (ctx.H - y) / ctx.H                                               # 0 at the bottom, ~1 at the top
            x = (self.x0[k] * ctx.W + 0.05 * ctx.W * u * np.sin(3.5 * u + self.speed[k] * t + self.phase[k])
                 + 0.02 * ctx.W * np.sin(9 * u - 1.7 * t + self.phase[k]))
            pts = list(zip(x.tolist(), y.tolist()))
            for m in range(3):                                                    # fades out as it rises
                seg = pts[m * 13:(m + 1) * 13 + 1]
                fade = (1 - m / 3) * (0.1 + 0.15 * b)
                d.line(seg, fill=rgb(smoke, fade), width=max(1, int((22 - 5 * m + 12 * b) * s)), joint="curve")


class Paper:
    """The print grade: tones pulled toward ink and cream, ink misregistration, paper grain, vignette,
    and a downward knock of the whole frame on each backbeat."""

    def __init__(self, ctx, seed: int = 67):
        self.ctx = ctx
        H, W = ctx.H, ctx.W
        self.bb = backbeats(ctx)
        self.noise = np.random.default_rng(seed).integers(-12, 13, (H + 41, W + 59, 1)).astype(np.int16)
        yy, xx = np.ogrid[0:H, 0:W]                                              # broadcast, no full-frame index grids
        r2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
        self.vig = np.clip(1.1 - 0.45 * r2, 0.35, 1).astype(np.float32)[..., None]
        ink, cream = np.array(INK, np.float32), np.array(CREAM, np.float32)
        lum = np.linspace(0, 1, 256, dtype=np.float32)[:, None]
        self.tone = ink + (cream - ink) * lum                                     # duotone ramp, ink to cream
        self.shift = max(1, int(3 * ctx.s))

    def overlay(self, img: Image.Image, i: int):
        ctx = self.ctx
        a = np.asarray(img).astype(np.float32)
        lum = a.mean(axis=2).clip(0, 255).astype(np.uint8)
        a *= 0.55                                                                 # in place: keep some colour, mostly print
        a += 0.45 * self.tone[lum]
        a[..., 0] = np.roll(a[..., 0], self.shift, axis=1)                        # red plate a hair off register
        a *= self.vig
        oy, ox = (i * 11) % 41, (i * 17) % 59
        a += self.noise[oy:oy + ctx.H, ox:ox + ctx.W]
        jolt = pulse(self.bb, i, 4)
        if jolt and i >= INTRO * ctx.fps * 0.5:
            a = np.roll(a, int(jolt * 0.012 * ctx.H), axis=0)
            a *= 1 + 0.08 * jolt
        img.paste(Image.fromarray(a.clip(0, 255).astype(np.uint8)))


class Meters:
    """Two needle VU meters in the bottom corners, DEVIL (highs) and SOUL (low mids); the louder lamp lights."""

    def __init__(self, ctx):
        self.ctx = ctx
        f = ctx.f
        sp = f.spectrum
        self.levels = []
        for lo, hi in ((2000, 8000), (150, 900)):
            v = sp[:, band_of(f, lo):band_of(f, hi) + 1].mean(axis=1)
            v = v / (np.percentile(v, 97) + 1e-6)
            out, acc = np.zeros(len(v)), 0.0
            for n, x in enumerate(v):                                             # ballistics: quick up, slow fall
                acc += (min(1.1, x) - acc) * (0.5 if x > acc else 0.12)
                out[n] = acc
            self.levels.append(out)
        self.font = poster_font(int(22 * ctx.s))
        self.R = 0.085 * min(ctx.W, ctx.H)

    def _meter(self, d, cx, cy, v, label, lit):
        s, R = self.ctx.s, self.R
        box = (cx - 1.25 * R, cy - 1.15 * R, cx + 1.25 * R, cy + 0.35 * R)
        d.rounded_rectangle(box, radius=int(8 * s), fill=CREAM, outline=INK, width=max(1, int(3 * s)))
        a0, a1 = 215, 325
        arc = (cx - R, cy - R, cx + R, cy + R)
        d.arc(arc, a0, a0 + (a1 - a0) * 0.75, fill=INK, width=max(1, int(2 * s)))
        d.arc(arc, a0 + (a1 - a0) * 0.75, a1, fill=(170, 40, 40), width=max(2, int(4 * s)))
        a = math.radians(a0 + (a1 - a0) * min(1.0, v))
        d.line((cx, cy, cx + 0.95 * R * math.cos(a), cy + 0.95 * R * math.sin(a)),
               fill=INK, width=max(1, int(2 * s)))
        d.text((cx, cy + 0.2 * R), label, font=self.font, fill=INK, anchor="mm")
        lamp = 0.09 * R
        d.ellipse((box[2] - 3 * lamp, box[1] + lamp, box[2] - lamp, box[1] + 3 * lamp),
                  fill=(255, 90, 40) if lit else (90, 60, 50), outline=INK)

    def overlay(self, img: Image.Image, i: int):
        ctx = self.ctx
        if i < INTRO * ctx.fps * 0.8:
            return
        d = ImageDraw.Draw(img)
        dv, sv = float(self.levels[0][i]), float(self.levels[1][i])
        y = ctx.H - 0.06 * ctx.H - 0.5 * self.R
        self._meter(d, 0.05 * ctx.W + 1.25 * self.R, y, dv, "DEVIL", dv > sv)
        self._meter(d, ctx.W - 0.05 * ctx.W - 1.25 * self.R, y, sv, "SOUL", sv >= dv)


class Beatbox:
    """Comic sound words on the hits: TSS-KA on backbeats, BOOM on strong kicks that land on a downbeat,
    a big KA-BOOM! on each drop. Only while the song is loud enough, at most one word per beat."""

    LIFE = 0.75  # beats
    WORDS = {"tss": ["TSS-KA", "TSS!", "KA!"], "boom": ["BOOM", "BOOM-KA", "BMM!"], "drop": ["KA-BOOM!"]}

    def __init__(self, ctx, seed: int = 71):
        self.ctx, self.seed = ctx, seed
        f = ctx.f
        clock = BarClock(f)
        self.life = clock.frames_per_beat * self.LIFE
        start = INTRO * ctx.fps
        ev = {}
        for b in backbeats(ctx):
            if b >= start and f.rms[min(b, len(f.rms) - 1)] > 0.45:
                ev[b] = "tss"
        for b in f.beat_frames:
            b = int(b)
            if start <= b < f.n_frames and f.beat[b] >= 0.8 and round(clock.beat(b)) % 4 == 0:
                ev[b] = "boom"
        for dr, _ in f.drops or []:
            ev = {b: k for b, k in ev.items() if abs(b - dr) > 2 * clock.frames_per_beat}
            ev[int(dr)] = "drop"
        gap, kept = 0.9 * clock.frames_per_beat, []
        for b in sorted(ev):
            if not kept or b - kept[-1][0] >= gap or ev[b] == "drop":
                kept.append((b, ev[b]))
        self.events = kept
        self.frames = [b for b, _ in kept]
        self._fonts = {}

    def _font(self, size):
        if size not in self._fonts:
            self._fonts[size] = poster_font(size)
        return self._fonts[size]

    def overlay(self, img: Image.Image, i: int):
        ctx, s = self.ctx, self.ctx.s
        k = np.searchsorted(self.frames, i, side="right") - 1
        if k < 0:
            return
        b, kind = self.events[k]
        life = self.life * (3 if kind == "drop" else 1)
        x = (i - b) / life
        if x >= 1:
            return
        rng = np.random.default_rng([self.seed, b])
        word = rng.choice(self.WORDS[kind])
        if kind == "drop":
            px, py, base = ctx.W / 2, ctx.H * 0.45, 190
        else:
            side = rng.choice([-1, 1])
            px = ctx.W / 2 + side * rng.uniform(0.18, 0.36) * ctx.W
            py = rng.uniform(0.2, 0.62) * ctx.H
            base = 110 if kind == "boom" else 80
        size = max(8, int(base * s * (0.4 + 0.6 * ease("out_back", x / 0.25))))
        fade = 1 - ease("in_cubic", max(0.0, (x - 0.5) / 0.5))
        col = (232, 98, 43) if kind != "tss" else (217, 164, 65)
        font = self._font(size)
        stroke = max(2, int(size / 14))
        l, t, r, btm = font.getbbox(word, anchor="mm", stroke_width=stroke)
        pad = int(10 * s) + stroke
        w, h = r - l + 2 * pad, btm - t + 2 * pad
        patch = Image.new("RGBA", (w, h), (0, 0, 0, 0))                           # word-sized, not full-frame
        d = ImageDraw.Draw(patch)
        c = (w / 2, h / 2)
        d.text((c[0] + 6 * s, c[1] + 6 * s), word, font=font, fill=INK + (int(200 * fade),), anchor="mm")  # offset print shadow
        d.text(c, word, font=font, fill=col + (int(255 * fade),), anchor="mm",
               stroke_width=stroke, stroke_fill=INK + (int(255 * fade),))
        patch = patch.rotate(float(rng.uniform(-12, 12)), resample=Image.BICUBIC, expand=True)
        img.paste(patch, (int(px - patch.width / 2), int(py - patch.height / 2)), patch)


FX = ("punchline", "reel")


def sleeve_label(ctx, text: str, size: int, ink=INK, paper=CREAM, max_w: float = 0.84) -> Image.Image:
    """Text set in poster type on a cream paper label with an ink border and an offset print shadow,
    wrapped to `max_w` of the frame width; an RGBA patch."""
    s = ctx.s
    font = poster_font(size)
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    lines, line = [], ""
    for word in text.replace(".", "").split():                                    # no full stops in Shorts
        trial = f"{line} {word}".strip()
        if probe.textbbox((0, 0), trial, font=font)[2] <= max_w * ctx.W - 60 * s or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    lines.append(line)
    lh = int(size * 1.12)
    tw = max(probe.textbbox((0, 0), l, font=font)[2] for l in lines)
    px, py, sh, bw = int(28 * s), int(18 * s), max(3, int(8 * s)), max(2, int(4 * s))
    w, h = tw + 2 * px + sh, lh * len(lines) + 2 * py + sh
    patch = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(patch)
    d.rectangle((sh, sh, w - 1, h - 1), fill=ink + (230,))                         # print shadow
    d.rectangle((0, 0, w - 1 - sh, h - 1 - sh), fill=paper + (255,), outline=ink + (255,), width=bw)
    for k, l in enumerate(lines):
        d.text(((w - sh) / 2, py + k * lh + lh / 2), l, font=font, fill=ink + (255,), anchor="mm")
    return patch


def slam(img: Image.Image, patch: Image.Image, cx: float, cy: float, x: float, alpha: float = 1.0, rot: float = 0.0):
    """Paste `patch` centred on (cx, cy), slamming in: oversized at x=0, settled by x=1 (x in 0..1)."""
    k = 1 + 0.6 * (1 - ease("out_back", x))
    p = patch.resize((max(1, int(patch.width * k)), max(1, int(patch.height * k))), Image.BILINEAR) if k != 1 else patch
    if rot:
        p = p.rotate(rot, resample=Image.BICUBIC, expand=True)
    if alpha < 1:
        p = p.copy()
        p.putalpha(p.getchannel("A").point(lambda v: int(v * alpha)))
    img.paste(p, (int(cx - p.width / 2), int(cy - p.height / 2)), p)


class DevilCaption:
    """The Shorts hook as a cream sleeve label slammed onto the frame, slightly askew; holds, then fades."""

    HOLD, FADE, IN = 2.6, 0.5, 0.25

    def __init__(self, ctx, text: str, first: int):
        self.ctx, self.first = ctx, first
        self.patch = sleeve_label(ctx, text.replace("…", " "), int(64 * ctx.s))

    def overlay(self, img: Image.Image, i: int):
        ctx = self.ctx
        t = (i - self.first) / ctx.fps
        if t < 0 or t > self.HOLD + self.FADE:
            return
        a = 1.0 if t <= self.HOLD else 1 - (t - self.HOLD) / self.FADE
        slam(img, self.patch, ctx.W / 2, 0.24 * ctx.H, t / self.IN, a, rot=-3.0)


class Punchline:
    """Joke-first Shorts: three lines slam in on the backbeat two bars apart (setup, setup, punchline),
    then they clear for a title card (song, artist, READ THE FINE PRINT) from bar 6 to the end."""

    IN = 0.25  # seconds to settle

    def __init__(self, ctx, lines: list[str], first: int):
        self.ctx = ctx
        f, s = ctx.f, ctx.s
        clock = BarClock(f)
        bar = 4 * clock.frames_per_beat
        bb = backbeats(ctx)
        self.at = []
        for k in range(len(lines)):                                               # snap each slot to the next backbeat
            t = first + 2 * k * bar
            nxt = [b for b in bb if t <= b <= t + clock.frames_per_beat * 1.5]
            self.at.append(nxt[0] if nxt else int(t))
        self.card_at = int(first + 6 * bar)
        last = len(lines) - 1
        self.patches = [sleeve_label(ctx, l, int((84 if k == last else 66) * s),
                                     paper=(232, 98, 43) if k == last else CREAM) for k, l in enumerate(lines)]
        y0, dy = (0.47, 0.10) if "reel" in ctx.cfg.fx else (0.56, 0.12)              # reel: clear of the Instagram caption area
        self.ys = [y0 * ctx.H + k * dy * ctx.H for k in range(len(lines))]            # under the face: the grin stays visible
        self.rots = [(-3.0, 2.5, -1.5)[k % 3] for k in range(len(lines))]
        cfg = ctx.cfg
        self.card = [sleeve_label(ctx, cfg.title or "", int(92 * s), paper=CREAM),
                     sleeve_label(ctx, (cfg.artist or "").upper(), int(44 * s), ink=CREAM, paper=INK),
                     sleeve_label(ctx, "READ THE FINE PRINT", int(36 * s), paper=(217, 164, 65))]

    def overlay(self, img: Image.Image, i: int):
        ctx, fps = self.ctx, self.ctx.fps
        if i < self.card_at:
            for at, p, y, r in zip(self.at, self.patches, self.ys, self.rots):
                if i >= at:
                    slam(img, p, ctx.W / 2, y, (i - at) / (self.IN * fps), rot=r)
            return
        x = (i - self.card_at) / (self.IN * fps)
        for k, (p, y) in enumerate(zip(self.card, (0.4, 0.52, 0.6))):            # title, artist, tagline: one after another
            if x - 0.6 * k >= 0:
                slam(img, p, ctx.W / 2, y * ctx.H, x - 0.6 * k, rot=(-2.0, 0.0, 1.5)[k])
