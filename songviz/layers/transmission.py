"""TRANSMISSION theme (--theme transmission): each cover comes alive, one look per song, the song as the signal.

Stage      the square cover sharp in the middle of the frame, the sides in its edge colour
Ping       01 STILL: every kick sends one thin ring out of the point of light; the strongest drop sends one
           across the whole screen, and the rings after it are brighter
Halo       02 ALIVE: the cover's rings play the spectrum (inner ring bass, outer rings highs); glitch dashes at
           the sides flicker with the hats; drops bloom the flare and push the rings out
Groove     03 GOLDEN RECORD: the song cuts its own spiral groove into the record as it plays (the record turns
           once every two bars, the groove wobbles with the loudness); the strongest drop flashes a pulsar map
Distance   04 NOT: a pulse leaves the near star every bar and fades before it reaches the far one; on the last
           big drop one arrives, the far star flares and answers; a readout counts the distance down
Streams    05 ALONE: the left stream plays the left channel, the right stream the right channel, meeting in a
           flash that beats with the kick; drops twist them together; in the outro they settle into one line
Waveform   (layers/waveform.py) a thin voice line in the empty sky above the cover's light
Grain      film grain and faint scan lines over everything
Sentence   STILL ALIVE · GOLDEN RECORD · NOT ALONE across the top, this song's word lit; DUSKGLASS top left

All pure functions of the frame index (state precomputed), so frames render in any order.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..palette import rgb
from .album import INTRO
from .motion import BarClock, ease
from .phonk import thin_font
from .space import mono_font

WORDS = ["STILL", "ALIVE", "·", "GOLDEN RECORD", "·", "NOT", "ALONE"]
LIT = {1: 0, 2: 1, 3: 3, 4: 5, 5: 6}   # track number -> its word in WORDS


class Stage:
    """The square cover centred at full height (portrait: full width), the sides in the cover's edge colour."""

    def __init__(self, ctx, path):
        self.ctx = ctx
        W, H = ctx.W, ctx.H
        self.L = L = min(W, H)
        self.ox, self.oy = (W - L) / 2, (H - L) / 2
        self.art = Image.open(path).convert("RGB") if path else None
        if self.art is None:
            self.img = Image.new("RGB", (W, H))
            return
        a = np.asarray(self.art.resize((256, 256)), float)
        edge = np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3), a[:, :8].reshape(-1, 3), a[:, -8:].reshape(-1, 3)])
        fill = Image.new("RGB", (W, H), tuple(int(v) for v in np.median(edge, axis=0)))   # the cover's own edge colour
        sq = self.art.resize((L, L), Image.LANCZOS)
        e = int(0.06 * L)                                                      # feathered edge: no visible seam
        mask = Image.new("L", (L, L), 0)
        ImageDraw.Draw(mask).rectangle((e, e, L - e, L - e), fill=255)
        fill.paste(sq, (int(self.ox), int(self.oy)), mask.filter(ImageFilter.GaussianBlur(e / 2)))
        self.img = fill

    def render(self, i: int) -> Image.Image:
        return self.img.copy()

    def p(self, u: float, v: float) -> tuple[float, float]:
        """Cover coordinates (0..1) to frame pixels."""
        return self.ox + u * self.L, self.oy + v * self.L

    def light(self, box=(0, 0, 1, 1), centroid: bool = False) -> tuple[float, float]:
        """Brightest spot of the cover inside `box` (fractions), or the centroid of its bright pixels."""
        if self.art is None:
            return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        g = np.asarray(self.art.convert("L").resize((256, 256)).filter(ImageFilter.GaussianBlur(3)), float)
        x0, y0, x1, y1 = (int(round(v * 256)) for v in box)
        g = g[y0:y1, x0:x1]
        if centroid:
            ys, xs = np.nonzero(g >= 0.6 * g.max())
            y, x = ys.mean(), xs.mean()
        else:
            y, x = np.unravel_index(np.argmax(g), g.shape)
        return (x0 + x + 0.5) / 256, (y0 + y + 0.5) / 256

    def radius(self, centre, frac: float = 0.35) -> float:
        """Rough radius (cover fraction) of the bright shape around `centre`."""
        if self.art is None:
            return 0.25
        g = np.asarray(self.art.convert("L").resize((256, 256)), float)
        ys, xs = np.nonzero(g >= frac * g.max())
        return float(np.percentile(np.hypot(xs / 256 - centre[0], ys / 256 - centre[1]), 95))


def band(f, lo_hz: float, hi_hz: float) -> np.ndarray:
    n = f.spectrum.shape[1]
    k = lambda hz: int(np.clip(n * math.log(hz / 30.0) / math.log(16000 / 30.0), 0, n - 1))
    return f.spectrum[:, k(lo_hz):k(hi_hz) + 1].mean(axis=1)


def hero(f):
    """Frame of the strongest drop (None if the song has none)."""
    return int(max(f.drops, key=lambda d: d[1])[0]) if f.drops else None


def ring(d, c, r, col, a, width):
    if a > 0.01 and r > 1:
        d.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), outline=rgb(col, a), width=max(1, int(width)))


def glow(d, c, r, col, a, steps: int = 6):
    for k in range(steps, 0, -1):                                              # soft disc: dim and wide to bright and small
        rr = r * k / steps
        d.ellipse((c[0] - rr, c[1] - rr, c[0] + rr, c[1] + rr), fill=rgb(col, a * (1 - k / (steps + 1)) ** 1.5))


class Ping:
    COL = (200, 230, 255)
    LIFE = 2.6  # s

    def __init__(self, ctx, stage):
        self.ctx, self.st = ctx, stage
        f = ctx.f
        self.c = stage.p(*stage.light())
        self.kicks = [int(b) for b in f.beat_frames if b < f.n_frames and f.beat[int(b)] >= 0.3]
        self.hero = hero(f)
        self.bass = band(f, 30, 160)

    def draw(self, d, i):
        ctx, L, s = self.ctx, self.st.L, self.ctx.s
        life = self.LIFE * ctx.fps
        after = self.hero is not None and i >= self.hero
        for b in self.kicks:
            age = i - b
            if 0 <= age < life:
                x = age / life
                ring(d, self.c, ease("out_cubic", x) * L * 0.55, self.COL, (0.75 if after else 0.35) * (1 - x) ** 1.5, 2 * s)
        if self.hero is not None and 0 <= i - self.hero < 3 * ctx.fps:            # the one that crosses everything
            x = (i - self.hero) / (3 * ctx.fps)
            ring(d, self.c, ease("out_cubic", x) * math.hypot(ctx.W, ctx.H), self.COL, 1 - x, 5 * s)
        glow(d, self.c, (10 + 26 * float(self.bass[i])) * s, self.COL, 0.5 + 0.5 * float(self.bass[i]))


class Halo:
    COL = (120, 220, 255)
    RINGS = 7

    def __init__(self, ctx, stage):
        self.ctx, self.st = ctx, stage
        f = ctx.f
        self.u = stage.light(centroid=True)
        self.c = stage.p(*self.u)
        self.R = stage.radius(self.u) * stage.L
        n = f.spectrum.shape[1]
        edges = np.linspace(0, n, self.RINGS + 1).astype(int)
        self.lv = np.stack([f.spectrum[:, a:b].mean(axis=1) for a, b in zip(edges[:-1], edges[1:])], axis=1)
        hats = band(f, 6000, 15000)
        self.hats = np.clip(np.maximum(0, np.diff(hats, prepend=hats[:1])) * 12, 0, 1)
        self.drops = sorted(int(d) for d, _ in f.drops or [])

    def draw(self, d, i):
        ctx, s = self.ctx, self.ctx.s
        k = np.searchsorted(self.drops, i, side="right") - 1
        push = 0.0
        if k >= 0 and i - self.drops[k] < ctx.fps:
            push = 1 - (i - self.drops[k]) / ctx.fps
        for j in range(self.RINGS):
            lv = float(self.lv[i, j])
            r = self.R * (0.3 + 0.7 * j / (self.RINGS - 1)) * (1 + 0.12 * push)
            ring(d, self.c, r, self.COL, 0.12 + 0.8 * lv, (1 + 6 * lv) * s)
        h = float(self.hats[i])
        if h > 0.05:                                                           # glitch dashes beside the rings
            rng = np.random.default_rng([i // 2, 7])
            for _ in range(int(6 + 18 * h)):
                side = rng.choice([-1, 1])
                x = self.c[0] + side * rng.uniform(1.15, 1.9) * self.R
                y = self.c[1] + rng.uniform(-0.6, 0.6) * self.R
                w = rng.uniform(0.04, 0.2) * self.R
                d.line((x - w, y, x + w, y), fill=rgb(self.COL, h * rng.uniform(0.3, 0.9)), width=max(1, int(2 * s)))
        glow(d, self.c, (0.12 + 0.25 * push) * self.R, (230, 245, 255), 0.6 + 0.4 * push)


class Groove:
    COL = (255, 190, 110)

    def __init__(self, ctx, stage):
        self.ctx, self.st = ctx, stage
        f = ctx.f
        self.u = stage.light(centroid=True)
        self.c = stage.p(*self.u)
        R = stage.radius(self.u, 0.3) * stage.L
        self.r0, self.r1 = 0.45 * R, 0.95 * R
        self.omega = 2 * math.pi / (2 * 4 * BarClock(f).frames_per_beat)           # one turn per two bars
        self.head = math.radians(-35)                                              # where the stylus cuts
        self.n = max(1, round(f.duration * f.fps))
        self.amp = np.asarray(f.rms, float)
        self.hero = hero(f)

    def draw(self, d, i):
        ctx, s = self.ctx, self.ctx.s
        ks = np.arange(0, i + 1, 2)
        if len(ks) > 1:
            r = self.r0 + (self.r1 - self.r0) * ks / self.n + self.amp[ks] * 2.5 * s * np.sin(ks * 1.7)
            a = self.head - self.omega * (i - ks)
            pts = list(zip((self.c[0] + r * np.cos(a)).tolist(), (self.c[1] + r * np.sin(a)).tolist()))
            d.line(pts, fill=rgb((255, 236, 205), 0.26), width=max(1, int(1.5 * s)))   # light lines read on the gold
        rh = self.r0 + (self.r1 - self.r0) * i / self.n
        tip = (self.c[0] + rh * math.cos(self.head), self.c[1] + rh * math.sin(self.head))
        glow(d, tip, (6 + 8 * float(self.amp[i])) * s, (255, 235, 200), 0.9)     # the stylus cutting
        if self.hero is not None and 0 <= i - self.hero < 1.6 * ctx.fps:          # pulsar map flash
            x = (i - self.hero) / (1.6 * ctx.fps)
            rng = np.random.default_rng(1977)
            for k in range(14):
                ang = 2 * math.pi * k / 14 + rng.uniform(-0.1, 0.1)
                ln = self.r1 * rng.uniform(0.35, 0.95)
                e = (self.c[0] + ln * math.cos(ang), self.c[1] + ln * math.sin(ang))
                d.line((self.c[0], self.c[1], e[0], e[1]), fill=rgb((255, 240, 210), 1 - x), width=max(1, int(2 * s)))
                for t in rng.uniform(0.3, 1.0, 3):                                 # binary ticks along each line
                    p = (self.c[0] + ln * t * math.cos(ang), self.c[1] + ln * t * math.sin(ang))
                    q = (-math.sin(ang) * 6 * s, math.cos(ang) * 6 * s)
                    d.line((p[0] - q[0], p[1] - q[1], p[0] + q[0], p[1] + q[1]), fill=rgb((255, 240, 210), 1 - x), width=max(1, int(2 * s)))


class Distance:
    COL = (180, 205, 255)
    START_LY = 4.24  # Proxima Centauri

    def __init__(self, ctx, stage):
        self.ctx, self.st = ctx, stage
        f = ctx.f
        self.a = stage.p(*stage.light((0, 0.2, 0.5, 0.8)))
        self.b = stage.p(*stage.light((0.5, 0.2, 1, 0.8)))
        clock = BarClock(f)
        bar = 4 * clock.frames_per_beat
        self.travel = 2 * bar                                                      # a full crossing would take two bars
        big = [int(d) for d, s in f.drops or [] if s >= 0.5]
        self.arrive = big[-1] if big else (hero(f) or int(0.8 * f.n_frames))
        self.sent = []
        k = math.ceil((INTRO * f.fps - clock.anchor) / bar)
        while clock.anchor + k * bar < f.n_frames:
            self.sent.append(int(clock.anchor + k * bar))
            k += 1
        self.font = mono_font(int(22 * ctx.s))

    def _pulse(self, d, frm, to, x, a):
        p = (frm[0] + (to[0] - frm[0]) * x, frm[1] + (to[1] - frm[1]) * x)
        tail = (frm[0] + (to[0] - frm[0]) * max(0, x - 0.08), frm[1] + (to[1] - frm[1]) * max(0, x - 0.08))
        d.line((tail, p), fill=rgb(self.COL, a * 0.6), width=max(1, int(3 * self.ctx.s)))
        glow(d, p, 9 * self.ctx.s, (230, 240, 255), a)

    def draw(self, d, i):
        ctx, s = self.ctx, self.ctx.s
        d.line((self.a, self.b), fill=rgb(self.COL, 0.07), width=1)
        first = self.arrive - self.travel                                          # the pulse that makes it leaves here
        for t0 in self.sent:
            x = (i - t0) / self.travel
            if not 0 <= x < 1:
                continue
            if t0 < first:
                self._pulse(d, self.a, self.b, x, max(0.0, 1 - x / 0.7))           # fades before it arrives
            elif t0 > self.arrive:                                                 # contact: both ways now
                self._pulse(d, self.a, self.b, x, 1.0)
                self._pulse(d, self.b, self.a, x, 1.0)
        if 0 <= i - first < self.travel:
            self._pulse(d, self.a, self.b, (i - first) / self.travel, 1.0)
        if i >= self.arrive:
            x = (i - self.arrive) / ctx.fps
            glow(d, self.b, (14 + 40 * max(0.0, 1 - x / 2)) * s, (230, 240, 255), 1.0)  # the far star answers
        d.text((self.b[0], self.b[1] + 34 * s), self.readout(i), font=self.font, fill=rgb(self.COL, 0.8), anchor="mm")

    def readout(self, i: int) -> str:
        if i >= self.arrive:
            return "RECEIVED"
        x = max(0.0, (i - INTRO * self.ctx.fps) / max(1, self.arrive - INTRO * self.ctx.fps))
        return f"{self.START_LY * (1 - x):.2f} LY"


class Streams:
    COL = (255, 195, 130)
    PTS = 128  # waveform points per stream (divides the 4096-sample window)

    def __init__(self, ctx, stage):
        import soundfile as sf
        self.ctx, self.st = ctx, stage
        f = ctx.f
        self.c = stage.p(*stage.light((0.3, 0.3, 0.7, 0.7)))
        y, sr = sf.read(str(ctx.cfg.audio), dtype="float32", always_2d=True)
        if y.shape[1] == 1:
            y = np.repeat(y, 2, axis=1)
        win = 4096
        yp = np.pad(y[:, :2], ((win, win), (0, 0)))
        centres = (((np.arange(f.n_frames) + 0.5) / f.fps) * sr).astype(int) + win
        offs = np.arange(-win // 2, win // 2)
        w = np.empty((f.n_frames, self.PTS, 2), np.float32)
        for a in range(0, f.n_frames, 128):                                        # in batches: bounded memory
            seg = yp[centres[a:a + 128, None] + offs[None, :]]                     # (m, win, 2)
            w[a:a + 128] = seg.reshape(len(seg), self.PTS, -1, 2).mean(axis=2)
        self.w = (w / (np.percentile(np.abs(w), 99.5) + 1e-9)).clip(-1.5, 1.5).astype(np.float16)
        self.drops = sorted(int(d) for d, _ in f.drops or [])
        self.outro = int(0.88 * f.n_frames)
        self.beat = f.beat

    def _base(self, x):
        """The covers' S-curve through the flash, x in frame pixels."""
        W = self.ctx.W
        u = (x - self.c[0]) / (W / 2)
        return self.c[1] + 0.08 * self.st.L * np.tanh(2.2 * u)

    def draw(self, d, i):
        ctx, s, L = self.ctx, self.ctx.s, self.st.L
        k = np.searchsorted(self.drops, i, side="right") - 1
        twist = max(0.0, 1 - (i - self.drops[k]) / (3 * ctx.fps)) if k >= 0 else 0.0
        calm = 1 - min(1.0, max(0.0, (i - self.outro) / (0.1 * ctx.f.n_frames)))      # outro: settles into one line
        amp = 0.07 * L * calm * (1 + twist)
        for ch, (x0, x1) in enumerate(((0, self.c[0]), (self.c[0], ctx.W))):
            xs = np.linspace(x0, x1, self.PTS)
            env = np.sin(np.linspace(0, math.pi, self.PTS)) ** 0.7                 # pinned at the flash and the edge
            wv = self.w[i, :, ch].astype(float)
            ys = self._base(xs) + amp * env * wv
            if twist > 0:                                                         # the other stream wraps around it
                ys2 = self._base(xs) - amp * env * wv * 0.8 * twist
                d.line(list(zip(xs.tolist(), ys2.tolist())), fill=rgb(self.COL, 0.5 * twist), width=max(1, int(2 * s)), joint="curve")
            d.line(list(zip(xs.tolist(), ys.tolist())), fill=rgb(self.COL, 0.85), width=max(1, int(3 * s)), joint="curve")
        b = float(self.beat[i])
        glow(d, self.c, (16 + 40 * b + 30 * twist) * s, (255, 235, 210), 0.7 + 0.3 * b)


TRACKS = {1: Ping, 2: Halo, 3: Groove, 4: Distance, 5: Streams}


class Grain:
    def __init__(self, ctx, seed: int = 83):
        self.ctx = ctx
        H, W = ctx.H, ctx.W
        self.noise = np.random.default_rng(seed).integers(-7, 8, (H + 43, W + 61, 1)).astype(np.int16)
        self.scan = np.where(np.arange(H) % 3 == 0, 0.94, 1.0).astype(np.float32)[:, None, None]

    def overlay(self, img: Image.Image, i: int):
        ctx = self.ctx
        a = np.asarray(img).astype(np.float32)
        a *= self.scan
        oy, ox = (i * 7) % 43, (i * 13) % 61
        a += self.noise[oy:oy + ctx.H, ox:ox + ctx.W]
        img.paste(Image.fromarray(a.clip(0, 255).astype(np.uint8)))


class Sentence:
    """The EP's sentence along the bottom, this song's word lit; the artist and EP small at the top left."""

    def __init__(self, ctx, track: int):
        self.ctx, self.lit = ctx, LIT.get(track)
        s = ctx.s
        self.font, self.small = thin_font(int(26 * s)), thin_font(int(24 * s))
        sp = lambda w: " ".join(w)
        probe = ImageDraw.Draw(Image.new("L", (1, 1)))
        gap = int(34 * s)
        widths = [probe.textlength(sp(w), font=self.font) for w in WORDS]
        x = (ctx.W - sum(widths) - gap * (len(WORDS) - 1)) / 2
        self.pos = []
        for w, wd in zip(WORDS, widths):
            self.pos.append(x)
            x += wd + gap
        self.y = 0.07 * ctx.H if ctx.W >= ctx.H else 0.1 * ctx.H                  # top: the covers carry their word at the bottom
        self.words = [sp(w) for w in WORDS]
        artist = " ".join((ctx.cfg.artist or "").upper())
        self.top = [(artist, (235, 235, 245)), ("  ".join("TRANSMISSION"), (140, 150, 170))]

    def overlay(self, img: Image.Image, i: int):
        ctx = self.ctx
        if i < INTRO * ctx.fps * 0.8:
            return
        fade = min(1.0, (i - INTRO * ctx.fps * 0.8) / ctx.fps)
        d = ImageDraw.Draw(img)
        for k, (w, x) in enumerate(zip(self.words, self.pos)):
            col = (240, 240, 250) if k == self.lit else (80, 85, 100)
            d.text((x, self.y), w, font=self.font, fill=tuple(int(c * fade) for c in col), anchor="ls")
        x, y = 0.04 * ctx.W, 0.07 * ctx.H
        if ctx.H > ctx.W:                                                          # portrait: artist block above the sentence
            y = 0.04 * ctx.H
        for k, (t, col) in enumerate(self.top):
            d.text((x, y + k * 36 * ctx.s), t, font=self.small, fill=tuple(int(c * fade) for c in col), anchor="ls")


class ShortText:
    """Shorts: the --caption lines ("a | b | c") appear one by one under the sentence over the first 70% of the
    clip, then they clear and the track's word fills the end, big and thin. No full stops (Shorts)."""

    def __init__(self, ctx, first: int, end: int, lines: list[str], word: str):
        self.ctx, self.first, self.end = ctx, first, end
        s = ctx.s
        self.lines = [l.replace(".", "") for l in lines]
        self.font = thin_font(int(44 * s))
        n = max(1, len(self.lines))
        span = 0.7 * (end - first)
        self.at = [first + span * k / n for k in range(n)]
        self.card = first + 0.72 * (end - first)
        size = int(150 * s)
        probe = ImageDraw.Draw(Image.new("L", (1, 1)))
        self.word = " ".join(word)
        while size > 40 and probe.textlength(self.word, font=thin_font(size)) > 0.8 * ctx.W:
            size -= 8
        self.big = thin_font(size)

    def overlay(self, img: Image.Image, i: int):
        ctx, fps = self.ctx, self.ctx.fps
        d = ImageDraw.Draw(img)
        if i < self.card:
            for k, (t0, line) in enumerate(zip(self.at, self.lines)):
                if i >= t0:
                    a = min(1.0, (i - t0) / (0.4 * fps))
                    d.text((ctx.W / 2, 0.145 * ctx.H + k * 62 * ctx.s), line, font=self.font,
                           fill=tuple(int(240 * a) for _ in range(3)), anchor="mm")
            return
        a = min(1.0, (i - self.card) / (0.5 * fps))
        dim = Image.new("RGB", img.size)
        img.paste(Image.blend(img, dim, 0.45 * a))                                 # the visual steps back for the word
        d = ImageDraw.Draw(img)
        d.text((ctx.W / 2, ctx.H / 2), self.word, font=self.big, fill=tuple(int(245 * a) for _ in range(3)), anchor="mm")
