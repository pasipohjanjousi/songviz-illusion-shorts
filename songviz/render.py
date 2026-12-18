"""Frame compositing and the parallel render → encode → mux pipeline."""
from __future__ import annotations

import dataclasses
import math
import multiprocessing as mp
import re
import shutil
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from . import ffmpeg
from .audio import Features, analyze
from .layers.coins import CoinStacks
from .layers.devil import Sunburst
from .layers.space import Planet, WarpStars
from .layers.voyage import Gargantua
from .layers.text import Caption
from .layers import Album, Aurora, Background, Bars, Particles, Peaks, Ring, Rings, Text, Timeline, Tunnel, Waveform
from .palette import DEFAULT_COLORS, Palette
from .presets import PRESETS
from .themes import THEMES

NEON = {"rings": Rings, "tunnel": Tunnel, "aurora": Aurora, "peaks": Peaks, "stacks": CoinStacks, "gargantua": Gargantua, "sunburst": Sunburst}



def auto_schedule(f: Features, every: float, n_looks: int, seed: int = 1) -> list[tuple[int, int]]:
    """(start_frame, look) switches roughly every `every` s, each snapped to the nearest kick.

    Starts with look 0 and plays every look before repeating one; deterministic, so every render
    worker computes the same schedule.
    """
    rng = np.random.default_rng(seed)
    out, k, t, deck = [(0, 0)], 0, 0.0, []
    if n_looks < 2:
        return out
    while True:
        t += every * rng.uniform(0.8, 1.2)
        fi = int(t * f.fps)
        if fi >= f.duration * f.fps - every * 0.5 * f.fps:  # don't switch for a short tail
            return out
        if len(f.beat_frames):
            b = f.beat_frames[np.argmin(np.abs(f.beat_frames - fi))]
            if abs(b - fi) <= 2 * f.fps:
                fi = int(b)
        t = fi / f.fps
        if not deck:  # shuffled deck: every look once before any repeats
            deck = [int(j) for j in rng.permutation(n_looks) if j != k]
        k = deck.pop()
        out.append((fi, k))


@dataclass
class Config:
    audio: Path
    out: Path
    preset: str = "neon"
    layers: list[str] | None = None      # overrides the preset's layer list
    title: str | None = None
    artist: str | None = None
    bg: Path | None = None
    cover: Path | None = None
    album: Path | None = None            # album cover for the intro/outro
    badge: bool = True                   # small album cover in the corner (needs album)
    coins: bool = True                   # gold coin rain, bounces and drop explosions
    pile: bool = True                    # landed coins stay and build a treasure pile
    story: str = "space"                 # --theme story scene set: space, dragon, phonk or voyage
    album_words: str = ""                # phonk story: the album's track names, comma list, in order
    tagline: str = ""                    # phonk story: a line under the title, e.g. the album name
    fx: str = ""                         # theme twists, comma list (space: see layers/twists.py)
    coin_rate: float = 1.0               # how many coins rain per kick (relative)
    seed: int = 1                        # style seed: look order, coins, flame
    calm: bool = False                   # fewer, cleaner looks; fewer coins and particles; softer flashes
    theme: str = "dragon-coin"           # theme pack: looks, style ranges and set pieces (themes.py)
    breath: bool = True                  # dragon fire sweeping across on the biggest drop
    flip: bool = True                    # giant coin flip hiding each auto-mode switch
    colors: str = DEFAULT_COLORS
    font: str | None = None
    width: int = 1920
    height: int = 1080
    fps: int = 30
    crf: int = 18
    bands: int = 96
    workers: int = 0                     # 0 = all CPU cores
    preview: float | None = None         # render only N seconds
    start: float | str | None = None     # start this many seconds in, or "drop": just before the biggest drop
    loop: bool = False                   # clip: whole bars (~24 s), end blended into the start
    caption: str | None = None           # clip: big text hook for the first seconds
    bg_blur: float = 10.0
    bg_dim: float = 0.45
    beat_zoom: float = 0.045
    trail: float = 0.78                  # per-frame fade of motion trails (0 = off)
    timeline: bool = True
    auto: float = 20.0                   # switch look about every N seconds (0 = off)
    info: bool = True                    # show detected BPM and key under the artist
    bpm: float | None = None             # override the detected tempo
    key: str | None = None               # override the detected key, e.g. "G minor"

    def preset_opts(self) -> dict:
        return PRESETS[self.preset]

    def layer_names(self) -> list[str]:
        names = list(self.layers or self.preset_opts()["layers"])
        if self.timeline and "timeline" not in names:
            names.append("timeline")
        return names


class Ctx:
    """Everything a layer needs: geometry, features, palette, config."""

    def __init__(self, cfg: Config, feats: Features):
        self.cfg, self.f = cfg, feats
        self.W, self.H = cfg.width, cfg.height
        # Size unit: the shorter side, so round things fit in portrait (Shorts) as well as landscape.
        self.M = min(self.W, self.H)
        self.s = self.M / 1080.0
        self.fps = feats.fps
        self.cx, self.cy = self.W / 2, self.H * 0.47
        self.palette = Palette(cfg.colors)


class FrameRenderer:
    def __init__(self, cfg: Config, feats: Features):
        if cfg.height > cfg.width and cfg.preset == "wave" and not cfg.layers:
            cfg = dataclasses.replace(cfg, preset="neon")  # a thin line in a tall frame: start on the ring instead
        ctx = self.ctx = Ctx(cfg, feats)
        names = cfg.layer_names()
        opts = cfg.preset_opts()
        self.bg = Background(ctx) if "background" in names else None
        theme = THEMES[cfg.theme]
        self.overlays = [cls(ctx) for name, cls in (("text", Text), ("timeline", Timeline)) if name in names]
        if theme.decode_title and "text" in names:
            self.overlays[0] = self.title = Text(ctx, decode=True)
        if cfg.caption:
            num = re.match(r"\d+", Path(cfg.audio).stem)
            label = f"// TRANSMISSION {int(num[0]):02d}" if num else "// INCOMING TRANSMISSION"
            self.overlays.append(Caption(ctx, cfg.caption, clip_range(cfg, feats)[0], decode=theme.decode_title,
                                         label=label))
        if cfg.album:
            self.overlays.insert(0, Album(ctx))  # under the text; dims the visuals during intro/outro
        # A "look" = the neon layers, their overlays (the ring's cover disc) and the beat flash.
        self.looks = [self._look(names, opts)]
        self.look_of = np.zeros(ctx.f.n_frames, dtype=int)
        switches = []
        if cfg.auto:
            for p in (theme.calm_looks if cfg.calm else theme.looks):
                if ctx.H > ctx.W and p == "wave":
                    continue  # a thin horizontal line in a tall frame: too static for portrait/Shorts
                if p != cfg.preset or cfg.layers:
                    self.looks.append(self._look(PRESETS[p]["layers"], PRESETS[p]))
            for start, k in auto_schedule(ctx.f, cfg.auto, len(self.looks), cfg.seed):
                self.look_of[start:] = k
                switches.append(start)
        self.trail_at = None  # per-frame trail amounts, if a theme sets them; else cfg.trail
        theme.set_pieces(self, switches)
        W, H = ctx.W, ctx.H
        self.black = Image.new("RGB", (W, H))
        # Trails: the previous neon canvas, faded by `trail` each frame and kept where brighter.
        self.fade = [int(v * cfg.trail) for v in range(256)] * 3
        # Frames until a trail fades below 1/255; a chunk starting mid-song replays this many first.
        self.warmup = math.ceil(math.log(1 / 255) / math.log(cfg.trail)) if 0 < cfg.trail < 1 else 0
        self.prev, self.prev_i = None, None
        self._fades = {}

    def _look(self, names, opts):
        ctx, neon, overlays = self.ctx, [], []
        for name in names:
            if name == "particles":
                neon.append(Particles(ctx, count=85 if ctx.cfg.calm else 170))
            elif name == "planet":
                ring = Ring(ctx)
                planet = Planet(ctx, ring)
                neon += [ring, planet]
                overlays.append(planet)
            elif name == "warpfield":
                neon.append(WarpStars(ctx, count=520, streak=0.2, seed=ctx.cfg.seed))
            elif name == "ring":
                ring = Ring(ctx)
                neon.append(ring)
                overlays.append(ring)
            elif name == "bars":
                neon.append(Bars(ctx))
            elif name in NEON:
                layer = NEON[name](ctx)
                neon.append(layer)
                if hasattr(layer, "overlay"):
                    overlays.append(layer)  # crisp part drawn after the glow (coin stacks)
            elif name == "wave":
                neon.append(Waveform(ctx, **opts.get("wave", {})))
        return neon, overlays, opts.get("flash", 0.0) * (0.5 if ctx.cfg.calm else 1.0)

    def _neon(self, i: int) -> Image.Image:
        if self.warmup and self.prev_i != i - 1:
            # Random access (chunk start): replay the frames whose trail is still visible.
            if self.trail_at is None:
                start = max(0, i - self.warmup)
            else:  # back until the trail has faded out, however long it's stretched
                start, keep = i, 1.0
                while start > 0 and keep > 1 / 255:
                    keep *= float(self.trail_at[start])
                    start -= 1
            self.prev, self.prev_i = None, start - 1
            for j in range(start, i):
                self._neon(j)
        layers = self.looks[self.look_of[i]][0]
        neon = Image.new("RGB", (self.ctx.W, self.ctx.H))
        d = ImageDraw.Draw(neon)
        for layer in layers:
            if getattr(layer, "trail", True):
                self._draw(layer, neon, d, i)
        if self.warmup:
            if self.prev is not None:
                neon = ImageChops.lighter(neon, self.prev.point(self._fade(i)))
            self.prev, self.prev_i = neon, i
        rest = [layer for layer in layers if not getattr(layer, "trail", True)]
        if rest:
            neon = neon.copy()
            d = ImageDraw.Draw(neon)
            for layer in rest:
                self._draw(layer, neon, d, i)
        return neon

    def _fade(self, i):
        if self.trail_at is None:
            return self.fade
        t = round(float(self.trail_at[i]), 3)
        if t not in self._fades:
            self._fades[t] = [int(v * t) for v in range(256)] * 3
        return self._fades[t]

    @staticmethod
    def _draw(layer, img, d, i):
        layer.paint(img, i) if hasattr(layer, "paint") else layer.draw(d, i)

    def render(self, i: int) -> Image.Image:
        ctx = self.ctx
        out = self.bg.render(i) if self.bg else self.black.copy()

        _, look_overlays, flash = self.looks[self.look_of[i]]
        if self.looks[0][0] or len(self.looks) > 1:
            neon = self._neon(i)
            # Two-scale bloom: a tight glow and a wide haze, added on top.
            # Work at half resolution and upscale once (full-res resizes dominate frame time).
            half = neon.reduce(2)
            tight = half.filter(ImageFilter.GaussianBlur(4))
            wide = half.reduce(4).filter(ImageFilter.GaussianBlur(4)).resize(half.size, Image.BILINEAR)
            glow = ImageChops.add(tight, wide).resize((ctx.W, ctx.H), Image.BILINEAR)
            # Screen instead of add: brightens like light does but never clips to flat white.
            out = ImageChops.screen(out, glow)
            out = ImageChops.screen(out, neon)

        for layer in look_overlays:
            layer.overlay(out, i)

        b = float(ctx.f.beat[i])
        if flash and b > 0.05:
            k = flash * b * b
            out = out.point([min(255, int(v * (1 + k) + 40 * k)) for v in range(256)] * 3)
        for layer in self.overlays:  # text and timeline after the flash, so they stay steady
            layer.overlay(out, i)
        return out


class ClipFrames:
    """Frames of the render. With --loop, the first LOOP_XFADE s cross-fade from the clip's own
    continuation (the frames just past its end) into its start, so the last frame flows into the first.
    A second renderer draws the continuation, so both stay sequential (no trail warm-up per frame)."""

    def __init__(self, cfg: Config, feats: Features):
        self.fr = FrameRenderer(cfg, feats)
        self.first, self.end = clip_range(cfg, feats)
        self.x = int(LOOP_XFADE * feats.fps) if cfg.loop else 0
        self.tail = FrameRenderer(cfg, feats) if self.x else None

    def render(self, i: int) -> Image.Image:
        im = self.fr.render(i)
        k = i - self.first
        if self.tail is not None and 0 <= k < self.x:
            a = (k + 0.5) / self.x
            im = Image.blend(self.tail.render(self.end + k), im, a)
        return im


def _render_chunk(cfg: Config, feats: Features, start: int, end: int, seg_path: Path, counter):
    try:
        fr = ClipFrames(cfg, feats)
        proc = ffmpeg.open_video_writer(seg_path, cfg.width, cfg.height, feats.fps, cfg.crf)
        for i in range(start, end):
            proc.stdin.write(fr.render(i).tobytes())
            if counter is not None:
                with counter.get_lock():
                    counter.value += 1
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed while encoding {seg_path.name}")
    except Exception:
        traceback.print_exc()
        sys.exit(1)


def _progress(done: int, total: int, t0: float):
    el = time.time() - t0
    rate = done / el if el > 0 else 0
    eta = (total - done) / rate if rate > 0 else 0
    bar = "#" * int(30 * done / total)
    sys.stdout.write(f"\r  [{bar:<30}] {done}/{total} frames  {rate:5.1f} fps  ETA {int(eta)//60}:{int(eta)%60:02d} ")
    sys.stdout.flush()


def clip_range(cfg: Config, f: Features) -> tuple[int, int]:
    """[first, end) frames to render: the whole song, or --start (seconds, or "drop": 0.5 s before
    the strongest drop that leaves room for the clip) for --preview s."""
    if cfg.start is None:
        return 0, f.n_frames
    if cfg.start == "drop":
        # The strongest drop whose whole clip fits between the album intro and outro;
        # if none fits, the strongest drop anyway.
        length = cfg.preview or (24.0 if cfg.loop else 40.0)  # a loop's length: see loop_frames
        # Open 0.5 s before the hit: Shorts viewers decide in the first second, so no slow build-up.
        pre = 0.5
        fits = [d for d in f.drops or [] if d[0] / f.fps - pre >= 4.0 and d[0] / f.fps - pre + length <= f.duration - 12.0]
        drops = fits or f.drops or []
        s = (max(drops, key=lambda d: d[1])[0] / f.fps - pre) if drops else 4.0
        if f.duration - 12.0 - length >= 4.0:  # room for it: keep the clip clear of the intro and outro
            s = max(4.0, min(s, f.duration - 12.0 - length))
    else:
        s = float(cfg.start)
    first = min(max(0, int(round(s * f.fps))), f.n_frames - 1)
    if cfg.loop:
        return first, first + loop_frames(cfg, f, first)
    end = f.n_frames if not cfg.preview else min(f.n_frames, first + int(round(cfg.preview * f.fps)))
    return first, end


LOOP_XFADE = 0.5  # seconds of the clip's continuation blended into its start


def loop_frames(cfg: Config, f: Features, first: int) -> int:
    """Clip length for a seamless loop: ~--preview (default 24 s) rounded to whole bars at the song's
    tempo, then nudged so the end sits the same distance before a kick as the start does.
    A story (storyboard) clip is exactly one pass of its scenes instead, whatever --preview says."""
    room = f.n_frames - first - int(LOOP_XFADE * f.fps)
    if cfg.theme == "story":
        from .layers.story import BARS, SCENES
        bpm = f.bpm if 40 <= f.bpm <= 240 else 120.0  # the storyboard's own bar clock
        return max(f.fps, min(int(round(BARS * SCENES * 4 * 60 / bpm * f.fps)), room))
    target = (cfg.preview or 24.0) * f.fps
    length = int(round(target))
    if 60 <= f.bpm <= 200:
        bar = 4 * 60 / f.bpm * f.fps
        length = int(round(max(1, round(target / bar)) * bar))
    kicks = np.asarray(f.beat_frames)
    if len(kicks):
        k0 = kicks[np.argmin(np.abs(kicks - first))]              # the kick the clip opens on
        k1 = kicks[np.argmin(np.abs(kicks - (first + length + (k0 - first))))]
        if abs(k1 - (first + length + (k0 - first))) <= 0.2 * f.fps:
            length = int(k1 - k0)
    return max(f.fps, min(length, room))


def render_video(cfg: Config, feats: Features | None = None) -> Path:
    t0 = time.time()
    if feats is None:
        print(f"Analysing {cfg.audio.name} ...")
        feats = analyze(cfg.audio, cfg.fps, cfg.bands, None if cfg.start is not None else cfg.preview)
        print(f"  {feats.n_frames / feats.fps:.1f}s of {feats.duration:.1f}s, {feats.n_frames} frames @ {cfg.fps}fps, {len(feats.beat_frames)} beats, detected ~{feats.bpm:.0f} BPM, {feats.key or 'key unknown'}")
    if cfg.bpm:
        feats.bpm = cfg.bpm
    if cfg.key:
        feats.key = cfg.key
    first, n = clip_range(cfg, feats)
    if first:
        print(f"  clip {first / feats.fps:.1f}s to {n / feats.fps:.1f}s")
    workers = cfg.workers or mp.cpu_count()
    workers = max(1, min(workers, math.ceil((n - first) / 60)))
    cfg.out.parent.mkdir(parents=True, exist_ok=True)

    work = Path(tempfile.mkdtemp(prefix="songviz_"))
    try:
        bounds = [first + round(k * (n - first) / workers) for k in range(workers + 1)]
        segs = [work / f"seg{k:03d}.mp4" for k in range(workers)]
        print(f"Rendering with {workers} worker(s) ...")
        t1 = time.time()
        if workers == 1:
            fr = ClipFrames(cfg, feats)
            proc = ffmpeg.open_video_writer(segs[0], cfg.width, cfg.height, feats.fps, cfg.crf)
            for i in range(first, n):
                proc.stdin.write(fr.render(i).tobytes())
                if i % 10 == 0 or i == n - 1:
                    _progress(i + 1 - first, n - first, t1)
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("ffmpeg failed")
        else:
            counter = mp.Value("i", 0)
            procs = [mp.Process(target=_render_chunk,
                                args=(cfg, feats, bounds[k], bounds[k + 1], segs[k], counter))
                     for k in range(workers)]
            for p in procs:
                p.start()
            while any(p.is_alive() for p in procs):
                _progress(counter.value, n - first, t1)
                if any(p.exitcode not in (None, 0) for p in procs):
                    for p in procs:
                        p.terminate()
                    raise RuntimeError("a render worker failed (see traceback above)")
                time.sleep(0.5)
            if any(p.exitcode != 0 for p in procs):
                raise RuntimeError("a render worker failed (see traceback above)")
            _progress(n - first, n - first, t1)
        print()
        print("Muxing audio ...")
        ffmpeg.mux(segs, cfg.audio, cfg.out, work, (n - first) / feats.fps if first else cfg.preview,
                   start=first / feats.fps, loop_xfade=LOOP_XFADE if cfg.loop else 0.0)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print(f"Done: {cfg.out}  ({time.time() - t0:.0f}s)")
    return cfg.out
