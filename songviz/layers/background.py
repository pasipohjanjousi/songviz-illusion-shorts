from __future__ import annotations

import atexit
import math
import re
import subprocess

import numpy as np
from ..palette import open_art
from PIL import Image, ImageFilter, ImageOps

from ..ffmpeg import ffmpeg_exe


def vignette(w: int, h: int, strength: float = 0.55) -> np.ndarray:
    y, x = np.ogrid[-1:1:h * 1j, -1:1:w * 1j]
    r = np.sqrt((x * 0.9) ** 2 + y ** 2)
    return (1 - strength * np.clip(r - 0.35, 0, None) ** 1.5).clip(0, 1).astype(np.float32)[..., None]


def radial_glow(w, h, cx, cy, radius, color, intensity) -> np.ndarray:
    y, x = np.ogrid[0:h, 0:w]
    d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / radius
    g = np.exp(-(d ** 2) * 2.2)[..., None]
    return g * np.asarray(color, np.float32) * intensity


VIDEO_EXT = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".gif")


def is_video(path) -> bool:
    return str(path).lower().endswith(VIDEO_EXT)


class VideoFrames:
    """Frame i of a video looped forever, cover-fit to WxH at the render fps.

    Reads sequentially from one ffmpeg process; a jump (new render chunk) restarts it at
    the right spot, so parallel chunks each get their own reader.
    """

    def __init__(self, path, W, H, fps, blur):
        self.path, self.W, self.H, self.fps = str(path), W, H, fps
        vf = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps={fps}"
        if blur > 0:
            vf += f",gblur=sigma={blur:.2f}"
        self.vf = vf
        self.duration = self._probe_duration()
        self.proc, self.next_i = None, None

    def _probe_duration(self) -> float:
        err = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", self.path],
                             capture_output=True, text=True).stderr
        m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
        if not m:
            raise RuntimeError(f"can't read video background {self.path}")
        return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])

    def _open(self, j):
        """Start reading at clip frame j. Output-side -ss is frame-accurate (input-side seeking landed a few frames
        off: a visible jump at render-chunk starts); no -stream_loop (its wrap dropped/repeated a frame): the reader
        reopens at frame 0 after exactly n_frames instead, so a seamless clip loops seamlessly. The wrap is counted,
        never taken from EOF: read from frame 0, the fps filter appends a copy of the last frame (a repeat + skip)."""
        if self.proc:
            self.proc.kill()
        n_frames = self.n_frames()
        cmd = [ffmpeg_exe(), "-loglevel", "error", "-i", self.path, "-ss", f"{j / self.fps:.4f}",
               "-an", "-vf", self.vf, "-frames:v", str(n_frames - j), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
        atexit.register(self.proc.kill)
        self.next_i = j

    def n_frames(self) -> int:
        return max(1, int(round(self.duration * self.fps)))

    def frame(self, i) -> np.ndarray:
        n_frames = self.n_frames()
        j = i % n_frames                                                  # the clip loops on its frame count
        if self.next_i != j:
            self._open(j)
        n = self.W * self.H * 3
        buf = self.proc.stdout.read(n)
        if len(buf) != n:                                                 # clip shorter than its duration says: wrap early
            self._open(0)
            buf = self.proc.stdout.read(n)
            if len(buf) != n:
                raise RuntimeError(f"video background {self.path} ended unexpectedly")
            j = 0
        self.next_i = j + 1 if j + 1 < n_frames else None                 # last frame: reopen at 0 next time
        return np.frombuffer(buf, np.uint8).reshape(self.H, self.W, 3)


class Background:
    """User image (cover-fit, blurred, dimmed) or an animated gradient; zooms on every kick."""

    def __init__(self, ctx):
        self.ctx = ctx
        cfg, W, H = ctx.cfg, ctx.W, ctx.H
        vig = vignette(W, H)
        rng = np.random.default_rng(3)
        dither = rng.uniform(-2, 2, (H, W, 1)).astype(np.float32)  # avoids gradient banding in H.264

        self.video = None
        if cfg.bg and is_video(cfg.bg):
            # Looping video: frames are read from ffmpeg on demand; blur is done by ffmpeg,
            # dim + vignette per frame here.
            self.video = VideoFrames(cfg.bg, W, H, ctx.fps, cfg.bg_blur * ctx.s)
            self.gain = (vig * cfg.bg_dim).astype(np.float32)
            self.frames = [None]
        elif cfg.bg:
            img = ImageOps.fit(open_art(cfg.bg), (W, H), Image.LANCZOS)
            if cfg.bg_blur > 0:
                img = img.filter(ImageFilter.GaussianBlur(cfg.bg_blur * ctx.s))
            a = np.asarray(img, np.float32) * cfg.bg_dim * vig + dither
            self.frames = [Image.fromarray(a.clip(0, 255).astype(np.uint8))]
        else:
            base = np.array([7, 6, 18], np.float32)
            pal = ctx.palette.colors
            c1, c2 = pal[0], pal[-1]
            a = base + radial_glow(W, H, 0.18 * W, 0.2 * H, 0.75 * W, c1, 0.22) \
                     + radial_glow(W, H, 0.85 * W, 0.85 * H, 0.7 * W, c2, 0.16)
            b = base + radial_glow(W, H, 0.82 * W, 0.18 * H, 0.75 * W, c2, 0.22) \
                     + radial_glow(W, H, 0.15 * W, 0.85 * H, 0.7 * W, c1, 0.16)
            self.frames = [Image.fromarray((x * vig + dither).clip(0, 255).astype(np.uint8)) for x in (a, b)]

    def render(self, i: int) -> Image.Image:
        ctx = self.ctx
        t = i / ctx.fps
        if self.video:
            a = self.video.frame(i).astype(np.float32) * self.gain
            im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
        elif len(self.frames) == 1:
            im = self.frames[0]
        else:
            im = Image.blend(self.frames[0], self.frames[1], 0.5 + 0.5 * math.sin(2 * math.pi * t / 16))

        # Slow "Ken Burns" drift + punch-in on kicks.
        zoom = 1.03 + 0.015 * math.sin(2 * math.pi * t / 30) + ctx.cfg.beat_zoom * float(ctx.f.beat[i])
        cw, ch = ctx.W / zoom, ctx.H / zoom
        cx = ctx.W / 2 + 0.01 * ctx.W * math.sin(2 * math.pi * t / 40)
        cy = ctx.H / 2 + 0.008 * ctx.H * math.cos(2 * math.pi * t / 50)
        # Drift can exceed the zoom margin; keep the crop box inside the image.
        cx = min(max(cx, cw / 2), ctx.W - cw / 2)
        cy = min(max(cy, ch / 2), ctx.H - ch / 2)
        box = (cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2)
        return im.resize((ctx.W, ctx.H), Image.BILINEAR, box=box)
