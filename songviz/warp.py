"""Warp-test Shorts (1080x1920): a motion-aftereffect illusion timed to a drop.

    python -m songviz.warp song.wav photo.jpg --drop 64.52 --out short.mp4 [--stare 20] [--reel "Spotify name"]
                           [--payoff "it stopped on the drop"] [--brand "REDSHIFT · Duskglass"]

The viewer stares at the centre of a rotating spiral (a closing ring counts down); on the drop the spiral freezes
and the viewer's eyes keep it turning the other way (the motion aftereffect / waterfall illusion) for a few
seconds; then the track's artwork fades in with the payoff. A sibling of songviz.stare (the afterimage test).
No full stops anywhere (Shorts).
"""
from __future__ import annotations

import argparse
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .ffmpeg import ffmpeg_exe, open_video_writer
from .stare import W, H, FPS, text

HOLD, FADE, END = 5.0, 1.0, 3.0      # s: frozen spiral after the drop, freeze-to-artwork fade, artwork with the payoff
ARMS, TURN = 6, 0.55                 # spiral arms; turns per second (steady speed adapts the eye best)
DUSK = np.array([(70, 20, 140), (200, 40, 170), (255, 120, 60), (255, 200, 90)], np.float32)   # violet → magenta → amber


def _field():
    """Polar coordinates around the centre, plus the dusk colour by radius (computed once)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = xx - W / 2, yy - H / 2
    r = np.hypot(dx, dy) + 1
    th = np.arctan2(dy, dx)
    u = np.clip(r / (0.55 * H), 0, 1) * (len(DUSK) - 1)
    i = np.minimum(u.astype(int), len(DUSK) - 2); f = (u - i)[..., None]
    col = DUSK[i] * (1 - f) + DUSK[i + 1] * f
    return th, np.log(r), col, r


TH, LOGR, COL, R = _field()


def spiral(phase: float) -> Image.Image:
    """A log spiral rotated by `phase` (radians): bright dusk arms on black, a dark core so the dot stands out."""
    v = 0.5 + 0.5 * np.sin(ARMS * TH + 7.0 * LOGR - phase)
    band = np.clip((v - 0.35) * 3.0, 0, 1)[..., None]
    core = np.clip((R - 40) / 120, 0, 1)[..., None]
    return Image.fromarray((COL * band * core).astype(np.uint8))


def fit(img: Image.Image) -> Image.Image:
    """The whole artwork, full width, centred on black: square covers keep their lettering (no 9:16 crop)."""
    img = img.convert("RGB"); h = round(img.height * W / img.width)
    out = Image.new("RGB", (W, H)); out.paste(img.resize((W, h), Image.LANCZOS), (0, (H - h) // 2))
    return out


class Warp:
    def __init__(self, photo: Path, stare: float, hook: str, payoff: str, brand: str, reel: str = ""):
        self.badge = None
        if reel:
            import sys
            sys.path.insert(0, str(Path.home() / ".claude/skills/album-visuals/scripts"))
            from spotify_badge import badge
            self.badge = badge(reel, 56)
        self.real = fit(Image.open(photo))
        self.stare, self.hook, self.payoff, self.brand = stare, hook, payoff, brand
        self.length = stare + HOLD + FADE + END
        self.frozen = spiral(2 * math.pi * TURN * stare)                      # exactly where it stops on the drop

    def _dot(self, d):
        d.ellipse((W / 2 - 13, H / 2 - 13, W / 2 + 13, H / 2 + 13), fill=(230, 20, 30), outline=(10, 10, 16), width=3)

    def frame(self, i: int) -> Image.Image:
        t = i / FPS
        S = self.stare
        if t < S:                                                             # the stare: a steady turn
            img = spiral(2 * math.pi * TURN * t)
            d = ImageDraw.Draw(img)
            left = 1 - t / S
            d.arc((W / 2 - 70, H / 2 - 70, W / 2 + 70, H / 2 + 70), -90, -90 + 360 * left, fill=(255, 255, 255), width=5)
            self._dot(d)
            text(d, (W / 2, 0.14 * H), self.hook if t < S / 2 else "don't look away", 92)
            text(d, (W / 2, 0.14 * H + 110), f"{math.ceil(S - t)}", 64)
            return self._badge(img)
        if t < S + HOLD:                                                      # frozen: the eyes keep it turning
            img = self.frozen.copy()
            self._dot(ImageDraw.Draw(img))
            return img
        if t < S + HOLD + FADE:
            return Image.blend(self.frozen, self.real, (t - S - HOLD) / FADE)
        img = self.real.copy()
        d = ImageDraw.Draw(img)
        text(d, (W / 2, 0.14 * H), self.payoff, 96)
        text(d, (W / 2, 0.14 * H + 105), self.brand, 46, fill=(225, 225, 235))
        return self._badge(img)

    def _badge(self, img):
        if self.badge:
            img.paste(self.badge, ((W - self.badge.width) // 2, round(0.775 * H)), self.badge)
        return img


def render(audio: Path, photo: Path, drop: float, out: Path, stare: float = 20.0, hook: str = "stare at the center",
           payoff: str = "it stopped on the drop", brand: str = "", reel: str = "") -> Path:
    s = Warp(photo, stare, hook, payoff, brand, reel)
    n = round(s.length * FPS)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="songviz_warp_") as tmp:
        video = Path(tmp) / "v.mp4"
        p = open_video_writer(video, W, H, FPS)
        for i in range(n):
            p.stdin.write(s.frame(i).tobytes())
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("ffmpeg failed while encoding")
        L = n / FPS
        subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(video),
                        "-ss", f"{max(0.0, drop - stare):.3f}", "-t", f"{L:.3f}", "-i", str(audio),
                        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-ar", "48000",
                        "-af", f"afade=t=in:d=0.05,afade=t=out:st={L - 0.4:.3f}:d=0.4",
                        "-shortest", "-movflags", "+faststart", str(out)], check=True, stdin=subprocess.DEVNULL)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="songviz.warp", description=__doc__.splitlines()[0])
    ap.add_argument("audio", type=Path)
    ap.add_argument("photo", type=Path)
    ap.add_argument("--drop", type=float, required=True, help="the drop, in seconds into the song: the freeze lands on it")
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--stare", type=float, default=20.0, help="seconds of staring before the drop (default 20)")
    ap.add_argument("--hook", default="stare at the center")
    ap.add_argument("--payoff", default="it stopped on the drop")
    ap.add_argument("--brand", default="")
    ap.add_argument("--reel", default="", metavar="NAME", help="Spotify badge with NAME")
    a = ap.parse_args(argv)
    if a.drop < a.stare:
        ap.error(f"--drop must be at least --stare ({a.stare:g} s) into the song")
    print(render(a.audio, a.photo, a.drop, a.out, a.stare, a.hook, a.payoff, a.brand, a.reel))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
