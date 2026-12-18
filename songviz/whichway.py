"""Which-way Shorts (1080x1920): a bistable rotation illusion timed to a drop.

    python -m songviz.whichway song.wav art.jpg --drop 48.2 --out short.mp4 [--watch 12] [--reel "Spotify name"]
                               [--brand "BEYOND · Duskglass"]

A planet of dots turns in plain projection: every dot the same size and colour, so nothing says which side is in
front, and the brain picks a direction (often flipping while you watch; the kinetic depth effect). On the drop the
front dots light up and the planet turns one way; then the light swaps to the other side and the same motion turns
the other way: it was both. Then the track's artwork. A sibling of songviz.stare and songviz.warp. No full stops.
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
from .warp import fit

CUE, FADE, END = 3.0, 1.0, 3.0       # s: each lit side after the drop, fade to the artwork, artwork with the payoff
N, TURN, RAD = 700, 0.22, 380        # dots, turns per second, planet radius in px
DOT = (120, 200, 255)                # one colour for every dot during the watch (Duskglass cyan)
FRONT, BACK = np.array((255, 170, 70), np.float32), np.array((40, 50, 90), np.float32)


def _sphere(n=N):
    """Evenly spread points on a unit sphere (Fibonacci lattice)."""
    k = np.arange(n) + 0.5
    y = 1 - 2 * k / n; r = np.sqrt(1 - y * y); a = math.pi * (3 - math.sqrt(5)) * k
    return np.stack([r * np.cos(a), y, r * np.sin(a)], 1)


P = _sphere()


def planet(angle: float, cue: int = 0) -> Image.Image:
    """The planet turned by `angle` about the vertical axis. cue 0: no depth (ambiguous); +1: the z>0 side is lit and
    drawn on top; -1: the z<0 side is lit and drawn on top (the same motion now reads the other way)."""
    c, s = math.cos(angle), math.sin(angle)
    x = P[:, 0] * c + P[:, 2] * s; z = -P[:, 0] * s + P[:, 2] * c; y = P[:, 1]
    img = Image.new("RGB", (W, H), (6, 6, 14)); d = ImageDraw.Draw(img)
    order = np.argsort(cue * z) if cue else range(N)
    for i in order:
        px, py = W / 2 + RAD * x[i], H / 2 - RAD * y[i]
        if cue:
            f = (cue * z[i] + 1) / 2                                     # 0 = the far side, 1 = the near side
            col = tuple(int(v) for v in BACK + (FRONT - BACK) * f); r = 4 + 4 * f
        else:
            col, r = DOT, 6
        d.ellipse((px - r, py - r, px + r, py + r), fill=col)
    return img


class WhichWay:
    def __init__(self, art: Path, watch: float, brand: str, reel: str = ""):
        self.badge = None
        if reel:
            import sys
            sys.path.insert(0, str(Path.home() / ".claude/skills/album-visuals/scripts"))
            from spotify_badge import badge
            self.badge = badge(reel, 56)
        self.real = fit(Image.open(art))
        self.watch, self.brand = watch, brand
        self.length = watch + 2 * CUE + FADE + END

    def frame(self, i: int) -> Image.Image:
        t = i / FPS; S = self.watch; ang = 2 * math.pi * TURN * t
        if t < S:                                                            # the question: no depth, either way
            img = planet(ang); d = ImageDraw.Draw(img)
            text(d, (W / 2, 0.14 * H), "which way is it spinning" if t < S * 0.6 else "left or right", 92)
            text(d, (W / 2, 0.14 * H + 110), f"{math.ceil(S - t)}", 64)
            return self._badge(img)
        if t < S + 2 * CUE:                                                  # the drop: light one side, then the other
            first = t < S + CUE
            img = planet(ang, 1 if first else -1); d = ImageDraw.Draw(img)
            text(d, (W / 2, 0.14 * H), "spinning right  →" if first else "←  spinning left", 92)   # z>0 in front moves right
            text(d, (W / 2, 0.86 * H), "same dots, same motion", 52, fill=(225, 225, 235))
            return self._badge(img)
        last = planet(2 * math.pi * TURN * (S + 2 * CUE), -1)
        if t < S + 2 * CUE + FADE:
            return Image.blend(last, self.real, (t - S - 2 * CUE) / FADE)
        img = self.real.copy(); d = ImageDraw.Draw(img)
        text(d, (W / 2, 0.14 * H), "it was both", 96)
        text(d, (W / 2, 0.14 * H + 105), self.brand, 46, fill=(225, 225, 235))
        return self._badge(img)

    def _badge(self, img):
        if self.badge:
            img.paste(self.badge, ((W - self.badge.width) // 2, round(0.775 * H)), self.badge)
        return img


def render(audio: Path, art: Path, drop: float, out: Path, watch: float = 12.0, brand: str = "", reel: str = "") -> Path:
    s = WhichWay(art, watch, brand, reel)
    n = round(s.length * FPS)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="songviz_whichway_") as tmp:
        video = Path(tmp) / "v.mp4"
        p = open_video_writer(video, W, H, FPS)
        for i in range(n):
            p.stdin.write(s.frame(i).tobytes())
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("ffmpeg failed while encoding")
        L = n / FPS
        subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(video),
                        "-ss", f"{max(0.0, drop - watch):.3f}", "-t", f"{L:.3f}", "-i", str(audio),
                        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-ar", "48000",
                        "-af", f"afade=t=in:d=0.05,afade=t=out:st={L - 0.4:.3f}:d=0.4",
                        "-shortest", "-movflags", "+faststart", str(out)], check=True, stdin=subprocess.DEVNULL)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="songviz.whichway", description=__doc__.splitlines()[0])
    ap.add_argument("audio", type=Path)
    ap.add_argument("art", type=Path)
    ap.add_argument("--drop", type=float, required=True, help="the drop, in seconds into the song: the reveal lands on it")
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--watch", type=float, default=12.0, help="seconds of the ambiguous planet before the drop (default 12)")
    ap.add_argument("--brand", default="")
    ap.add_argument("--reel", default="", metavar="NAME", help="Spotify badge with NAME")
    a = ap.parse_args(argv)
    if a.drop < a.watch:
        ap.error(f"--drop must be at least --watch ({a.watch:g} s) into the song")
    print(render(a.audio, a.art, a.drop, a.out, a.watch, a.brand, a.reel))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
