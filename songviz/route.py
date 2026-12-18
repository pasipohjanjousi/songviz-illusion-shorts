"""Choose-your-route Shorts (1080x1920): an interactive pick timed to a drop.

    python -m songviz.route song.wav A.jpg B.jpg --drop 34.0 --answer B -o short.mp4
                            [--a-label "the rings"] [--b-label "the black hole"] [--payoff "no way back"]
                            [--brand "Space Velocity · North Arrow"] [--reel Pohjakosketus]

Two routes fill the top and bottom half; the viewer has --pick seconds (a countdown) to choose A or B while the
build plays; on the drop the chosen route flashes and takes the whole screen, with the payoff. Comment prompt
built in ("comment A or B"). No full stops anywhere (Shorts). --reel NAME: Spotify badge with NAME.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance

from .ffmpeg import ffmpeg_exe, open_video_writer
from .stare import text, vertical

W, H, FPS = 1080, 1920, 30
WIPE, END = 0.45, 4.5            # s: the chosen half growing to full screen, the answer held with the payoff


def half(img: Image.Image) -> Image.Image:
    """Centre crop to 1080x960 (one route)."""
    img = img.convert("RGB")
    s = max(W / img.width, (H / 2) / img.height)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    x0, y0 = (img.width - W) // 2, (img.height - H // 2) // 2
    return img.crop((x0, y0, x0 + W, y0 + H // 2))


class Route:
    def __init__(self, a: Path, b: Path, answer: str, pick: float, labels, payoff: str, brand: str, reel: str = ""):
        self.a, self.b = half(Image.open(a)), half(Image.open(b))
        self.win = vertical(Image.open(b if answer == "B" else a))
        self.answer, self.pick, self.labels, self.payoff, self.brand = answer, pick, labels, payoff, brand
        self.length = pick + WIPE + END
        self.badge = None
        if reel:
            sys.path.insert(0, str(Path.home() / ".claude/skills/album-visuals/scripts"))
            from spotify_badge import badge
            self.badge = badge(reel, 56)

    def _badge(self, img):
        if self.badge:
            img.paste(self.badge, ((W - self.badge.width) // 2, round(0.775 * H)), self.badge)
        return img

    def frame(self, i: int) -> Image.Image:
        t, P = i / FPS, self.pick
        if t < P:                                                                 # the choice
            img = Image.new("RGB", (W, H))
            beat = 0.5 + 0.5 * math.cos(t * math.pi * 2)                          # the halves breathe, alternately
            for k, (im, y) in enumerate(((self.a, 0), (self.b, H // 2))):
                lift = 1.0 + 0.12 * (beat if k == 0 else 1 - beat)
                img.paste(ImageEnhance.Brightness(im).enhance(0.8 * lift), (0, y))
            d = ImageDraw.Draw(img)
            d.rectangle((0, H // 2 - 4, W, H // 2 + 4), fill=(10, 10, 16))
            text(d, (W / 2, 0.25 * H), "A", 200)
            text(d, (W / 2, 0.25 * H + 150), self.labels[0], 56)
            text(d, (W / 2, 0.64 * H), "B", 200)                                     # clear of the badge
            text(d, (W / 2, 0.64 * H + 150), self.labels[1], 56)
            msg = "choose your route"
            text(d, (W / 2, H / 2 - 70), msg, 84)
            text(d, (W / 2, H / 2 + 50), f"{math.ceil(P - t)}", 64)
            return self._badge(img)
        x = min(1.0, (t - P) / WIPE)                                              # the chosen route takes the screen
        e = 1 - (1 - x) ** 3
        if x < 1:
            img = Image.new("RGB", (W, H))
            loser, winner = (self.a, self.b) if self.answer == "B" else (self.b, self.a)
            img.paste(ImageEnhance.Brightness(loser).enhance(1 - e), (0, 0 if self.answer == "B" else H // 2))
            h = round(H / 2 + e * H / 2)
            grown = self.win.resize((W, H)).crop((0, (H - h) // 2, W, (H - h) // 2 + h))
            img.paste(grown, (0, H - h if self.answer == "B" else 0))
            return Image.blend(img, Image.new("RGB", (W, H), (255, 255, 255)), 0.6 * (1 - x))  # flash on the drop
        img = self.win.copy()
        d = ImageDraw.Draw(img)
        text(d, (W / 2, 0.14 * H), f"route {self.answer}", 104)
        text(d, (W / 2, 0.14 * H + 115), self.payoff, 64)
        text(d, (W / 2, 0.14 * H + 200), self.brand, 46, fill=(225, 225, 235))
        return self._badge(img)


def render(audio: Path, a: Path, b: Path, drop: float, out: Path, answer: str = "B", pick: float = 10.0,
           labels=("", ""), payoff: str = "", brand: str = "", reel: str = "") -> Path:
    r = Route(a, b, answer, pick, labels, payoff, brand, reel)
    n = round(r.length * FPS)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="songviz_route_") as tmp:
        video = Path(tmp) / "v.mp4"
        p = open_video_writer(video, W, H, FPS)
        for i in range(n):
            p.stdin.write(r.frame(i).tobytes())
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("ffmpeg failed while encoding")
        L = n / FPS
        subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(video),
                        "-ss", f"{max(0.0, drop - pick):.3f}", "-t", f"{L:.3f}", "-i", str(audio),
                        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-ar", "48000",
                        "-af", f"afade=t=in:d=0.05,afade=t=out:st={L - 0.4:.3f}:d=0.4",
                        "-shortest", "-movflags", "+faststart", str(out)], check=True, stdin=subprocess.DEVNULL)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="songviz.route", description=__doc__.splitlines()[0])
    ap.add_argument("audio", type=Path)
    ap.add_argument("a", type=Path, help="route A picture (top)")
    ap.add_argument("b", type=Path, help="route B picture (bottom)")
    ap.add_argument("--drop", type=float, required=True, help="the drop, in seconds into the song: the reveal lands on it")
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--answer", choices=["A", "B"], default="B")
    ap.add_argument("--pick", type=float, default=10.0, help="seconds to choose before the drop (default 10)")
    ap.add_argument("--a-label", default="")
    ap.add_argument("--b-label", default="")
    ap.add_argument("--payoff", default="")
    ap.add_argument("--brand", default="")
    ap.add_argument("--reel", default="", metavar="NAME", help="Spotify badge with NAME")
    a = ap.parse_args(argv)
    if a.drop < a.pick:
        ap.error(f"--drop must be at least --pick ({a.pick:g} s) into the song")
    print(render(a.audio, a.a, a.b, a.drop, a.out, a.answer, a.pick, (a.a_label, a.b_label), a.payoff, a.brand, a.reel))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
