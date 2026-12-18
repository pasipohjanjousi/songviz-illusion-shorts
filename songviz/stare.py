"""Stare-test Shorts (1080x1920): an afterimage illusion timed to a drop.

    python -m songviz.stare song.wav photo.jpg --drop 114.3 --out short.mp4 [--payoff "almost there"]
                            [--develop 0.22,0.26,0.74,0.65] [--dot 0.48,0.45] [--hook "stare at the dot"]
                            [--reel "Spotify name"]   (Instagram: end text raised, Spotify badge)

The viewer stares at a dot on the picture for --stare seconds (a ring closes around the dot); on the drop the
screen cuts to plain grey and their eyes paint the picture back in its opposite colours (the afterimage); then
the answer fades in and the payoff text lands. Default: the picture is shown as a colour negative and the
answer is the real photo. --develop BOX: the photo is shown as is and the answer inverts only BOX (fractions of
the image: a film negative in the photo gets "developed"). No full stops anywhere (Shorts).
"""
from __future__ import annotations

import argparse
import math
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageOps

from .ffmpeg import ffmpeg_exe, open_video_writer
from .layers.text import load_font

W, H, FPS = 1080, 1920, 30
GREY = (200, 200, 200)            # light grey: the afterimage shows best on a light, even field
HOLD, FADE, END = 3.5, 1.0, 2.5   # s: grey hold after the drop, grey-to-answer fade, answer with the payoff


def vertical(img: Image.Image, cx: float = 0.5) -> Image.Image:
    """Crop to 9:16 around horizontal centre `cx` (fraction) and scale to the Short's size."""
    img = img.convert("RGB")
    w = min(img.width, round(img.height * W / H))
    x0 = min(max(0, round(cx * img.width - w / 2)), img.width - w)
    return img.crop((x0, 0, x0 + w, img.height)).resize((W, H), Image.LANCZOS)


def negative(img: Image.Image) -> Image.Image:
    """Colour negative, pushed a little: a saturated, contrasty negative leaves a stronger afterimage."""
    return ImageEnhance.Contrast(ImageEnhance.Color(ImageOps.invert(img)).enhance(1.4)).enhance(1.15)


def develop(img: Image.Image, box) -> Image.Image:
    out = img.copy()
    x0, y0, x1, y1 = (round(v * s) for v, s in zip(box, (img.width, img.height, img.width, img.height)))
    out.paste(ImageOps.invert(img.crop((x0, y0, x1, y1))), (x0, y0))
    return out


def text(d, xy, s: str, size: int, fill=(255, 255, 255)):
    d.text(xy, s.replace(".", ""), font=load_font(size), fill=fill, anchor="mm",
           stroke_width=max(3, size // 12), stroke_fill=(10, 10, 16))


class Stare:
    def __init__(self, photo: Path, stare: float, hook: str, payoff: str, brand: str, box=None, dot=(0.5, 0.5),
                 reel: str = ""):
        src = Image.open(photo)
        self.badge = None
        if reel:  # Instagram Reel: the Spotify badge (album-visuals skill script), the end text clear of the caption area
            import sys
            sys.path.insert(0, str(Path.home() / ".claude/skills/album-visuals/scripts"))
            from spotify_badge import badge
            self.badge = badge(reel, 56)
        self.end_y = 0.14 if reel else 0.80       # reel: the payoff takes the hook's place at the top
        # Keep the dot's spot in frame: centre the vertical crop on it.
        cx = dot[0]
        self.real = vertical(develop(src, box) if box else src, cx)
        self.look = vertical(src, cx) if box else negative(vertical(src, cx))
        w = min(src.width, round(src.height * W / H))
        x0 = min(max(0, round(cx * src.width - w / 2)), src.width - w)
        self.dot = ((dot[0] * src.width - x0) / w * W, dot[1] * H)
        self.stare, self.hook, self.payoff, self.brand = stare, hook, payoff, brand
        self.length = stare + HOLD + FADE + END
        self.grey = Image.new("RGB", (W, H), GREY)

    def _dot(self, d):
        x, y = self.dot
        d.ellipse((x - 13, y - 13, x + 13, y + 13), fill=(230, 20, 30), outline=(10, 10, 16), width=3)

    def frame(self, i: int) -> Image.Image:
        t = i / FPS
        S = self.stare
        if t < S:                                                                 # the stare
            img = self.look.copy()
            d = ImageDraw.Draw(img)
            x, y = self.dot
            left = 1 - t / S                                                      # ring closing like a timer
            if left > 0:
                d.arc((x - 70, y - 70, x + 70, y + 70), -90, -90 + 360 * left, fill=(255, 255, 255), width=5)
            self._dot(d)
            text(d, (W / 2, 0.14 * H), self.hook if t < S / 2 else "don't blink", 92)
            text(d, (W / 2, 0.14 * H + 110), f"{math.ceil(S - t)}", 64)
            return self._badge(img)
        if t < S + HOLD:                                                          # the afterimage: grey stays clean
            img = self.grey.copy()
            self._dot(ImageDraw.Draw(img))
            return img
        if t < S + HOLD + FADE:                                                   # the answer
            return Image.blend(self.grey, self.real, (t - S - HOLD) / FADE)
        img = self.real.copy()
        d = ImageDraw.Draw(img)
        text(d, (W / 2, self.end_y * H), self.payoff, 104)
        text(d, (W / 2, self.end_y * H + (105 if self.badge else 120)), self.brand, 46, fill=(225, 225, 235))
        return self._badge(img)

    def _badge(self, img):
        if self.badge:
            img.paste(self.badge, ((W - self.badge.width) // 2, round(0.775 * H)), self.badge)
        return img


def render(audio: Path, photo: Path, drop: float, out: Path, stare: float = 15.0, hook: str = "stare at the dot",
           payoff: str = "", brand: str = "", box=None, dot=(0.5, 0.5), reel: str = "") -> Path:
    s = Stare(photo, stare, hook, payoff, brand, box, dot, reel)
    n = round(s.length * FPS)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="songviz_stare_") as tmp:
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


def _pair(s: str, n: int):
    v = tuple(float(x) for x in s.split(","))
    if len(v) != n:
        raise argparse.ArgumentTypeError(f"needs {n} comma-separated numbers")
    return v


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="songviz.stare", description=__doc__.splitlines()[0])
    ap.add_argument("audio", type=Path)
    ap.add_argument("photo", type=Path)
    ap.add_argument("--drop", type=float, required=True, help="the drop, in seconds into the song: the cut to grey lands on it")
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--stare", type=float, default=15.0, help="seconds of staring before the drop (default 15)")
    ap.add_argument("--hook", default="stare at the dot")
    ap.add_argument("--payoff", default="", help="big text over the answer, e.g. 'almost there'")
    ap.add_argument("--brand", default="", help="small line under the payoff, e.g. 'Afterimage · Duskglass'")
    ap.add_argument("--develop", type=lambda s: _pair(s, 4), metavar="X0,Y0,X1,Y1",
                    help="show the photo as is and invert only this box in the answer (fractions)")
    ap.add_argument("--dot", type=lambda s: _pair(s, 2), default=(0.5, 0.5), metavar="X,Y",
                    help="dot position as fractions of the photo (default centre)")
    ap.add_argument("--reel", default="", metavar="NAME", help="Instagram Reel: Spotify badge with NAME, end text raised")
    a = ap.parse_args(argv)
    if a.drop < a.stare:
        ap.error(f"--drop must be at least --stare ({a.stare:g} s) into the song")
    print(render(a.audio, a.photo, a.drop, a.out, a.stare, a.hook, a.payoff, a.brand, a.develop, a.dot, a.reel))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
