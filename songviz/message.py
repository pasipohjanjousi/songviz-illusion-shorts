"""Hidden-message Shorts (1080x1920): a word that exists only in motion, revealed on a drop.

    python -m songviz.message song.wav art.jpg --word ALIVE --drop 41.3 --out short.mp4 [--watch 12] [--reel NAME]
                              [--brand "ALIVE · Duskglass"]

The screen is static. Before the drop the whole field drifts one way; on the drop the dots inside the word's letters
start drifting the other way, so the word is plain to see while it plays, yet every single frame is uniform noise:
pause it and the word is gone (a motion-defined form). Then the artwork. A sibling of songviz.stare / warp / whichway.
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
from .stare import W, H, FPS, text, load_font
from .warp import fit

SHOW, PAUSE, FADE, END = 4.0, 5.0, 1.0, 3.0   # s: the word, the word + "now pause it", fade, artwork with the payoff
K = 8                                         # noise block in px: big enough to survive YouTube's re-encode
GW, GH = W // K, H // K
DARK, LIGHT = np.array((8, 9, 18), np.uint8), np.array((118, 130, 152), np.uint8)   # dim static: TRANSMISSION is mostly dark
rng = np.random.default_rng(1)
NOISE = rng.random((GH, GW)) < 0.5            # one field: background and letters are the same dots, only moving apart


def word_mask(word: str) -> np.ndarray:
    """The word (wrapped to two lines when long) as a block-grid mask, filling about 85 % of the width."""
    lines = word.split(" ", 1) if len(word) > 8 else [word]
    size = 400
    while True:
        f = load_font(size); d = ImageDraw.Draw(Image.new("L", (1, 1)))
        if max(d.textlength(l, font=f) for l in lines) <= 0.85 * W or size < 60:
            break
        size -= 10
    m = Image.new("L", (W, H)); d = ImageDraw.Draw(m)
    for k, l in enumerate(lines):
        d.text((W / 2, H / 2 + (k - (len(lines) - 1) / 2) * size * 1.05), l, font=f, fill=255, anchor="mm")
    return np.asarray(m.resize((GW, GH), Image.BOX)) > 127


def field(step: int, mask: np.ndarray | None) -> Image.Image:
    """Static at frame `step`: the background drifts down one block per frame; inside `mask` the dots drift up."""
    g = np.roll(NOISE, step, 0)
    if mask is not None:
        g = np.where(mask, np.roll(NOISE, -step, 0), g)
    rgb = np.where(g[..., None], LIGHT, DARK).astype(np.uint8)
    return Image.fromarray(rgb.repeat(K, 0).repeat(K, 1))


class Message:
    def __init__(self, art: Path, word: str, watch: float, brand: str, reel: str = ""):
        self.badge = None
        if reel:
            import sys
            sys.path.insert(0, str(Path.home() / ".claude/skills/album-visuals/scripts"))
            from spotify_badge import badge
            self.badge = badge(reel, 56)
        self.real = fit(Image.open(art))
        self.mask, self.watch, self.brand = word_mask(word), watch, brand
        self.length = watch + SHOW + PAUSE + FADE + END

    def frame(self, i: int) -> Image.Image:
        t = i / FPS; S = self.watch
        if t < S:                                                            # incoming: plain drifting static
            img = field(i, None); self._band(img, 0.09, 0.235); d = ImageDraw.Draw(img)
            text(d, (W / 2, 0.14 * H), "a message is coming in" if t < S * 0.6 else "don't pause", 88)
            text(d, (W / 2, 0.14 * H + 110), f"{math.ceil(S - t)}", 64)
            return self._badge(img)
        if t < S + SHOW + PAUSE:                                             # the word, only in motion
            img = field(i, self.mask)
            if t >= S + SHOW:
                self._band(img, 0.09, 0.19)
                text(ImageDraw.Draw(img), (W / 2, 0.14 * H), "now pause it", 96)
            return self._badge(img)
        last = field(round((S + SHOW + PAUSE) * FPS), self.mask)
        if t < S + SHOW + PAUSE + FADE:
            return Image.blend(last, self.real, (t - S - SHOW - PAUSE) / FADE)
        img = self.real.copy(); d = ImageDraw.Draw(img)
        text(d, (W / 2, 0.12 * H), "it only exists while it moves", 76)
        text(d, (W / 2, 0.12 * H + 100), self.brand, 46, fill=(225, 225, 235))
        return self._badge(img)

    def _band(self, img, y0, y1):
        """A dark strip so text stays readable over the static."""
        img.paste((6, 7, 14), (0, round(y0 * H), W, round(y1 * H)))

    def _badge(self, img):
        if self.badge:
            self._band(img, 0.765, 0.81)
            img.paste(self.badge, ((W - self.badge.width) // 2, round(0.775 * H)), self.badge)
        return img


def render(audio: Path, art: Path, word: str, drop: float, out: Path, watch: float = 12.0, brand: str = "",
           reel: str = "") -> Path:
    s = Message(art, word, watch, brand, reel)
    n = round(s.length * FPS)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="songviz_message_") as tmp:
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
    ap = argparse.ArgumentParser(prog="songviz.message", description=__doc__.splitlines()[0])
    ap.add_argument("audio", type=Path)
    ap.add_argument("art", type=Path)
    ap.add_argument("--word", required=True)
    ap.add_argument("--drop", type=float, required=True, help="the drop, in seconds into the song: the word appears on it")
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--watch", type=float, default=12.0)
    ap.add_argument("--brand", default="")
    ap.add_argument("--reel", default="", metavar="NAME", help="Spotify badge with NAME")
    a = ap.parse_args(argv)
    if a.drop < a.watch:
        ap.error(f"--drop must be at least --watch ({a.watch:g} s) into the song")
    print(render(a.audio, a.art, a.word, a.drop, a.out, a.watch, a.brand, a.reel))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
