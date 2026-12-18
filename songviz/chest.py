"""Pick-a-chest Shorts (1080x1920): three chests, one hides the dragon, the drop opens them.

    python -m songviz.chest song.wav background.jpg dragon.jpg --drop 122.5 --answer 3 -o short.mp4
                            [--hook "one chest has the dragon"] [--payoff "it was waiting"]
                            [--brand "The Dragon Coin · North Arrow"] [--reel Pohjakosketus]

The viewer has --pick seconds (a countdown) to pick chest 1, 2 or 3 while the build plays; on the drop all three
lids fly open: two spill gold, the --answer chest lets the dragon out and it takes the whole screen. Chests are
gold line art (the Dragon Coin motion look) over the darkened, blurred background. No full stops (Shorts).
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from .ffmpeg import ffmpeg_exe, open_video_writer
from .stare import text, vertical

W, H, FPS = 1080, 1920, 30
OPEN, GROW, END = 0.6, 0.7, 4.0          # s: lids opening + gold, the dragon filling the screen, the answer held
GOLD, PURPLE = (255, 200, 80), (190, 90, 255)
XS, CY, CW, CH = (0.2, 0.5, 0.8), 0.56, 0.24, 0.13   # chest centres (x shares), centre y, width and body height


def ease(x):
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


class Chest:
    def __init__(self, bg: Path, dragon: Path, answer: int, pick: float, hook: str, payoff: str, brand: str, reel: str = ""):
        self.bg = ImageEnhance.Brightness(vertical(Image.open(bg)).filter(ImageFilter.GaussianBlur(14))).enhance(0.35)
        d = Image.open(dragon).convert("RGB")
        h = round(d.height * 0.78)                                                 # the creature, above the cover's lettering
        w = round(h * W / H)
        x0 = (d.width - w) // 2
        self.dragon = d.crop((x0, 0, x0 + w, h)).resize((W, H), Image.LANCZOS)
        self.answer, self.pick, self.hook, self.payoff, self.brand = answer, pick, hook, payoff, brand
        self.length = pick + OPEN + GROW + END
        rng = np.random.default_rng(7)
        self.coins = rng.uniform(-1, 1, (3, 26)), rng.uniform(0.6, 1.0, (3, 26))   # spray angle and speed per chest
        self.badge = None
        if reel:
            sys.path.insert(0, str(Path.home() / ".claude/skills/album-visuals/scripts"))
            from spotify_badge import badge
            self.badge = badge(reel, 56)

    def _badge(self, img):
        if self.badge:
            img.paste(self.badge, ((W - self.badge.width) // 2, round(0.775 * H)), self.badge)
        return img

    def _chest(self, d, k, lid, glow, t):
        """Chest k in gold line art; lid 0 = shut, 1 = flung open; glow = light inside (gold or dragon purple)."""
        cx, w, h = XS[k] * W, CW * W, CH * H
        x0, x1, y0, y1 = cx - w / 2, cx + w / 2, CY * H - h / 2, CY * H + h / 2
        bob = 6 * math.sin(t * math.tau * 1.2 + k * 2.1) if lid == 0 else 0          # the shut chests wobble
        y0, y1 = y0 + bob, y1 + bob
        d.rectangle((x0, y0, x1, y1), fill=(40, 22, 10, 235), outline=GOLD + (255,), width=6)
        for f in (0.33, 0.66):                                                    # iron bands
            d.line((x0 + w * f, y0, x0 + w * f, y1), fill=GOLD + (200,), width=4)
        d.rectangle((cx - 16, y0 + 12, cx + 16, y0 + 50), fill=GOLD + (255,))      # the lock
        lh = h * 0.45                                                              # the lid: shut on top, or swung up and back
        top = y0 - lh * (1 - lid) - lh * 0.9 * lid
        back = 30 * lid
        d.polygon([(x0, y0), (x1, y0), (x1 - back, top), (x0 + back, top)], fill=(55, 30, 12, 235), outline=GOLD + (255,))
        d.line((x0, y0, x1, y0), fill=GOLD + (255,), width=6)
        if lid > 0.2:                                                              # the open mouth glows
            col = PURPLE if k == self.answer - 1 else GOLD
            d.rectangle((x0 + 8, y0 + 4, x1 - 8, y0 + 4 + 34 * lid), fill=col + (255,))
        text(d, (cx, y1 + 90), str(k + 1), 110)

    def _glow(self, img, lid):
        """Soft light pouring out of the open chests: gold, or purple from the dragon's chest (a blurred layer)."""
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        g = ImageDraw.Draw(layer)
        for k in range(3):
            cx, y0, r = XS[k] * W, CY * H - CH * H / 2, CW * W * (0.5 + 0.5 * lid)
            col = PURPLE if k == self.answer - 1 else GOLD
            g.ellipse((cx - r * 0.55, y0 - r * 2.2, cx + r * 0.55, y0 + r * 0.1), fill=col + (round(230 * lid),))  # a column of light
        img.alpha_composite(layer.filter(ImageFilter.GaussianBlur(28)))

    def frame(self, i: int) -> Image.Image:
        t, P = i / FPS, self.pick
        img = self.bg.copy().convert("RGBA")
        d = ImageDraw.Draw(img, "RGBA")
        if t < P:                                                                 # the pick
            for k in range(3):
                self._chest(d, k, 0, False, t)
            text(d, (W / 2, 0.24 * H), self.hook, 84)
            text(d, (W / 2, 0.24 * H + 105), "pick one", 64)
            text(d, (W / 2, 0.24 * H + 190), f"{math.ceil(P - t)}", 64)
            return self._badge(img.convert("RGB"))
        x = (t - P) / OPEN
        if x < 1:                                                                 # lids fly open, gold sprays
            lid = ease(x / 0.5)
            self._glow(img, lid)
            for k in range(3):
                self._chest(d, k, lid, True, t)
                if k != self.answer - 1:
                    ang, sp = self.coins[0][k], self.coins[1][k]
                    for a, v in zip(ang, sp):
                        px = XS[k] * W + a * v * x * 0.18 * W
                        py = CY * H - CH * H / 2 - v * x * 0.35 * H + x * x * 0.3 * H
                        d.ellipse((px - 20, py - 20, px + 20, py + 20), fill=GOLD + (255,), outline=(120, 70, 10, 255), width=3)
            img = img.convert("RGB")
            return self._badge(Image.blend(img, Image.new("RGB", (W, H), (255, 255, 255)), 0.5 * max(0.0, 1 - x * 3)))  # flash on the drop
        g = (t - P - OPEN) / GROW
        if g < 1:                                                                 # the dragon fills the screen from its chest
            e = ease(g)
            s = 0.15 + 0.85 * e
            cx = XS[self.answer - 1] * W * (1 - e) + W / 2 * e
            cy = CY * H * (1 - e) + H / 2 * e
            dr = self.dragon.resize((max(1, round(W * s)), max(1, round(H * s))))
            self._glow(img, 1)
            for k in range(3):
                self._chest(d, k, 1, True, t)
            img = img.convert("RGB")
            img.paste(dr, (round(cx - dr.width / 2), round(cy - dr.height / 2)))
            return self._badge(img)
        img = self.dragon.copy()
        d = ImageDraw.Draw(img)
        text(d, (W / 2, 0.14 * H), f"chest {self.answer}", 104)
        text(d, (W / 2, 0.14 * H + 115), self.payoff, 64)
        text(d, (W / 2, 0.14 * H + 200), self.brand, 46, fill=(235, 225, 210))
        return self._badge(img)


def render(audio: Path, bg: Path, dragon: Path, drop: float, out: Path, answer: int = 3, pick: float = 10.0,
           hook: str = "one chest has the dragon", payoff: str = "", brand: str = "", reel: str = "") -> Path:
    c = Chest(bg, dragon, answer, pick, hook, payoff, brand, reel)
    n = round(c.length * FPS)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="songviz_chest_") as tmp:
        video = Path(tmp) / "v.mp4"
        p = open_video_writer(video, W, H, FPS)
        for i in range(n):
            p.stdin.write(c.frame(i).tobytes())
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
    ap = argparse.ArgumentParser(prog="songviz.chest", description=__doc__.splitlines()[0])
    ap.add_argument("audio", type=Path)
    ap.add_argument("background", type=Path)
    ap.add_argument("dragon", type=Path, help="the picture that comes out of the right chest")
    ap.add_argument("--drop", type=float, required=True)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--answer", type=int, choices=[1, 2, 3], default=3)
    ap.add_argument("--pick", type=float, default=10.0)
    ap.add_argument("--hook", default="one chest has the dragon")
    ap.add_argument("--payoff", default="")
    ap.add_argument("--brand", default="")
    ap.add_argument("--reel", default="", metavar="NAME", help="Spotify badge with NAME")
    a = ap.parse_args(argv)
    if a.drop < a.pick:
        ap.error(f"--drop must be at least --pick ({a.pick:g} s) into the song")
    print(render(a.audio, a.background, a.dragon, a.drop, a.out, a.answer, a.pick, a.hook, a.payoff, a.brand, a.reel))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
