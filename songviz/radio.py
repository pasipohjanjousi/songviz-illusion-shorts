"""Station Surfing Shorts (1080x1920): radio static while a tuning light sweeps the FM dial, then it locks on
and the drop hits; the rest is the phonk look with a clock and the station in the corner.

    python -m songviz.radio song.wav cover.jpg dial.jpg --drop 11.8 --station 92 --time "3:00 AM"
                            --pov "POV: 3 AM, every station went silent except one" --title "Radio Silence Rebellion"
                            --album "Midnight Arcade" -o short.mp4

The dial photo is the Brand radio dial (1536x2752, numbers 88 to 104 on a diagonal strip): DIAL maps each
printed number to its spot on the photo. No full stops anywhere (Shorts).
"""
from __future__ import annotations

import argparse
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

from .audio import analyze
from .ffmpeg import ffmpeg_exe, open_video_writer
from .layers.phonk import thin_font
from .palette import palette_from_image
from .render import Config, FrameRenderer

W, H, FPS = 1080, 1920, 30
INTRO = 3.0   # s of static before the station locks on (the drop lands here)
CARD = 2.0    # s of the end card
# Printed numbers on the dial photo, as fractions of its width and height (98 is where its pointer rests).
DIAL = {88: (0.035, 0.628), 92: (0.215, 0.564), 96: (0.400, 0.511), 98: (0.505, 0.477), 100: (0.615, 0.441),
        104: (0.855, 0.399)}


def dial_xy(freq: float) -> tuple[float, float]:
    """Frame position of `freq` on the dial (linear between the printed numbers)."""
    ks = sorted(DIAL)
    freq = min(max(freq, ks[0]), ks[-1])
    for a, b in zip(ks, ks[1:]):
        if freq <= b:
            u = (freq - a) / (b - a)
            x = DIAL[a][0] + (DIAL[b][0] - DIAL[a][0]) * u
            y = DIAL[a][1] + (DIAL[b][1] - DIAL[a][1]) * u
            return x * W, y * H
    return DIAL[ks[-1]][0] * W, DIAL[ks[-1]][1] * H


def tuning(t: float, station: float, seed: int) -> float:
    """Where the tuning light is at time t of the intro: wandering over the band, settling on `station`."""
    rng = np.random.default_rng(seed)
    stops = list(rng.uniform(88, 104, 3)) + [station + rng.choice([-1.6, 1.6]), station]
    times = [0.0, 0.7, 1.4, 2.1, 2.6]
    if t >= times[-1]:
        return station
    k = max(j for j, s in enumerate(times) if s <= t)
    a, b = ([88.0] + stops)[k], stops[k]
    x = (t - times[k]) / (times[k + 1] - times[k]) if k + 1 < len(times) else 1.0
    x = x * x * (3 - 2 * x)
    return a + (b - a) * x


def text(d, xy, s: str, size: int, fill=(245, 245, 250), anchor="mm", max_w: float = 0.9 * W):
    """Thin text; wraps onto more lines (stacked downward) when wider than max_w. No full stops (Shorts)."""
    font, s = thin_font(size), s.replace(".", "")
    lines, line = [], ""
    for word in s.split():
        trial = f"{line} {word}".strip()
        if d.textlength(trial, font=font) <= max_w or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    lines.append(line)
    if len(lines) == 2:                                                            # two lines: split evenly, no lone word
        words = s.split()
        k = min(range(1, len(words)), key=lambda j: max(d.textlength(" ".join(words[:j]), font=font),
                                                        d.textlength(" ".join(words[j:]), font=font)))
        lines = [" ".join(words[:k]), " ".join(words[k:])]
    for k, l in enumerate(lines):
        d.text((xy[0], xy[1] + k * size * 1.25), l, font=font, fill=fill, anchor=anchor)


class Radio:
    def __init__(self, dial: Path, station: int, time: str, pov: str, seed: int = 5):
        img = Image.open(dial).convert("RGB")
        w = round(img.height * W / H)
        if w <= img.width:
            x0 = (img.width - w) // 2
            img = img.crop((x0, 0, x0 + w, img.height))
        self.dial = img.resize((W, H), Image.LANCZOS)
        self.station, self.time, self.pov, self.seed = station, time, pov, seed
        self.noise = np.random.default_rng(seed).integers(-40, 41, (H + 31, W + 47, 1)).astype(np.int16)
        ramp = np.clip(1.25 - np.arange(H) / (0.3 * H), 0, 1) * 200                # dark at the top, gone by 30%
        self.shade = Image.fromarray(np.repeat(ramp[:, None], W, axis=1).astype(np.uint8))

    def frame(self, i: int) -> Image.Image:
        t = i / FPS
        lock = t >= 2.6
        g = 0.0 if lock else 0.6 + 0.4 * abs(math.sin(t * 9))                    # glitch amount: high until it locks
        a = np.asarray(ImageEnhance.Brightness(self.dial).enhance(0.75 + 0.25 * (1 - g))).astype(np.int16)
        if g:
            rng = np.random.default_rng([self.seed, i])
            for _ in range(int(10 * g)):                                         # torn horizontal slices
                y0 = int(rng.uniform(0, H - 60))
                hgt = int(rng.uniform(8, 60))
                a[y0:y0 + hgt] = np.roll(a[y0:y0 + hgt], int(rng.uniform(-60, 60) * g), axis=1)
            a[..., 0] = np.roll(a[..., 0], int(8 * g), axis=1)                    # colour split
            oy, ox = (i * 7) % 31, (i * 13) % 47
            a = a + (self.noise[oy:oy + H, ox:ox + W] * g).astype(np.int16)
        img = Image.fromarray(a.clip(0, 255).astype(np.uint8))
        img.paste(Image.new("RGB", (W, H)), (0, 0), self.shade)                   # dark band so the top text reads
        d = ImageDraw.Draw(img)
        x, y = dial_xy(tuning(t, self.station, self.seed))
        for k, (wd, al) in enumerate(((44, 60), (22, 120), (8, 255))):           # the tuning light, glowing
            col = (255, 90, 60) if not lock else (255, 140, 80)
            d.line((x, y - 190, x, y + 190), fill=tuple(int(c * al / 255) for c in col), width=wd)
        if lock:
            text(d, (min(max(x, 140), W - 140), y + 250), f"{self.station} FM", 72)   # inside the frame at 88 and 104
        text(d, (W / 2, 0.16 * H), self.time, 150)
        if t >= 0.4:
            text(d, (W / 2, 0.16 * H + 130), self.pov, 44, fill=(225, 225, 235))
        return img


def render(audio: Path, cover: Path, dial: Path, drop: float, station: int, time: str, pov: str, title: str,
           album: str, artist: str, out: Path, length: float = 16.0) -> Path:
    start = drop - INTRO
    if start < 0:
        raise ValueError(f"the drop must be at least {INTRO:g} s into the song")
    f = analyze(audio, FPS, 96)
    cfg = Config(audio=audio, out=out, preset="minimal", layers=["background", "wave", "text"], theme="phonk", title="",
                 artist="", bg=cover,  # names go on the card; no progress bar in a Short
                 album=None, colors=palette_from_image(cover), width=W, height=H, auto=0, timeline=False, info=False,
                 bg_blur=0.0, bg_dim=0.8, trail=0.65, beat_zoom=0.06, start=drop, preview=length - INTRO)
    fr = FrameRenderer(cfg, f)
    radio = Radio(dial, station, time, pov)
    first = round(drop * FPS)
    n_intro, n = round(INTRO * FPS), round(length * FPS)
    corner = f"{time}  {station} FM"
    card = [(title.upper(), 64), (f"{album.upper()}  ·  {artist.upper()}  ·  {station} FM", 40)]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="songviz_radio_") as tmp:
        video = Path(tmp) / "v.mp4"
        p = open_video_writer(video, W, H, FPS)
        for i in range(n):
            if i < n_intro:
                img = radio.frame(i)
            else:
                img = fr.render(min(first + i - n_intro, f.n_frames - 1))
                d = ImageDraw.Draw(img)
                text(d, (W - 50, 90), corner, 40, anchor="rm")
                left = (n - i) / FPS
                if left <= CARD:                                                   # end card
                    a = min(1.0, (CARD - left) / 0.4)
                    img = Image.blend(img, Image.new("RGB", img.size), 0.5 * a)
                    d = ImageDraw.Draw(img)
                    for k, (line, size) in enumerate(card):
                        text(d, (W / 2, H / 2 + 90 * k), line, size, fill=tuple(int(245 * a) for _ in range(3)))
            p.stdin.write(img.tobytes())
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("ffmpeg failed while encoding")
        L = n / FPS
        graph = (f"[0:a]asplit=2[a][b];"
                 f"[a]atrim=0:{INTRO},asetpts=N/SR/TB,highpass=f=500,lowpass=f=2800,volume=0.4[bleed];"
                 f"anoisesrc=d={INTRO}:c=pink:a=0.22:r=48000,highpass=f=300,aformat=channel_layouts=stereo[hiss];"
                 f"[bleed][hiss]amix=inputs=2:normalize=0[static];"
                 f"[b]atrim={INTRO}:{L:.3f},asetpts=N/SR/TB[song];"
                 f"[static][song]concat=n=2:v=0:a=1,afade=t=out:st={L - 0.3:.3f}:d=0.3[out]")
        subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{L:.3f}",
                        "-i", str(audio), "-i", str(video), "-filter_complex", graph,
                        "-map", "1:v:0", "-map", "[out]", "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-ar", "48000",
                        "-shortest", "-movflags", "+faststart", str(out)], check=True, stdin=subprocess.DEVNULL)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="songviz.radio", description=__doc__.splitlines()[0])
    ap.add_argument("audio", type=Path)
    ap.add_argument("cover", type=Path, help="the track's image, shown after the station locks on")
    ap.add_argument("dial", type=Path, help="the radio dial photo")
    ap.add_argument("--drop", type=float, required=True, help="the drop, s into the song: it lands as the station locks")
    ap.add_argument("--station", type=int, required=True, choices=sorted(DIAL))
    ap.add_argument("--time", required=True, help="clock text, e.g. '3:00 AM'")
    ap.add_argument("--pov", default="", help="the line under the clock")
    ap.add_argument("--title", default="")
    ap.add_argument("--album", default="")
    ap.add_argument("--artist", default="")
    ap.add_argument("--length", type=float, default=16.0)
    ap.add_argument("-o", "--out", type=Path, required=True)
    a = ap.parse_args(argv)
    print(render(a.audio, a.cover, a.dial, a.drop, a.station, a.time, a.pov, a.title, a.album, a.artist, a.out, a.length))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
