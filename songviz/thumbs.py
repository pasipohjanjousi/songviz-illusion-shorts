"""YouTube thumbnails (1280x720 JPG) for rendered videos.

    python -m songviz.thumbs "album folder" "videos folder" [--album "Dragon Coin.png"] [--artist "Your Band"]
                             [--style gold|neon|phonk]
    python -m songviz.thumbs --shorts "Shorts folder" [--style gold] [--artist "Your Band"]

For every song in the album folder that has a video, grabs the frame just after its second drop
(a coin burst) and puts the title on it, big enough to read on a phone. With an
album cover it also makes "<album> - Full Album.jpg".
"""
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from .__main__ import AUDIO_EXT, find_album, title_from_filename
from .audio import analyze
from .ffmpeg import ffmpeg_exe
from .layers.devil import poster_font
from .layers.phonk import thin_font
from .palette import open_art
from .layers.text import load_font

W, H = 1280, 720
GOLD, INK = (255, 214, 90), (20, 8, 30)
# Title looks: letter colours top to bottom (a gradient when several), glow colour.
STYLES = {"gold": ([GOLD], (255, 150, 30)),
          "neon": ([(90, 240, 255), (255, 255, 255), (255, 90, 220)], (150, 60, 255)),  # chrome, like 80s logos
          "phonk": ([(250, 250, 255)], (160, 120, 255)),  # thin, wide-tracked, no outline (like the phonk covers)
          "devil": ([(242, 230, 201)], (232, 98, 43))}   # cream poster type, burnt-orange glow (record sleeve)
THIN = {"phonk"}
FONTS = {"devil": poster_font}  # title font per style (default: the bold sans)
AFTER_DROP = {"devil": 1.6}     # s after the drop to grab: devil waits out its KA-BOOM! word (default 0.45)
ARTIST = {"devil": (232, 98, 43)}  # full-album thumbnail artist colour (default: lavender)
# Where to cut the frame: below the video's title block and above the timeline; phonk also skips the
# letterbox, the rev gauge and the badge.
CROPS = {"phonk": "crop=iw*0.66:ih*0.66:iw*0.17:ih*0.07",
         "devil": "crop=iw*0.66:ih*0.66:iw*0.17:ih*0.18"}  # between the DEVIL and SOUL meters
CROP = "crop=iw*0.74:ih*0.74:iw*0.13:ih*0.225"


def grab(video: Path, t: float, style: str = "gold") -> Image.Image:
    """Frame at t, zoomed ~30% so the video's own title, badge and timeline are cropped out."""
    vf = f"{CROPS.get(style, CROP)},scale={W}:{H}"
    raw = subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
                          "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout
    return Image.frombytes("RGB", (W, H), raw)


def fit_font(text: str, max_w: int, size: int, font_fn=load_font):
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    while size > 40:
        font = font_fn(size)
        if probe.textbbox((0, 0), text, font=font)[2] <= max_w:
            return font
        size -= 6
    return font_fn(size)


def tracked(text: str) -> str:
    """'NO LIMITS' -> 'N O   L I M I T S'."""
    return "   ".join(" ".join(w) for w in text.split())


def paint(img: Image.Image, xy, text: str, font, style: str, stroke: int, anchor: str = "ls"):
    """Text in the style's colours (vertical gradient across the letters) over a heavy dark outline."""
    cols, _ = STYLES[style]
    d = ImageDraw.Draw(img)
    d.text(xy, text, font=font, fill=INK, anchor=anchor, stroke_width=stroke, stroke_fill=INK)
    if len(cols) == 1:
        d.text(xy, text, font=font, fill=cols[0], anchor=anchor)
        return
    x0, y0, x1, y1 = d.textbbox(xy, text, font=font, anchor=anchor)
    mask = Image.new("L", img.size)
    ImageDraw.Draw(mask).text(xy, text, font=font, fill=255, anchor=anchor)
    grad = Image.new("RGB", (1, len(cols)))
    grad.putdata(cols)
    fill = Image.new("RGB", img.size)
    fill.paste(grad.resize((x1 - x0, max(1, y1 - y0)), Image.BILINEAR), (x0, y0))
    img.paste(fill, (0, 0), mask)


def compose(frame: Image.Image, title: str, top: str, artist: str, style: str = "gold") -> Image.Image:
    img = ImageEnhance.Contrast(ImageEnhance.Color(frame).enhance(1.15)).enhance(1.08)
    # Darken the lower third so the title always reads, whatever the frame looks like.
    shade = Image.linear_gradient("L").resize((W, H)).point(lambda v: int(max(0, v - 90) * 1.25))
    img = Image.composite(Image.new("RGB", (W, H), INK), img, shade)
    thin = style in THIN
    title = tracked(title.upper()) if thin else title.upper()
    font = fit_font(title, W - 120, 150, thin_font if thin else FONTS.get(style, load_font))
    d = ImageDraw.Draw(img)
    x, y = 60, H - 70
    # Soft glow, then a heavy outline, then the gold letters.
    glow = Image.new("L", (W, H))
    ImageDraw.Draw(glow).text((x, y), title, font=font, fill=255, anchor="ls", stroke_width=14)
    img.paste(Image.new("RGB", (W, H), STYLES[style][1]), (0, 0), glow.filter(ImageFilter.GaussianBlur(18)).point(lambda v: v // 2))
    paint(img, (x, y), title, font, style, 0 if thin else 8)
    d = ImageDraw.Draw(img)
    small = thin_font(34) if thin else load_font(34, bold=True)
    tb = d.textbbox((x, y), title, font=font, anchor="ls")
    label = "  ·  ".join(x for x in (top, tracked(artist.upper()) if thin else artist.upper()) if x)
    d.text((x + 4, tb[1] - 18), label, font=small, fill=(255, 255, 255),
           anchor="ls", stroke_width=0 if thin else 4, stroke_fill=INK)
    return img


def album_thumb(album: Path, artist: str, tracks: int, minutes: int, style: str = "gold", word: str = "ALBUM") -> Image.Image:
    art = open_art(album)  # without a mock-up margin
    bg = art.resize((W, W)).crop((0, (W - H) // 2, W, (W + H) // 2)).filter(ImageFilter.GaussianBlur(28))
    img = ImageEnhance.Brightness(bg).enhance(0.35)
    s = int(H * 0.92)
    img.paste(art.resize((s, s), Image.LANCZOS), (W - s - 40, (H - s) // 2))
    d = ImageDraw.Draw(img)
    thin = style in THIN
    big, mid = (thin_font(104), thin_font(40)) if thin else (FONTS.get(style, load_font)(118), load_font(44, bold=True))
    paint(img, (56, 250), tracked("FULL") if thin else "FULL", big, style, 0 if thin else 8)
    paint(img, (56, 380), tracked(word) if thin else word, big, style, 0 if thin else 8)  # ALBUM, or EP
    d.text((60, 460), f"{tracks} TRACKS · {minutes} MIN", font=mid, fill=(255, 255, 255), anchor="ls",
           stroke_width=4, stroke_fill=INK)
    d.text((60, 530), artist.upper(), font=mid, fill=ARTIST.get(style, (220, 190, 255)), anchor="ls", stroke_width=4, stroke_fill=INK)
    return img


SW, SH = 1080, 1920  # Shorts thumbnails: vertical 9:16


def short_frame(video: Path, t: float) -> Image.Image:
    raw = subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
                          "-vf", f"scale={SW}:{SH}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout
    return Image.frombytes("RGB", (SW, SH), raw)


def short_thumb(frame: Image.Image, title: str, artist: str, style: str = "gold") -> Image.Image:
    """A Shorts thumbnail: the frame full-bleed, the title big in the upper safe area (the feed's buttons and
    caption cover the bottom quarter, the top bar a strip at the top), the artist under it. No full stops."""
    title, artist = title.upper().replace(".", ""), artist.upper().replace(".", "")
    img = ImageEnhance.Contrast(ImageEnhance.Color(frame).enhance(1.15)).enhance(1.08)
    shift = int(0.1 * SH)                                                          # picture down: room for the title
    moved = img.crop((0, 0, SW, 4)).resize((SW, SH)).filter(ImageFilter.GaussianBlur(40))  # top rows stretched: no seam
    moved.paste(img, (0, shift))
    img = moved
    shade = Image.linear_gradient("L").rotate(180).resize((SW, SH)).point(lambda v: int(max(0, v - 120) * 1.6))
    img = Image.composite(Image.new("RGB", (SW, SH), INK), img, shade)            # darker at the top for the type
    thin = style in THIN
    words, lines = title.split(), []
    for w in words:                                                                # one or two lines, as big as fits
        if lines and len(lines[-1] + " " + w) <= max(8, len(title) // 2 + 1):
            lines[-1] += " " + w
        else:
            lines.append(w)
    lines = [tracked(l) if thin else l for l in lines]
    fn = thin_font if thin else FONTS.get(style, load_font)
    size = min(fit_font(l, SW - 140, 180, fn).size for l in lines)
    font = fn(size)
    y = int(0.075 * SH) + size                                                    # below the feed's top bar
    glow = Image.new("L", (SW, SH))
    gd = ImageDraw.Draw(glow)
    for n, l in enumerate(lines):
        gd.text((SW // 2, y + n * int(size * 1.08)), l, font=font, fill=255, anchor="ms", stroke_width=16)
    img.paste(Image.new("RGB", (SW, SH), STYLES[style][1]), (0, 0), glow.filter(ImageFilter.GaussianBlur(20)).point(lambda v: v // 2))
    for n, l in enumerate(lines):
        paint(img, (SW // 2, y + n * int(size * 1.08)), l, font, style, 0 if thin else 10, anchor="ms")
    d = ImageDraw.Draw(img)
    small = thin_font(46) if thin else load_font(46, bold=True)
    d.text((SW // 2, y + (len(lines) - 1) * int(size * 1.08) + 80), "  ".join(artist) if thin else artist, font=small,
           fill=(255, 255, 255), anchor="ms", stroke_width=0 if thin else 5, stroke_fill=INK)
    return img


def shorts_main(folder: Path, out: Path, artist: str, style: str, at: float) -> int:
    """Thumbnails for every "<name> (Motion Short).mp4": the frame `at` (share of the loop) in, the title on top."""
    out.mkdir(parents=True, exist_ok=True)
    for video in sorted(folder.glob("* (Motion Short).mp4")):
        err = subprocess.run([ffmpeg_exe(), "-i", str(video)], capture_output=True, text=True, stdin=subprocess.DEVNULL).stderr
        h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err).groups()
        dur = int(h) * 3600 + int(m) * 60 + float(s)
        name = video.stem.replace(" (Motion Short)", "")
        title = title_from_filename(Path(name + ".wav"))
        short_thumb(short_frame(video, dur * at), title, artist, style).save(out / f"{video.stem}.jpg", quality=92)
        print(f"{video.stem}.jpg  ({title}, frame at {dur * at:.1f}s)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="songviz.thumbs", description=__doc__.splitlines()[0])
    ap.add_argument("songs", type=Path, nargs="?", help="folder with the songs (and their cover images)")
    ap.add_argument("videos", type=Path, nargs="?", help="folder with the rendered .mp4 files")
    ap.add_argument("--shorts", type=Path, help="instead: vertical thumbnails for the motion Shorts in this folder")
    ap.add_argument("--short-at", type=float, default=0.28,
                    help="where in each Short to take the frame, as a share of its length (default 0.3: the second scene)")
    ap.add_argument("-o", "--out", type=Path, help="where to write the thumbnails (default: <videos>/Thumbnails)")
    ap.add_argument("--album", type=Path, help="album cover (default: the loose image in the songs folder)")
    ap.add_argument("--artist", default="")
    ap.add_argument("--at", action="append", default=[], metavar="NN=SECONDS",
                    help="frame for track NN (or a song named NN) instead of the automatic pick, e.g. --at 09=20 "
                         "or --at NO=40 (repeatable)")
    ap.add_argument("--style", default="gold", choices=sorted(STYLES), help="title look (default: gold)")
    args = ap.parse_args(argv)
    if args.shorts:
        return shorts_main(args.shorts, args.out or args.shorts / "Thumbnails", args.artist, args.style, args.short_at)
    if not (args.songs and args.videos):
        ap.error("give the songs and videos folders, or --shorts")
    out = args.out or args.videos / "Thumbnails"
    out.mkdir(parents=True, exist_ok=True)
    songs = sorted(p for p in args.songs.iterdir() if p.suffix.lower() in AUDIO_EXT)
    at = {k.strip().upper().lstrip("0") or "0": float(v) for k, v in (a.split("=", 1) for a in args.at)}  # "09" or "NO"
    total, tracks = 0.0, 0
    for song in songs:
        video = args.videos / f"{song.stem}.mp4"
        if not video.exists():  # saved under its title, e.g. "BEYOND.mp4" for "👽BEYOND.wav"
            video = args.videos / f"{title_from_filename(song)}.mp4"
        if not video.exists():
            continue
        f = analyze(song)
        total += f.duration
        tracks += 1
        # The second-strongest drop: a coin burst in the song's own look, without the dragon breath
        # (which fires on the strongest one and would make every thumbnail the same orange blaze).
        drops = sorted(f.drops or [], key=lambda d: d[1], reverse=True)
        t = drops[min(1, len(drops) - 1)][0] / f.fps + AFTER_DROP.get(args.style, 0.45) if drops else f.duration * 0.45
        num = re.match(r"\d+", song.stem)
        t = at.get(num[0].lstrip("0") or "0", at.get(title_from_filename(song).upper(), t)) if num else at.get(title_from_filename(song).upper(), t)
        img = compose(grab(video, t, args.style), title_from_filename(song), f"#{num[0]}" if num else "", args.artist, args.style)
        path = out / f"{video.stem}.jpg"
        img.save(path, quality=92)
        print(f"{path.name}  (frame at {int(t) // 60}:{int(t) % 60:02d})")
    album = args.album or find_album(args.songs)
    if album and total:
        full = next(args.videos.glob("* - Full Album.mp4"), None)  # named like the album video, if there is one
        path = out / (f"{full.stem}.jpg" if full else f"{album.stem} - Full Album.jpg")
        album_thumb(album, args.artist, tracks, round(total / 60), args.style).save(path, quality=92)
        print(path.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
