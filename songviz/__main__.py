"""songviz — turn songs into YouTube-ready visualizer videos.

    python -m songviz song.wav
    python -m songviz song.wav --title "Night Drive" --artist "Pasi" --bg cover.jpg
    python -m songviz songs/ --preset circle --out videos/
"""
from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import random
import re
import sys
import zlib
from pathlib import Path

import soundfile as sf

from .layers.background import is_video
from .palette import DEFAULT_COLORS, palette_from_image, parse_color
from .presets import ALL_LAYERS, PRESETS
from .render import Config, render_video
from .layers.twists import FX as SPACE_FX
from .layers.voyage import FX as VOYAGE_FX
from .layers.devil import FX as DEVIL_FX
from .layers.velvet import FX as VELVET_FX
from .themes import THEMES

AUDIO_EXT = {".wav", ".flac", ".aiff", ".aif", ".ogg", ".mp3"}
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp")


def title_from_filename(p: Path) -> str:
    """"02 - Dungeon Boogie" -> "Dungeon Boogie": drops a track number followed by -, . or ); a bare
    "03 Dancing Rings" too when zero-padded or when the other songs in the folder are numbered alike."""
    name = re.sub(r"[^\w\s'’&!?,.()\-]", "", re.sub(r"[_]+", " ", p.stem)).strip()  # no emoji: fonts can't draw them
    bare = r"^\d+\s+(?=\S)"
    album = p.parent.is_dir() and sum(1 for q in p.parent.iterdir()
                                      if q.suffix.lower() in AUDIO_EXT and re.match(bare, q.stem)) >= 2
    stripped = re.sub(r"^\d+\s*[-.)]\s*", "", name)
    if stripped == name and (re.match(r"^0\d", name) or album):
        stripped = re.sub(bare, "", name)
    return stripped or name


def find_cover(audio: Path) -> Path | None:
    """A picture next to the song with the same name (song.wav + song.jpg) is used automatically;
    failing that, one with the same track number ("01 - Waking Orbit.wav" + "01 Waking Orbit art.png")."""
    for ext in IMAGE_EXT:
        for cand in (audio.with_suffix(ext), audio.with_suffix(ext.upper())):
            if cand.exists():
                return cand
    num = re.match(r"\d+", audio.stem)
    if num:
        same = sorted(p for p in audio.parent.iterdir() if p.suffix.lower() in IMAGE_EXT
                      and re.match(r"\d+", p.stem) and int(re.match(r"\d+", p.stem)[0]) == int(num[0]))
        if same:
            return same[0]
    # by name, also when the number finds nothing: "NO.wav" + "Track 1 NO.jpeg", even with a typo
    # ("THROTTLE.wav" + "Track 5 THROTLE.jpeg"), or "05 Snake Oil Symphony.wav" + "Snake oil 05 symphony.jpg"
    def name(stem):
        stem = re.sub(r"[^\w\s]", "", stem.lower())
        return re.sub(r"^(track\s*)?\d+\s*|^the\s+", "", stem.strip()).strip()

    def score(p):  # "THE VOID" ~ "02 Void"; "THROTTLE" ~ "Track 5 THROTLE"
        a, b = name(p.stem), name(audio.stem)
        return 1.0 if a and b and (a in b or b in a) else SequenceMatcher(None, a, b).ratio()
    imgs = [p for p in audio.parent.iterdir() if p.suffix.lower() in IMAGE_EXT]
    best = max(imgs, key=score, default=None)
    if best and score(best) >= 0.8:
        return best
    return None


def first(*values):
    """The first value that isn't None."""
    return next(v for v in values if v is not None)


def find_album(folder: Path) -> Path | None:
    """The one image in the song folder that isn't any song's cover, e.g. "Dragon Coin.png"; with
    several loose images, the one named like "Album Cover.jpg"."""
    stems = {p.stem.lower() for p in folder.iterdir() if p.suffix.lower() in AUDIO_EXT}
    covers = {find_cover(p) for p in folder.iterdir() if p.suffix.lower() in AUDIO_EXT}
    loose = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT and p not in covers
                   and p.stem.lower() not in stems and not re.match(r"\d", p.stem))
    named = [p for p in loose if "album" in p.stem.lower()]
    return loose[0] if len(loose) == 1 else (named[0] if len(named) == 1 else None)


def pick_style(args, song: Path) -> dict:
    """Per-song variety: anything not set on the command line is picked from a seed.

    The seed comes from the file name, so re-rendering a song gives the same video;
    --seed rolls a different style.
    """
    seed = args.seed if args.seed is not None else zlib.crc32(song.stem.encode("utf-8")) % 100000
    rnd = random.Random(seed)
    theme = THEMES[args.theme]
    looks, r = (theme.calm_looks, theme.calm_style) if args.calm else (theme.looks, theme.style)
    picks = {"preset": rnd.choice(theme.start_looks or looks), "trail": round(rnd.uniform(*r["trail"]), 2),
             "beat_zoom": round(rnd.uniform(*r["beat_zoom"]), 3), "coin_rate": round(rnd.uniform(*r["rate"]), 2),
             "auto": float(rnd.randint(*r["auto"]))}
    given = {"preset": None if args.preset == "random" else args.preset, "trail": args.trail,
             "beat_zoom": args.beat_zoom, "coin_rate": args.coin_rate, "auto": args.auto}
    style = {k: picks[k] if given[k] is None else given[k] for k in picks}
    style["seed"] = seed
    return style


def parse_size(s: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)x(\d+)", s.lower())
    if not m:
        raise argparse.ArgumentTypeError("size must look like 1920x1080")
    w, h = int(m[1]), int(m[2])
    if w % 2 or h % 2:
        raise argparse.ArgumentTypeError("width and height must be even")
    return w, h


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="songviz", description="Render a music visualizer video from a WAV file.")
    ap.add_argument("input", type=Path, help="audio file, or a folder of audio files")
    ap.add_argument("-o", "--out", type=Path, help="output .mp4 (or folder when input is a folder)")
    ap.add_argument("-p", "--preset", default="random", choices=["random"] + sorted(PRESETS),
                    help="starting look (default: random, picked by the style seed)")
    ap.add_argument("--theme", default=Config.theme, choices=sorted(THEMES),
                    help=f"theme pack: looks, style and special effects (default: {Config.theme})")
    ap.add_argument("--story", default="space", choices=["space", "dragon", "phonk", "voyage"],
                    help="scene set for --theme story: space (planet, orbit, warp), dragon (coin, door, dungeon map) "
                         "phonk (ignition, gears, heavy drop, album sentence) or voyage (phonk with launch, warp and light-years)")
    ap.add_argument("--album-words", default="", help="phonk story: the album's track names in order, comma list")
    ap.add_argument("--tagline", default="", help="phonk story: a line under the title, e.g. the album name")
    ap.add_argument("--fx", default="", help="theme twists, comma list; space: " + ",".join(SPACE_FX)
                    + "; voyage: " + ",".join(VOYAGE_FX) + "; devil: " + ",".join(DEVIL_FX) + "; velvet: " + ",".join(VELVET_FX)
                    + " (caption as three lines: 'setup | setup | punchline')")
    ap.add_argument("--calm", action="store_true",
                    help="stylish and uncluttered: cleaner looks changing every ~30 s, fewer coins and particles, "
                         "gentler zoom and flashes")
    ap.add_argument("--seed", type=int, help="style seed (default: from the song's file name, so re-renders match); "
                                             "a different number rolls a different style")
    ap.add_argument("--layers", help=f"comma list overriding the preset: {','.join(ALL_LAYERS)}")
    ap.add_argument("--title", help="title text (default: file name; use '' for none)")
    ap.add_argument("--artist", default=Config.artist, help="artist name under the title (default: none)")
    ap.add_argument("--bg", type=Path, help="background image or looping video (default: <song>.jpg/.png if present)")
    ap.add_argument("--album", default="auto",
                    help="album cover image for the intro, outro and corner badge; 'auto' (default) uses the one "
                         "image in the song folder that isn't a song's cover, 'none' turns it off")
    ap.add_argument("--badge", action=argparse.BooleanOptionalAction, default=Config.badge,
                    help="small album cover in the top-right corner during the song (default: on with --album)")
    ap.add_argument("--coins", action=argparse.BooleanOptionalAction, default=Config.coins,
                    help="gold coins: rain on kicks, bounce on the floor, explode on drops (default: on)")
    ap.add_argument("--breath", action=argparse.BooleanOptionalAction, default=Config.breath,
                    help="dragon fire sweeping across on the biggest drop (default: on)")
    ap.add_argument("--flip", action=argparse.BooleanOptionalAction, default=Config.flip,
                    help="giant coin flip at each --auto look switch (default: on)")
    ap.add_argument("--cover", type=Path, help="image for the centre disc (default: the background image)")
    ap.add_argument("--colors", default="cover", help=f"comma-separated hex colours, or 'cover' (default) to take them from the song's cover; "
                         f"without a cover: {DEFAULT_COLORS}")
    ap.add_argument("--font", help="path to a .ttf/.otf font for the text")
    ap.add_argument("--size", type=parse_size, default=(1920, 1080), help="resolution (default: 1920x1080)")
    ap.add_argument("--short", action="store_true", help="vertical 1080x1920 for YouTube Shorts / Reels (overrides --size)")
    ap.add_argument("--fps", type=int, default=30, choices=[24, 25, 30, 50, 60])
    ap.add_argument("--crf", type=int, default=18, help="H.264 quality, lower = better (default: 18)")
    ap.add_argument("--bands", type=int, default=Config.bands, help=f"number of spectrum bands (default: {Config.bands})")
    ap.add_argument("--bg-blur", type=float, help=f"background blur, 0 = sharp (default: {Config.bg_blur}, or the theme's)")
    ap.add_argument("--bg-dim", type=float, help=f"background brightness 0..1 (default: {Config.bg_dim}, or the theme's)")
    ap.add_argument("--beat-zoom", type=float, help="background punch-in per kick, 0 = off (default: 0.035-0.055 by style seed)")
    ap.add_argument("--trail", type=float, help="motion-trail persistence, 0 to below 1, 0 = off (default: 0.72-0.85 by style seed)")
    ap.add_argument("--coin-rate", type=float, help="coins per kick, relative (default: 0.7-1.4 by style seed)")
    ap.add_argument("--pile", action=argparse.BooleanOptionalAction, default=Config.pile,
                    help="landed coins stay and build a treasure pile (default: on)")
    ap.add_argument("--auto", type=float, nargs="?", const=Config.auto, default=None, metavar="SECONDS",
                    help=f"switch between looks about every SECONDS, on a kick (default: {Config.auto:g}; 0 = off)")
    ap.add_argument("--bpm", type=float, help="tempo to show with --info instead of the detected one")
    ap.add_argument("--key", help='key to show with --info instead of the detected one, e.g. "G minor"')
    ap.add_argument("--info", action=argparse.BooleanOptionalAction, default=Config.info,
                    help="show the detected BPM and key under the artist (default: on)")
    ap.add_argument("--timeline", action=argparse.BooleanOptionalAction, default=Config.timeline,
                    help="progress bar with elapsed time (default: on)")
    ap.add_argument("--preview", type=float, metavar="SECONDS", help="only render N seconds (from the start, or from --start)")
    ap.add_argument("--loop", action="store_true",
                    help="with --start: make the clip loop seamlessly (whole bars, ~24 s or --preview; "
                         "the end blends into the start)")
    ap.add_argument("--caption", help="with --start: big text hook shown for the first ~3 s of the clip")
    ap.add_argument("--start", metavar="SECONDS|drop",
                    help="start the clip this many seconds in, or 'drop' for 0.5 s before the song's biggest drop "
                         "(e.g. --short --start drop --preview 40 for a YouTube Short)")
    ap.add_argument("-j", "--workers", type=int, default=0, help="parallel render processes (default: all cores)")
    return ap


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):  # song names may hold emoji the Windows console can't print
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    if args.auto and args.auto < 5:
        build_parser().error("--auto needs at least 5 seconds between switches")
    if args.start not in (None, "drop"):
        try:
            args.start = float(args.start)
        except ValueError:
            build_parser().error("--start must be a number of seconds or 'drop'")
    if args.bpm is not None and not 20 <= args.bpm <= 400:
        build_parser().error("--bpm must be between 20 and 400")
    if args.trail is not None and not 0 <= args.trail < 1:
        build_parser().error("--trail must be between 0 and 1 (e.g. 0.78)")
    try:
        for c in ([] if args.colors == "cover" else args.colors.split(",")):
            parse_color(c)
    except ValueError as e:
        print(f"error: --colors: {e}", file=sys.stderr)
        return 2
    bad = [x for x in args.fx.split(",") if x.strip() and x.strip() not in SPACE_FX + VOYAGE_FX + DEVIL_FX + VELVET_FX]
    if bad:
        print(f"error: --fx: unknown {', '.join(bad)} (choose from {', '.join(SPACE_FX + VOYAGE_FX + DEVIL_FX + VELVET_FX)})", file=sys.stderr)
        return 2
    for opt in ("bg", "cover", "album", "font"):
        path = getattr(args, opt)
        if opt == "album" and path in ("auto", "none"):
            continue
        if path and not Path(path).exists():
            print(f"error: --{opt}: {path} not found", file=sys.stderr)
            return 2
    layers = None
    if args.layers:
        layers = [x.strip() for x in args.layers.split(",") if x.strip()]
        bad = [x for x in layers if x not in ALL_LAYERS]
        if bad:
            print(f"error: unknown layer(s): {', '.join(bad)}", file=sys.stderr)
            return 2

    size = (1080, 1920) if args.short else args.size
    src: Path = args.input
    if src.is_dir():
        songs = sorted(p for p in src.iterdir() if p.suffix.lower() in AUDIO_EXT)
        if not songs:
            print(f"error: no audio files in {src}", file=sys.stderr)
            return 2
        out_dir = args.out or src
        outs = [out_dir / f"{p.stem}.mp4" for p in songs]
    elif src.exists():
        songs = [src]
        outs = [args.out or src.with_suffix(".mp4")]
    else:
        print(f"error: {src} not found", file=sys.stderr)
        return 2

    for i, (song, out) in enumerate(zip(songs, outs), 1):
        if len(songs) > 1:
            print(f"\n=== [{i}/{len(songs)}] {song.name} ===")
        if args.short and (args.preview or sf.info(str(song)).duration) > 180:
            print("note: YouTube Shorts can be at most 3 minutes; use --preview 180 (or less) to cut it", file=sys.stderr)
        images = song.parent.parent / "Images"  # album folders laid out as Audio/ + Images/
        images = images if images.is_dir() and images != song.parent else None
        bg = args.bg or find_cover(song) or (find_cover(images / song.name) if images else None)
        style = pick_style(args, song)
        print("style seed {seed}: starts with {preset}, looks every ~{auto:g} s, trail {trail:.2f}, "
              "beat zoom {beat_zoom:.3f}, coins x{coin_rate:.2f}".format(**style))
        auto_album = find_album(song.parent) or (find_album(images) if images else None)
        album = {"none": None, "auto": auto_album}.get(args.album, Path(args.album))
        if album and args.album == "auto":
            print(f"album cover: {album.name}")
        colors = args.colors
        if colors == "cover":
            art = args.cover or (bg if bg and not is_video(bg) else None)
            colors = palette_from_image(art, fallback=THEMES[args.theme].colors) if art else THEMES[args.theme].colors
            print(f"colours from {art.name if art else 'default (no cover image)'}: {colors}")
        if not THEMES[args.theme].images:  # pure motion graphics: the cover only lends its colours
            bg = album = None
        cfg = Config(
            audio=song, out=out, preset=style["preset"], layers=layers, seed=style["seed"], coin_rate=style["coin_rate"],
            pile=args.pile, calm=args.calm, theme=args.theme, fx=args.fx, story=args.story, album_words=args.album_words, tagline=args.tagline,
            title=title_from_filename(song) if args.title is None else args.title,
            artist=args.artist, bg=bg, cover=args.cover, album=album, badge=args.badge, coins=args.coins, breath=args.breath, flip=args.flip, colors=colors, font=args.font or THEMES[args.theme].font,
            width=size[0], height=size[1], fps=args.fps, crf=args.crf, bands=args.bands,
            workers=args.workers, preview=args.preview, start=args.start, loop=args.loop, caption=args.caption, bg_blur=first(args.bg_blur, THEMES[args.theme].bg_blur, Config.bg_blur),
            bg_dim=first(args.bg_dim, THEMES[args.theme].bg_dim, Config.bg_dim),
            beat_zoom=style["beat_zoom"], trail=style["trail"], timeline=args.timeline, info=args.info, auto=style["auto"], bpm=args.bpm, key=args.key,
        )
        render_video(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
