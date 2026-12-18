"""Theme packs: an album's looks, its style-seed ranges and its set pieces, chosen with --theme.

A theme's `set_pieces(r, switches)` adds its special effects to a FrameRenderer `r`: neon layers go
into every look (`r.looks[k][0]`), their crisp parts into the look overlays (`r.looks[k][1]`), and
full-frame effects into `r.overlays`. `switches` are the auto-mode switch frames (for transitions).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .layers.coins import Coins
from .layers.devil import POSTER_FONTS, Beatbox, DevilCaption, Meters, Paper, Punchline, Smoke
from .layers.dragon import Breath, CoinFlip
from .layers.particles import Particles
from .layers.phonk import Grade, PhonkText, Streaks, Tach
from .layers.voyage import DistanceHUD, Ember, Lens, MegaComet, Shatter, Tendrils, TimeDilation
from .layers.story import DragonStoryboard, PhonkStoryboard, Storyboard, VoyageStoryboard
from .layers.twists import BlackHole, Bloom, Converge, Fracture, Glitch, Route
from .layers.space import HUD, Planet, Comet, Constellation, Iris, Supernova, WarpStars


@dataclass
class Theme:
    looks: list[str]                     # auto-mode rotation
    calm_looks: list[str]                # rotation with --calm
    style: dict                          # style-seed ranges: trail, beat_zoom, rate, auto
    calm_style: dict
    set_pieces: Callable = field(default=lambda r, switches: None)
    decode_title: bool = False           # title resolves from scrambled glyphs (motion.decode), again at switches
    start_looks: list[str] | None = None  # the random starting look is picked from these (default: looks)
    bg_blur: float | None = None         # background defaults when not given on the command line
    bg_dim: float | None = None
    images: bool = True                  # False: no background picture or album cover (colours still from the cover)
    colors: str = "#ffd54a,#ff9f1c,#9d4dff,#5b1a9e"  # palette when a song has no cover image
    font: str | None = None              # title font when --font isn't given (falls back if missing)


def dragon_coin(r, switches):
    """Coins (rain, pile, drop bursts), dragon breath on the biggest drop, coin flips at switches."""
    ctx, cfg = r.ctx, r.ctx.cfg
    if cfg.flip and len(switches) > 1:
        r.overlays.insert(1 if cfg.album else 0, CoinFlip(ctx, switches[1:]))  # above the album dim
    if cfg.breath:
        breath = Breath(ctx, seed=cfg.seed)
        for look in r.looks:
            look[0].append(breath)
    if cfg.coins:
        coins = Coins(ctx, seed=cfg.seed, rate=cfg.coin_rate, pile=cfg.pile, burst=20 if cfg.calm else 40)
        for look in r.looks:  # one shared instance: coins keep falling across look switches
            look[0].append(coins)
            look[1].append(coins)


def space(r, switches):
    """Warp stars (hyperspace jump on the biggest drop), supernovas on the other drops, comets on strong
    kicks, constellations drawing themselves, a HUD frame and iris transitions at look switches."""
    ctx, cfg = r.ctx, r.ctx.cfg
    if cfg.start == "drop":  # a Short opens on its drop: make that one the hyperspace jump
        from .render import clip_range
        ctx.f.hero = clip_range(cfg, ctx.f)[0] + round(0.5 * ctx.fps)
        ctx.f.hero = min((d for d, _ in ctx.f.drops or []), key=lambda d: abs(d - ctx.f.hero), default=ctx.f.hero)
    stars = WarpStars(ctx, count=110 if cfg.calm else 220, seed=cfg.seed)
    nova = Supernova(ctx, seed=cfg.seed)
    comet = Comet(ctx, seed=cfg.seed, gap=14.0 if cfg.calm else 7.0)
    stars_chart = Constellation(ctx, seed=cfg.seed, bars=4 if cfg.calm else 8)
    for neon, _, _ in r.looks:
        neon[:] = [l for l in neon if not isinstance(l, Particles)]  # warp stars replace the particles
        if not any(isinstance(l, WarpStars) for l in neon):
            neon.insert(0, stars)
        neon.extend([nova, comet, stars_chart])
    r.overlays.insert(1 if cfg.album else 0, HUD(ctx))  # under the title, above the album dim
    if hasattr(r, "title"):
        r.title.again = switches[1:]  # the title re-decodes as the iris opens on each new look
    fx = {x.strip() for x in cfg.fx.split(",") if x.strip()}
    extra = [cls(ctx, seed=cfg.seed) for name, cls in (("route", Route), ("bloom", Bloom), ("fracture", Fracture),
                                                        ("converge", Converge)) if name in fx]
    for neon, _, _ in r.looks:
        neon.extend(extra)
    if "blackhole" in fx:  # stars fall inward; each planet (drawn in both lists) becomes one black hole
        holes = {}
        for neon, over, _ in r.looks:
            for layers in (neon, over):
                for k, l in enumerate(layers):
                    if isinstance(l, WarpStars):
                        l.reverse = True
                    elif type(l) is Planet:
                        layers[k] = holes.setdefault(id(l), BlackHole(ctx, l.ring))
    if "glitch" in fx:
        r.overlays.append(Glitch(ctx, seed=cfg.seed))
    if cfg.flip and len(switches) > 1:
        r.overlays.append(Iris(ctx, switches[1:]))  # on top of everything: it closes the whole view


def story(r, switches):
    """Pure motion graphics: the Storyboard (layers/story.py) over warp stars and the HUD; nothing else."""
    from .render import clip_range
    ctx, cfg = r.ctx, r.ctx.cfg
    first = clip_range(cfg, ctx.f)[0] if cfg.start is not None else 0
    num = re.match(r"\d+", Path(cfg.audio).stem)
    args = (ctx, first, cfg.caption, cfg.title, cfg.artist)
    kw = {"seed": cfg.seed, "num": int(num[0]) if num else 1}
    r.look_of[:] = 0
    if cfg.story in ("phonk", "voyage"):  # streaks behind, the hit-and-grain grade on top
        cls = VoyageStoryboard if cfg.story == "voyage" else PhonkStoryboard
        board = cls(*args, words=cfg.album_words, tagline=cfg.tagline, **kw)
        r.looks = [([Streaks(ctx, seed=cfg.seed), board], [board], 0.1)]
        r.overlays = [Grade(ctx, seed=cfg.seed)]
        return
    board = (DragonStoryboard if cfg.story == "dragon" else Storyboard)(*args, **kw)
    r.looks = [([WarpStars(ctx, count=140, seed=cfg.seed), board], [board], 0.12)]
    r.overlays = [HUD(ctx)]  # the storyboard does the title and the caption itself


def phonk(r, switches):
    """Streaks every bar (a fan on drops), the hit-and-grain grade, a rev gauge and thin wide-tracked type."""
    from .layers.text import Text
    ctx, cfg = r.ctx, r.ctx.cfg
    streaks = Streaks(ctx, seed=cfg.seed)
    for neon, _, _ in r.looks:
        neon[:] = [l for l in neon if not isinstance(l, Particles)]  # no particle swarm: darkness is the point
        neon.append(streaks)
    r.overlays = [PhonkText(ctx) if isinstance(o, Text) else o for o in r.overlays]
    r.overlays.insert(1 if cfg.album else 0, Grade(ctx, seed=cfg.seed))  # hits and grain under the type
    r.overlays.append(Tach(ctx))


def voyage(r, switches):
    """Phonk's grade, streaks and type, plus lensing, time dilation on the biggest drop, the distance HUD
    and the per-song twists in cfg.fx (megacomet, tendrils, shatter, ember, deeplens)."""
    from .layers.text import Text
    ctx, cfg = r.ctx, r.ctx.cfg
    fx = {x.strip() for x in cfg.fx.split(",") if x.strip()}
    extra = [Streaks(ctx, seed=cfg.seed)] + [cls(ctx, seed=cfg.seed) for name, cls in
                                             (("megacomet", MegaComet), ("tendrils", Tendrils), ("shatter", Shatter)) if name in fx]
    ember = Ember(ctx) if "ember" in fx else None
    if ember:
        extra.append(ember)
    for neon, _, _ in r.looks:
        neon[:] = [l for l in neon if not isinstance(l, Particles)] + extra
    dil = TimeDilation(ctx)
    r.trail_at = dil.trail_curve(cfg.trail)
    if r.bg is not None:  # the background bends; the looks and the type stay sharp
        r.bg = Lens(ctx, r.bg, strength=1.8 if "deeplens" in fx else 1.0)
    over = [ember] if ember else []  # darkness between the hits, under the type
    r.overlays = over + [PhonkText(ctx) if isinstance(o, Text) else o for o in r.overlays]
    k = len(over) + (1 if cfg.album else 0)
    r.overlays[k:k] = [Grade(ctx, seed=cfg.seed), dil]
    r.overlays.append(DistanceHUD(ctx))
    r.overlays += [l for l in extra if isinstance(l, Shatter)]  # its flickering readouts


def devil(r, switches):
    """Smoke instead of particles, the print grade with the backbeat jolt, beatbox words and the
    DEVIL vs SOUL meters."""
    from .layers.text import Caption
    from .render import clip_range
    ctx, cfg = r.ctx, r.ctx.cfg
    first = clip_range(cfg, ctx.f)[0] if cfg.start is not None else 0
    smoke = Smoke(ctx, seed=cfg.seed)
    if "punchline" in cfg.fx:  # joke-first Short: the cover, smoke and grain; the lines are the show
        lines = [x.strip() for x in (cfg.caption or "").split("|") if x.strip()]
        r.looks, r.look_of[:] = [([smoke], [], 0.0)], 0
        r.overlays = [Paper(ctx, seed=cfg.seed), Punchline(ctx, lines, first)]
        return
    r.overlays = [DevilCaption(ctx, cfg.caption, first) if isinstance(o, Caption) else o for o in r.overlays]
    for neon, _, _ in r.looks:
        neon[:] = [smoke] + [l for l in neon if not isinstance(l, Particles)]
    k = 1 if cfg.album else 0
    r.overlays[k:k] = [Paper(ctx, seed=cfg.seed), Beatbox(ctx, seed=cfg.seed)]  # under the title
    r.overlays.append(Meters(ctx))


def transmission(r, switches):
    """One look per song, picked by track number: the cover on a stage, its own layer (layers/transmission.py),
    grain and the EP's sentence; no title block, timeline or look changes."""
    from .layers.album import Album
    from .layers.transmission import TRACKS, Grain, Sentence, Stage
    ctx, cfg = r.ctx, r.ctx.cfg
    num = re.match(r"\d+", Path(cfg.audio).stem)
    k = int(num[0]) if num else 1
    stage = Stage(ctx, cfg.bg)
    r.bg = stage
    layer = TRACKS.get(k, TRACKS[1])(ctx, stage)
    from .layers.waveform import Waveform  # the voice line, in the empty sky above every cover's light
    voice = Waveform(ctx, y=0.17 if ctx.W >= ctx.H else 0.81, amp=0.035, width=2.0, x0=0.32, x1=0.68)
    # ALONE (5) is left without it: its stereo streams already are the voice.
    r.looks, r.look_of[:] = [([layer, voice] if k != 5 else [layer], [], 0.0)], 0
    r.overlays = [Grain(ctx, seed=cfg.seed)] + [o for o in r.overlays if isinstance(o, Album)] + [Sentence(ctx, k)]
    if cfg.start is not None and cfg.caption is not None:  # a Short: its lines, then the track's word
        from .layers.transmission import LIT, WORDS, ShortText
        from .render import clip_range
        first, end = clip_range(cfg, ctx.f)
        lines = [x.strip() for x in cfg.caption.split("|") if x.strip()]
        r.overlays.append(ShortText(ctx, first, end, lines, WORDS[LIT.get(k, 0)]))


def protocol(r, switches):
    """WORKOUT PROTOCOLS: the hero cover on a gym display (layers/protocol.py): the set-timer ring, the heart
    monitor, the board (HR, REP, SET), the song's command words and one set piece per track number."""
    from .layers.protocol import COVERS, TRACKS, Board, Crew, Gym, Pulse, Ring, Shout, Song
    ctx, cfg = r.ctx, r.ctx.cfg
    num = re.match(r"\d+", Path(cfg.audio).stem)
    k = int(num[0]) if num else 1
    song = Song(ctx, k)
    r.bg = Gym(ctx, song, cfg.bg)
    if k == 12 and cfg.bg:  # the other heroes, from the same folder
        folder = Path(cfg.bg).parent
        piece = Crew(ctx, song, [folder / n for t, n in COVERS.items() if t not in (12, 13) and (folder / n).exists()])
    else:
        piece = TRACKS.get(k, TRACKS[1])(ctx, song)
    neon = [Ring(ctx, song), Pulse(ctx, song)] + ([piece] if hasattr(piece, "draw") else [])
    r.looks, r.look_of[:] = [(neon, [], 0.0)], 0
    hook = [o for o in r.overlays if type(o).__name__ == "Caption"]                 # a Short's --caption stays on top
    r.overlays = ([piece] if hasattr(piece, "overlay") else []) + [Board(ctx, song), Shout(ctx, song, seed=cfg.seed)] + hook


def fiction(r, switches):
    """COMPLETE FICTION: the cover on a dark blur of itself (layers/fiction.py), the tag decoding in, the song's
    lines surfacing, a signal line and grain, and one impossible thing per track number. The First Morning (10)
    drops the signal and grain: nothing unusual happens. The Epilogue (11) turns through every cover."""
    from .layers.fiction import ECHOES, TRACKS, Book, Echo, Pages, Tag
    from .layers.protocol import Gym, Song
    from .layers.transmission import Grain
    from .layers.waveform import Waveform
    ctx, cfg = r.ctx, r.ctx.cfg
    num = re.match(r"\d+", Path(cfg.audio).stem)
    k = int(num[0]) if num else 1
    song = Song(ctx, k)
    piece = TRACKS.get(k, TRACKS[1])(ctx, song)
    if k == 11 and cfg.bg:
        r.bg = piece.pages = Pages(ctx, song, Path(cfg.bg).parent)
    else:
        r.bg = Gym(ctx, song, cfg.bg)
    if song.portrait:
        signal = Waveform(ctx, y=0.77, amp=0.02, width=2.0, x0=0.06, x1=0.94)
    else:
        x0, _, x1, _ = song.left
        signal = Waveform(ctx, y=0.48, amp=0.05, width=2.0, x0=(x0 + 0.1 * (x1 - x0)) / ctx.W, x1=(x0 + 0.92 * (x1 - x0)) / ctx.W)
    neon = ([signal] if k != 10 else []) + ([piece] if hasattr(piece, "draw") else [])
    r.looks, r.look_of[:] = [(neon, [], 0.0)], 0
    hook = [o for o in r.overlays if type(o).__name__ == "Caption"]                 # a Short's --caption stays on top
    grain = [Grain(ctx, seed=cfg.seed)] if k != 10 else []
    r.overlays = grain + [piece, Tag(ctx, song, k), Echo(ctx, song, ECHOES.get(k, []))] + hook


def blackwater(r, switches):
    """SUMMER OF '88: each song a home-video tape from one summer (layers/blackwater.py): the cover on a warm
    blur of itself, the camcorder's display and date stamp, typed lyric lines and one set piece per track."""
    from .layers.blackwater import LINES, TRACKS, Tag, Tape, Typed
    from .layers.protocol import Gym, Song
    ctx, cfg = r.ctx, r.ctx.cfg
    num = re.match(r"\d+", Path(cfg.audio).stem)
    k = int(num[0]) if num else 1
    song = Song(ctx, k)
    r.bg = Gym(ctx, song, cfg.bg)
    piece = TRACKS.get(k, TRACKS[1])(ctx, song)
    r.looks, r.look_of[:] = [([piece] if hasattr(piece, "draw") else [], [], 0.0)], 0
    hook = [o for o in r.overlays if type(o).__name__ == "Caption"]                 # a Short's --caption stays on top
    r.overlays = [Tape(ctx, song, k), piece, Tag(ctx, song, k), Typed(ctx, song, LINES.get(k, []))] + hook


def velvet(r, switches):
    """VELVET GALAXY (Duskglass): every song a level of a two-player space game (layers/velvet.py): the cover
    in its square, cut out where she stands free, cockpit screens with the HUD, one game mechanic per level."""
    from .layers.protocol import Song
    from .layers.velvet import Hud, Level, Scene
    ctx, cfg = r.ctx, r.ctx.cfg
    num = re.match(r"\d+", Path(cfg.audio).stem)
    level = Level(ctx, Song(ctx, int(num[0]) if num else 1), int(num[0]) if num else 1)
    r.bg = Scene(ctx, level, cfg.bg)
    r.looks, r.look_of[:] = [([], [], 0.0)], 0
    hook = [o for o in r.overlays if type(o).__name__ == "Caption"]                 # a Short's --caption stays on top
    r.overlays = [Hud(ctx, level)] + hook


def truenorth(r, switches):
    """TRUE NORTH (North Arrow): every song a region of a pixel hero's journey north (layers/truenorth.py): the
    cover in its square, the distance and compass on the left, the inventory of acoustic voices on the right."""
    from .layers.protocol import Song
    from .layers.truenorth import Hud, Level, Scene, track_of
    ctx, cfg = r.ctx, r.ctx.cfg
    n = track_of(cfg.audio)
    level = Level(ctx, Song(ctx, n), n)
    r.bg = Scene(ctx, level, cfg.bg)
    r.looks, r.look_of[:] = [([], [], 0.0)], 0
    hook = [o for o in r.overlays if type(o).__name__ == "Caption"]                 # a Short's --caption stays on top
    r.overlays = [Hud(ctx, level)] + hook


def encounters(r, switches):
    """ALIEN ENCOUNTERS (North Arrow, Space Velocity vol 2): every song a MISSION LOG on an 80s cockpit display
    (layers/encounters.py): the cover as the window, one story gauge on the left, the call dots and signal right."""
    from .layers.encounters import setup
    setup(r)


def keepup(r, switches):
    """KEEP UP (Shorts): the protocol display as a follow-along challenge, the ring and heart line kept, the
    board, words and set piece swapped for the move, the flashes and the count (layers/protocol.py KeepUp)."""
    from .layers.protocol import KeepUp
    protocol(r, switches)
    song = next(o.song for o in r.overlays if type(o).__name__ == "Board")
    r.looks = [([l for l in r.looks[0][0] if type(l).__name__ in ("Ring", "Pulse")], [], 0.0)]
    r.overlays = [KeepUp(r.ctx, song)]


BUSY = {"trail": (0.72, 0.85), "beat_zoom": (0.035, 0.055), "rate": (0.7, 1.4), "auto": (16, 24)}
CALM = {"trail": (0.66, 0.74), "beat_zoom": (0.022, 0.032), "rate": (0.3, 0.45), "auto": (28, 34)}

THEMES = {
    "dragon-coin": Theme(
        looks=["neon", "bars", "wave", "rings", "tunnel", "aurora", "peaks", "stacks"],
        calm_looks=["neon", "circle", "rings", "aurora", "peaks", "stacks"],
        style=BUSY, calm_style=CALM, set_pieces=dragon_coin),
    "space": Theme(
        looks=["orbit", "warp", "rings", "tunnel", "aurora", "peaks"],
        calm_looks=["orbit", "rings", "aurora", "peaks"],
        style={"trail": (0.76, 0.88), "beat_zoom": (0.03, 0.045), "rate": (0.8, 1.2), "auto": (18, 26)},
        calm_style={"trail": (0.7, 0.8), "beat_zoom": (0.02, 0.03), "rate": (0.5, 0.7), "auto": (28, 34)},
        set_pieces=space, decode_title=True, start_looks=["orbit", "warp"], colors="#5cf2ff,#3a7bff,#b44dff,#2a1a6e"),
    "story": Theme(
        looks=["neon"], calm_looks=["neon"], style=BUSY, calm_style=CALM, set_pieces=story, images=False,
        colors="#5cf2ff,#3a7bff,#b44dff,#2a1a6e"),
    "phonk": Theme(
        looks=["minimal", "wave", "rings", "circle"], calm_looks=["minimal", "wave", "circle"],
        style={"trail": (0.6, 0.7), "beat_zoom": (0.06, 0.08), "rate": (1.0, 1.0), "auto": (16, 24)},
        calm_style={"trail": (0.55, 0.65), "beat_zoom": (0.04, 0.05), "rate": (1.0, 1.0), "auto": (24, 30)},
        set_pieces=phonk, start_looks=["minimal", "wave"], bg_blur=0.0, bg_dim=0.8,
        colors="#b44dff,#7a5cff,#ff4d6d,#2a1040"),
    "voyage": Theme(
        looks=["gargantua", "minimal", "wave", "rings"], calm_looks=["gargantua", "minimal", "wave"],
        style={"trail": (0.6, 0.7), "beat_zoom": (0.05, 0.07), "rate": (1.0, 1.0), "auto": (18, 26)},
        calm_style={"trail": (0.55, 0.65), "beat_zoom": (0.035, 0.045), "rate": (1.0, 1.0), "auto": (26, 32)},
        set_pieces=voyage, start_looks=["gargantua", "minimal"], bg_blur=0.0, bg_dim=0.65,
        colors="#ffd9a0,#c58cff,#6f7dff,#2a1040"),
    "devil": Theme(
        looks=["sunburst", "circle", "bars", "rings", "wave"], calm_looks=["sunburst", "circle", "rings"],
        style={"trail": (0.55, 0.65), "beat_zoom": (0.03, 0.045), "rate": (1.0, 1.0), "auto": (18, 26)},
        calm_style={"trail": (0.5, 0.6), "beat_zoom": (0.02, 0.03), "rate": (1.0, 1.0), "auto": (26, 32)},
        set_pieces=devil, start_looks=["sunburst"], bg_blur=4.0, bg_dim=0.55,
        font=next((p for p in POSTER_FONTS if Path(p).exists()), None),
        colors="#d9622b,#d9a441,#f2e6c9,#6b1f2e"),
    "transmission": Theme(
        looks=["circle"], calm_looks=["circle"],
        style={"trail": (0.5, 0.6), "beat_zoom": (0.0, 0.0), "rate": (1.0, 1.0), "auto": (0, 0)},
        calm_style={"trail": (0.45, 0.55), "beat_zoom": (0.0, 0.0), "rate": (1.0, 1.0), "auto": (0, 0)},
        set_pieces=transmission, bg_blur=0.0, bg_dim=1.0, colors="#c8e6ff,#78dcff,#ffbe6e,#b4cdff"),
    "protocol": Theme(
        looks=["circle"], calm_looks=["circle"],
        style={"trail": (0.5, 0.6), "beat_zoom": (0.0, 0.0), "rate": (1.0, 1.0), "auto": (0, 0)},
        calm_style={"trail": (0.45, 0.55), "beat_zoom": (0.0, 0.0), "rate": (1.0, 1.0), "auto": (0, 0)},
        set_pieces=protocol, bg_blur=0.0, bg_dim=1.0, colors="#36e0ff,#ff3fa4,#ffd166,#1a1030"),
    "fiction": Theme(
        looks=["circle"], calm_looks=["circle"],
        style={"trail": (0.55, 0.65), "beat_zoom": (0.0, 0.0), "rate": (1.0, 1.0), "auto": (0, 0)},
        calm_style={"trail": (0.55, 0.65), "beat_zoom": (0.0, 0.0), "rate": (1.0, 1.0), "auto": (0, 0)},
        set_pieces=fiction, bg_blur=0.0, bg_dim=1.0, colors="#6e96ff,#b48cff,#deba78,#140c2a"),
    "blackwater": Theme(
        looks=["circle"], calm_looks=["circle"],
        style={"trail": (0.55, 0.65), "beat_zoom": (0.0, 0.0), "rate": (1.0, 1.0), "auto": (0, 0)},
        calm_style={"trail": (0.55, 0.65), "beat_zoom": (0.0, 0.0), "rate": (1.0, 1.0), "auto": (0, 0)},
        set_pieces=blackwater, bg_blur=0.0, bg_dim=1.0, colors="#ff9a3c,#f6e8cd,#ff3c32,#1a1020"),
    "velvet": Theme(
        looks=["circle"], calm_looks=["circle"],
        style={"trail": (0.5, 0.5), "beat_zoom": (0.0, 0.0), "rate": (1.0, 1.0), "auto": (0, 0)},
        calm_style={"trail": (0.5, 0.5), "beat_zoom": (0.0, 0.0), "rate": (1.0, 1.0), "auto": (0, 0)},
        set_pieces=velvet, bg_blur=0.0, bg_dim=1.0, colors="#ff50c8,#5ae6ff,#ffbe5a,#0a0616"),
    "truenorth": Theme(
        looks=["circle"], calm_looks=["circle"],
        style={"trail": (0.5, 0.5), "beat_zoom": (0.0, 0.0), "rate": (1.0, 1.0), "auto": (0, 0)},
        calm_style={"trail": (0.5, 0.5), "beat_zoom": (0.0, 0.0), "rate": (1.0, 1.0), "auto": (0, 0)},
        set_pieces=truenorth, bg_blur=0.0, bg_dim=1.0, colors="#ffc846,#e13232,#3cc8be,#080a18"),
    "encounters": Theme(
        looks=["circle"], calm_looks=["circle"],
        style={"trail": (0.5, 0.5), "beat_zoom": (0.0, 0.0), "rate": (1.0, 1.0), "auto": (0, 0)},
        calm_style={"trail": (0.5, 0.5), "beat_zoom": (0.0, 0.0), "rate": (1.0, 1.0), "auto": (0, 0)},
        set_pieces=encounters, decode_title=True, bg_blur=0.0, bg_dim=1.0, colors="#6effaa,#5adcff,#ff963c,#05061a"),
    "keepup": Theme(
        looks=["circle"], calm_looks=["circle"],
        style={"trail": (0.5, 0.6), "beat_zoom": (0.0, 0.0), "rate": (1.0, 1.0), "auto": (0, 0)},
        calm_style={"trail": (0.45, 0.55), "beat_zoom": (0.0, 0.0), "rate": (1.0, 1.0), "auto": (0, 0)},
        set_pieces=keepup, bg_blur=0.0, bg_dim=1.0, colors="#36e0ff,#ff3fa4,#ffd166,#1a1030"),
    "plain": Theme(
        looks=["neon", "bars", "wave", "rings", "tunnel", "aurora", "peaks"],
        calm_looks=["neon", "circle", "rings", "aurora", "peaks"],
        style=BUSY, calm_style=CALM),
}
