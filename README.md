# SongVisualizer: music visualizer and interactive Shorts

Turn a song (WAV) into a **YouTube-ready music visualizer** (1080p MP4, H.264 + AAC 320k) or into an **optical-illusion Short** timed to the song's drop. Python, free, no GPU.

## The illusion Shorts

A normal visualizer clip gets ignored. These ask the viewer to do something, and the payoff lands on the drop:

| Short | The viewer | On the drop |
|---|---|---|
| `songviz.stare` | stares at a dot while a ring closes | the screen goes grey and the afterimage paints the picture back in its opposite colours |
| `songviz.warp` | stares at the centre of a turning spiral | the spiral freezes and seems to turn the other way (motion aftereffect) |
| `songviz.whichway` | watches a planet of dots and picks a direction | one side lights up, then the other: it was both (kinetic depth) |
| `songviz.message` | watches uniform noise | a word appears that exists only in motion; pause and it is gone |
| `songviz.route` | picks route A or B | the chosen route fills the screen; "comment A or B" is built in |
| `songviz.chest` | picks one of three chests | all lids open; one lets a dragon out |

<table><tr>
<td align="center"><img src="docs/stare-test.gif" width="240" alt="Stare Test: a dot on an inverted photo, then grey, then the afterimage shows the real colours"><br><b>Stare Test</b><br>stare, then the grey screen shows the photo's real colours</td>
<td align="center"><img src="docs/warp-test.gif" width="240" alt="Warp Test: a turning spiral that freezes on the drop and seems to turn the other way"><br><b>Warp Test</b><br>the spiral freezes on the drop and seems to turn back</td>
</tr></table>

```bash
python -m songviz.stare song.wav photo.jpg --drop 114.3 --out short.mp4 --payoff "almost there"
python -m songviz.warp song.wav art.jpg --drop 64.5 --out short.mp4
```

`--drop` is the second the payoff lands on. Get it from any structure analysis, or listen. Every Short is 1080×1920, never uses a full stop in its text, and has `--reel NAME` for a streaming-badge version. Each module's docstring lists its options (`python -m songviz.stare --help`).

## The visualizer

Videos that react to the music:

The visuals react to the music:

- A **circular spectrum** ring that pulses on every kick drum, with your cover art in the center
- **Particles** flying outward that speed up on the beat
- A glowing **waveform**, classic **spectrum bars**, and a neon bloom on everything
- An optional **background image**, **title / artist** text, and a **progress bar**

## Install (one time)

You need Python 3.10 or newer. ffmpeg is downloaded automatically by `imageio-ffmpeg`, so you don't have to install it yourself.

```bash
git clone https://github.com/pasipohjanjousi/songviz-illusion-shorts.git
cd songviz-illusion-shorts
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Make a video

```bash
# Simplest: the title is the file name without its track number, the output is my_song.mp4 next to it
python -m songviz my_song.wav

# With cover art as the background, plus title and artist
python -m songviz my_song.wav --bg cover.jpg --title "Night Drive" --artist "Your Band"

# One fixed look, no progress bar or BPM/key
python -m songviz my_song.wav --preset circle --auto 0 --no-timeline --no-info

# Quick 15-second test render while you tune the look
python -m songviz my_song.wav --bg cover.jpg --preview 15

# A whole album: every audio file in the folder becomes a video
python -m songviz album/ --out videos/ --artist "Your Band"
```

The defaults: colours from the song's cover, the album cover
(the loose image in the folder, e.g. `Dragon Coin.png`) as intro, outro and corner badge, 96 bands,
progress bar, looks that change about every 20 s, and BPM/key under the artist. So this:

```bash
python -m songviz "02 - Dungeon Boogie.wav"
```

is the same as spelling it all out (quote file names that contain spaces):

```bash
python -m songviz "02 - Dungeon Boogie.wav" --title "Dungeon Boogie" --artist "Your Band" \
    --colors cover --bg-dim 0.45 --bg-blur 10 --beat-zoom 0.045 \
    --bands 96 --timeline --auto 20 --info --album "Dragon Coin.png"
```

**Tip:** if a picture has the same name as the song (`my_song.wav` + `my_song.jpg`), it is used as the background automatically. This is handy for batch renders.

## Looks (`--preset`)

| preset | what you get |
|---|---|
| `neon` *(default)* | background, particles, circular spectrum with cover art, waveform, title |
| `circle` | background and circular spectrum only (clean) |
| `bars` | classic bottom spectrum bars with peak caps and reflection, plus particles |
| `wave` | big full-width oscilloscope waveform with particles |
| `minimal` | background, thin waveform, title and progress bar |
| `rings` | concentric neon arcs, each following its own slice of the spectrum, rotating in opposite directions |
| `tunnel` | hexagons flying out of the centre, faster when the music is busy |
| `aurora` | northern-lights curtains rising from the lower third, one per frequency slice |
| `peaks` | a 3D triangle-mesh landscape: bass in the middle, highs at the rim, peaks rise into a mountain |
| `stacks` | the spectrum as stacks of gold coins, with a floating coin as each peak cap |
| `orbit` | the song cover wrapped on a turning, lit planet with an atmosphere and moons orbiting in time with the bars |
| `warp` | a full-screen hyperspace star field that speeds up with the music |
| `sunburst` | the old record-sleeve ray burst, each ray following a slice of the spectrum, flaring on the backbeat (2 and 4) |

You can also mix layers yourself:
`--layers background,particles,bars,wave,text,timeline` (available layers: `background, particles, ring, bars, wave, rings, tunnel, aurora, peaks, stacks, planet, warpfield, sunburst, text, timeline`).

## Themes (`--theme`)

A theme bundles an album's looks, style ranges and special effects.

| theme | what you get |
|---|---|
| `dragon-coin` *(default)* | gold coins raining, bouncing and piling up; drop bursts; dragon breath on the biggest drop; coin flips at look changes |
| `space` | warp stars with a hyperspace jump on the biggest drop, supernova shockwaves on the other drops, comets on strong kicks, constellations drawing themselves, a planet look, a HUD frame that draws itself in and ticks with the beat, the title decoding from glyphs (again at each look change), and iris wipes at look changes |
| `story` | pure motion graphics for Shorts, no pictures: a new scene every 2 bars (reticle wake-up, wireframe planet and orbit, the `--caption` as kinetic type, a course plot, the title in chrome). The cover only lends its colours. `--story dragon` swaps in a dungeon quest (a coin drop, a stone door between torches, a coin flip, a dungeon map lighting up, the title in gold). Best as a 12-bar loop: `--short --start drop --loop --preview 22` |
| `devil` | a worn 1950s record sleeve: the sunburst look, cigarette smoke instead of particles, a cream-and-ink print grade with grain and the frame knocked down on every backbeat, comic beatbox words (TSS-KA, BOOM, KA-BOOM! on drops), DEVIL vs SOUL needle meters (highs against low mids) and Cooper Black type. Finds covers in a sibling `Images/` folder (`Audio/` + `Images/` layout) |
| `transmission` | one look per song from its track number: the cover on a stage brought to life by its own layer, a voice line, grain and the EP's sentence along the bottom; Shorts get their `--caption` lines one by one |
| `protocol` | Workout Protocols: the hero cover on a gym display, a set-timer ring, a heart-rate trace and board (HR, REP, SET), command words slammed in on the beat, and one set piece per track number (countdown fuse, EMOM clock, rev counter, burn meter…) |
| `keepup` | follow-along challenge Shorts on the `protocol` display: "SQUAT ON EVERY FLASH" (one move per track), a flash and a count on every rep from the drop, an end card asking how many you got. Use with `--short --start drop --preview 30` |
| `fiction` | Complete Fiction: the cover on a dark blur of itself, the album tag decoding in from static, lyric lines surfacing, a signal line and grain, and one impossible thing per track number (floor 13, a clock stuck at 4:03, an archive clock running early…); track 11 turns through every cover |
| `blackwater` | Summer of '88: each song a home-video tape: camcorder display (PLAY, tape counter, a date stamp on one Friday of summer 1988 per song), scanlines, a light leak, a tracking glitch on drops, typed lyric lines, and one set piece per track number (the summer rules, Player Five's high score, the radio dial at 12:17, a developing Polaroid…) |
| `plain` | the looks only, no special effects |

The album themes (`protocol`, `keepup`, `fiction`, `blackwater`) pick their set piece from the track number at the start of the file name, keep their readouts clear of the Shorts feed's buttons and caption in `--short`, and list each track's cover in a `COVERS` table in their layer file.

Song twists for the space theme, added with `--fx` (comma list, e.g. `--fx glitch,bloom`):

| twist | what it does |
|---|---|
| `route` | a navigation route draws itself across the screen over the whole song, with a ship marker and waypoint readouts |
| `glitch` | signal glitches on strong kicks and drops: sliding slices, RGB split, scanlines, stray readouts |
| `bloom` | neon rose-curve flowers opening on drops (big) and every 8 bars (small) |
| `fracture` | jagged cracks shoot out from the centre on drops, shards tumble away |
| `blackhole` | the planet becomes a black hole with an accretion disk; the warp stars fall inward |
| `converge` | each bar, lines draw in from the edges and meet in the centre on the next downbeat |

## All options

| option | default | description |
|---|---|---|
| `-o, --out` | next to the song | output `.mp4` (or a folder for batch mode) |
| `-p, --preset` | `random` | the starting look (see the table above); `random` lets the style seed pick |
| `--title` | file name | title text; a leading track number like `02 - ` is dropped (`--title ""` hides it) |
| `--artist` | none | artist line under the title |
| `--bg` | `<song>.jpg/.png` | background image or looping video clip (`.mp4/.mov/.webm/.gif`...); it gets blurred and dimmed |
| `--cover` | the `--bg` image | image shown inside the ring |
| `--album` | `auto` | album cover: 4 s intro that shrinks into the ring, outro on the last kick 5.5–12 s before the end (room for YouTube end screens), and a small corner badge (`--no-badge` hides it). `auto` uses the one image in the song folder that isn't a song's cover; `--album none` turns it off |
| `--coins` | on | Dragon Coin theme: gold coins rain on kicks, bounce on the floor and burst out of the ring on the song's drops (`--no-coins` turns them off) |
| `--pile` | on | coins that come to rest stay, building a treasure pile along the bottom over the song (`--no-pile`) |
| `--coin-rate` | 0.7–1.4 | how many coins rain per kick (relative); picked by the style seed unless given |
| `--seed` | from file name | style seed: picks the starting look, look order, trail, beat zoom, coin amount and the coins' and flame's paths. The same song always renders the same way; another number rolls a new style |
| `--theme` | `dragon-coin` | theme pack, see Themes above |
| `--calm` | off | stylish and uncluttered: only the cleaner looks (neon, circle, rings, aurora, peaks, stacks) changing every ~30 s, about a third of the coins, half the particles, gentler zoom and flashes |
| `--breath` | on | dragon fire sweeps across the screen on the song's biggest drop (`--no-breath`) |
| `--flip` | on | a giant coin flip hides each `--auto` look switch: album art at the cut, polished gold on the way in and out (`--no-flip`) |
| `--colors` | `cover` | neon colours taken from each song's cover (gold/amber/purple/deep purple `#ffd54a,#ff9f1c,#9d4dff,#5b1a9e` when there's no cover), or your own, e.g. `--colors "#ffb000,#ff3c00"` |
| `--bg-blur` / `--bg-dim` | `10` / `0.45` | background blur (0 = sharp) and brightness (0–1) |
| `--beat-zoom` | 0.035–0.055 | how much the background punches in on kicks (0 = off); picked by the style seed unless given |
| `--trail` | 0.72–0.85 | motion trails on particles, ring and waveform: how much of the last frame stays (0 = off, must be below 1); picked by the style seed unless given |
| `--bands` | `96` | number of spectrum bands |
| `--timeline` | on | progress bar with elapsed and total time (`--no-timeline` hides it) |
| `--info` | on | show the detected BPM and key under the artist, e.g. `112 BPM · F MINOR` (`--no-info` hides it) |
| `--bpm` / `--key` | detected | the BPM and key to show, when detection gets them wrong, e.g. `--bpm 148 --key "G minor"` |
| `--auto [SECONDS]` | 16–24 | switch between looks about every SECONDS, each switch landing on a kick (`--auto 0` keeps one look); picked by the style seed unless given |
| `--font` | system font | path to a `.ttf`/`.otf` font for the text |
| `--fps` | `30` | 24/25/30/50/60 |
| `--size` | `1920x1080` | e.g. `2560x1440` or `3840x2160` for 1440p/4K |
| `--short` | off | vertical 1080x1920 for YouTube Shorts / Reels (Shorts max 3 min: add `--preview 180` for longer songs) |
| `--crf` | `18` | video quality (lower = better and bigger files) |
| `--preview N` | – | render only the first N seconds |
| `--start` | – | start the clip this many seconds in, or `drop` for 0.5 s before the song's biggest drop that leaves room for the clip. A YouTube Short: `--short --start drop --loop --no-timeline --caption "POV: ..."` |
| `--loop` | off | with `--start`: whole bars (~24 s, or `--preview`), end blended into the start so the Short loops with no jump |
| `--caption` | – | with `--start`: a big text hook for the first ~3 s of the clip |
| `-j, --workers` | all cores | number of parallel render processes |

Input can be WAV (16/24/32-bit float), FLAC, AIFF, OGG or MP3 (WAV/FLAC give the best quality, since the video gets a fresh AAC encode). Rendering at 1080p30 takes about twice the song's length on a 4-core machine (a 4-minute song takes about 8 minutes). Use `--preview` while experimenting.

## Uploading to YouTube

The output already uses YouTube's recommended upload settings: H.264 High profile, yuv420p, a keyframe every 2 s, AAC-LC 48 kHz at 320 kbps, and `faststart`. Upload the `.mp4` as it is. For the best video quality on YouTube, consider rendering at `--size 2560x1440`, because YouTube gives 1440p+ uploads a higher-bitrate codec.

Thumbnails (1280×720) for every rendered song, plus one for the full album:

```
python -m songviz.thumbs "songs folder" "videos folder" --style neon --at 09=12
```

`--style gold` (default) or `neon` (chrome cyan-to-magenta lettering) sets the title look. The frame is picked automatically just after each song's second-strongest drop; `--at NN=SECONDS` picks track NN's frame yourself.

## How it works

1. `songviz/audio.py` analyses the song once. For every video frame it computes a 64-band log-frequency spectrum (with fast-attack/slow-release smoothing and peak caps), a kick-drum envelope (onset detection on the 20–150 Hz band), loudness, and a waveform snippet.
2. `songviz/render.py` draws each frame with Pillow. The neon layers go on a separate canvas that gets a two-scale blur ("bloom") and is added on top of the background.
3. The song is split into chunks that render in parallel, each piped into its own ffmpeg process. The chunks are then joined and the original audio is muxed in.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```
