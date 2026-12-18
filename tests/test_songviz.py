import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from songviz.__main__ import main
from songviz.audio import WAVE_POINTS, analyze
from songviz.ffmpeg import ffmpeg_exe
from songviz.palette import DEFAULT_COLORS, Palette, parse_color
from songviz.presets import PRESETS
from songviz.render import Config, FrameRenderer

from make_test_song import make_plucks, make_song

FPS = 30


@pytest.fixture(scope="module")
def song(tmp_path_factory):
    path = tmp_path_factory.mktemp("audio") / "Test_Song.wav"
    kicks = make_song(path, seconds=6.0)
    return path, kicks


@pytest.fixture(scope="module")
def feats(song):
    return analyze(song[0], fps=FPS)


def probe(path: Path) -> str:
    return subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                          capture_output=True, text=True).stderr


def test_feature_shapes(feats):
    n = feats.n_frames
    assert n == 6 * FPS
    assert feats.spectrum.shape == (n, 64)
    assert feats.peaks.shape == (n, 64)
    assert feats.wave.shape == (n, WAVE_POINTS)
    assert feats.beat.shape == feats.rms.shape == feats.tau.shape == (n,)
    assert 0 <= feats.spectrum.min() and feats.spectrum.max() <= 1
    assert (feats.peaks >= feats.spectrum - 1e-6).all()
    assert (np.diff(feats.tau) > 0).all()


def test_beats_match_kicks(song, feats):
    _, kicks = song
    expected = (kicks * FPS).astype(int)
    found = feats.beat_frames
    assert len(found) == len(expected)
    assert np.abs(found - expected).max() <= 1


def test_spectrum_follows_sweep(feats):
    # The lead sweeps 300 Hz → 4.8 kHz, so the loudest mid/high band should move up over time.
    mids = feats.spectrum[:, 16:]
    early = mids[FPS // 2:FPS].mean(axis=0).argmax()
    late = mids[-FPS:-FPS // 2].mean(axis=0).argmax()
    assert late > early


def test_palette():
    assert parse_color("#fff") == (255, 255, 255)
    p = Palette("#ff0000,#0000ff")
    c = p.at(np.array([0.0, 0.5]), 0.0)
    assert tuple(c[0].astype(int)) == (255, 0, 0)
    assert tuple(c[1].astype(int)) == (0, 0, 255)


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_every_preset_renders(song, feats, preset):
    cfg = Config(audio=song[0], out=Path("unused.mp4"), preset=preset, title="T", artist="A",
                 timeline=True, width=640, height=360)
    fr = FrameRenderer(cfg, feats)
    frame = fr.render(int(feats.beat_frames[3]))
    assert frame.size == (640, 360) and frame.mode == "RGB"
    assert np.asarray(frame).mean() > 5  # not black


def test_cli_end_to_end(song, tmp_path):
    out = tmp_path / "out.mp4"
    rc = main([str(song[0]), "-o", str(out), "--preview", "3", "--size", "640x360", "-j", "2",
               "--artist", "Tester", "--timeline"])
    assert rc == 0 and out.exists()
    info = probe(out)
    assert re.search(r"Video: h264.*yuv420p.*640x360", info)
    assert "Audio: aac" in info
    h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info).groups()
    assert abs(int(h) * 3600 + int(m) * 60 + float(s) - 3.0) < 0.1


def test_cli_rejects_bad_input(tmp_path):
    assert main([str(tmp_path / "missing.wav")]) == 2
    assert main([str(tmp_path), "--layers", "lasers"]) == 2


def test_background_drift_stays_in_bounds():
    # Regression: pan drift exceeded the zoom margin after ~10 s -> "box offset can't be negative".
    from types import SimpleNamespace
    from songviz.layers.background import Background
    n = 60 * FPS
    ctx = SimpleNamespace(W=160, H=90, fps=FPS, f=SimpleNamespace(beat=np.zeros(n)), cfg=SimpleNamespace(beat_zoom=0.0))
    bg = Background.__new__(Background)
    bg.ctx, bg.frames, bg.video = ctx, [Image.new("RGB", (160, 90))], None
    for i in range(0, n, 7):
        bg.render(i)


def test_trail_warmup_matches_sequential(song, feats):
    # Chunks start mid-song; the warm-up replay must give the same frame as rendering in order.
    cfg = Config(audio=song[0], out=Path("unused.mp4"), preset="neon", width=320, height=180)
    i = int(feats.beat_frames[3])
    seq = FrameRenderer(cfg, feats)
    for j in range(i + 1):
        a = seq.render(j)
    b = FrameRenderer(cfg, feats).render(i)
    assert np.array_equal(np.asarray(a), np.asarray(b))
    off = FrameRenderer(Config(audio=song[0], out=Path("unused.mp4"), preset="neon", width=320, height=180,
                               trail=0.0), feats).render(i)
    assert not np.array_equal(np.asarray(a), np.asarray(off))  # trails actually change the frame


def test_bpm_and_key(feats):
    from songviz.audio import detect_key
    assert abs(feats.bpm - 120) < 2  # test song: a kick every 0.5 s
    sr = 22050
    t = np.arange(4 * sr) / sr
    chord = sum(np.sin(2 * np.pi * f * t) for f in (220.0, 261.63, 329.63, 110.0))  # A, C, E + A bass
    assert detect_key(chord.astype(np.float32), sr) == "A minor"


def test_video_background_loops_and_seeks(song, tmp_path):
    from songviz.layers.background import VideoFrames
    clip = tmp_path / "bg.mp4"
    subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=duration=2:size=320x180:rate=30",
                    "-pix_fmt", "yuv420p", str(clip)], check=True)
    seq = VideoFrames(clip, 160, 90, FPS, 0)
    frames = [seq.frame(i).astype(int) for i in range(75)]           # 2.5 s: wraps past the 2 s clip
    jump = VideoFrames(clip, 160, 90, FPS, 0)
    for i in (10, 70):                                                # random access, like a new render chunk
        assert np.abs(jump.frame(i).astype(int) - frames[i]).mean() < 3
    assert np.abs(frames[65] - frames[5]).mean() < 3                  # looped
    # And a full render with it as the background.
    out = tmp_path / "v.mp4"
    assert main([str(song[0]), "--bg", str(clip), "--preset", "neon", "--size", "320x180",
                 "--preview", "1", "-j", "2", "-o", str(out)]) == 0
    assert "Video: h264" in probe(out)


def test_auto_mode_switches_on_kicks(song, feats):
    from songviz.render import auto_schedule
    sched = auto_schedule(feats, 1.5, 7)
    assert sched[0] == (0, 0) and len(sched) >= 3
    starts, looks = zip(*sched)
    assert list(starts) == sorted(set(starts))
    assert all(a != b for a, b in zip(looks, looks[1:]))
    assert len(set(looks[:7])) == min(7, len(looks))  # every look before any repeats
    assert all(s in set(feats.beat_frames.tolist()) for s in starts[1:])
    # Rendering across a switch: jumping in must still match rendering in order.
    cfg = Config(audio=song[0], out=Path("unused.mp4"), width=320, height=180, auto=1.5)
    fr = FrameRenderer(cfg, feats)
    i = starts[1] + 3
    for j in range(i + 1):
        a = fr.render(j)
    b = FrameRenderer(cfg, feats).render(i)
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_title_drops_track_number():
    from songviz.__main__ import title_from_filename as tf
    assert tf(Path("02 - Dungeon Boogie.wav")) == "Dungeon Boogie"
    assert tf(Path("01- Coin Drop.wav")) == "Coin Drop"
    assert tf(Path("03. Night_Drive.wav")) == "Night Drive"
    assert tf(Path("22 Acacia Avenue.wav")) == "22 Acacia Avenue"  # no separator: part of the title
    assert tf(Path("1999.wav")) == "1999"
    assert tf(Path("03 Dancing Rings.wav")) == "Dancing Rings"         # zero-padded track number


def test_preview_is_an_exact_excerpt(song, feats):
    part = analyze(song[0], fps=FPS, max_seconds=2.0)
    n = part.n_frames
    assert n == 2 * FPS and part.duration == feats.duration
    assert np.array_equal(part.spectrum, feats.spectrum[:n]) and np.array_equal(part.beat, feats.beat[:n])
    assert list(part.beat_frames) == list(feats.beat_frames)  # whole-song kicks: outro/auto timing stays exact
    assert part.bpm == feats.bpm


def test_bpm_key_override(song, tmp_path):
    from songviz.render import render_video
    f = analyze(song[0], fps=FPS)
    cfg = Config(audio=song[0], out=tmp_path / "o.mp4", bpm=148, key="G minor", preview=1, width=320, height=180)
    render_video(cfg, f)
    assert f.bpm == 148 and f.key == "G minor"
    with pytest.raises(SystemExit):
        main([str(song[0]), "--bpm", "5"])


def test_mp3_input(song, tmp_path):
    mp3 = tmp_path / "song.mp3"
    subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-i", str(song[0]), "-t", "3", str(mp3)], check=True)
    out = tmp_path / "album"
    assert main([str(tmp_path), "--out", str(out), "--preview", "1", "--size", "320x180", "-j", "1"]) == 0
    assert (out / "song.mp4").exists()


def test_flash_leaves_text_steady(song, feats):
    cfg = Config(audio=song[0], out=Path("unused.mp4"), preset="neon", title="T", artist="Steady",
                 width=640, height=360, auto=0)
    fr = FrameRenderer(cfg, feats)
    i = int(next(b for b in feats.beat_frames if b > 2.5 * FPS))  # a kick after the title fade-in
    assert feats.beat[i] > 0.4 and cfg.preset_opts()["flash"] > 0
    text = fr.overlays[0]
    a = np.asarray(text.alpha)
    ys, xs = np.nonzero(a == 255)
    frame = np.asarray(fr.render(i))
    patch = np.asarray(text.rgb)
    got = frame[ys + text.pos[1], xs + text.pos[0]]
    assert np.array_equal(got, patch[ys, xs])  # opaque text pixels are exactly the text colour


def test_beats_without_kick_drum(tmp_path):
    # Acoustic/ambient material: plucked notes, no kick. Onsets still register as beats.
    path = tmp_path / "plucks.wav"
    hits = make_plucks(path)
    f = analyze(path, fps=FPS)
    found = sum(np.min(np.abs(f.beat_frames - h * FPS)) <= 2 for h in hits)
    assert found >= len(hits) - 2


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_portrait_renders_and_ring_fits(song, feats, preset):
    cfg = Config(audio=song[0], out=Path("unused.mp4"), preset=preset, width=360, height=640, auto=0)
    fr = FrameRenderer(cfg, feats)
    frame = fr.render(int(feats.beat_frames[3]))
    assert frame.size == (360, 640)
    for layer in fr.looks[0][0]:
        if type(layer).__name__ == "Ring":
            assert layer.base_r * (1 + layer.pulse) + layer.max_len + 8 * fr.ctx.s < 360 / 2


def test_album_intro_outro(song, feats, tmp_path):
    from songviz.layers.album import INTRO, OUTRO
    cover = tmp_path / "album.png"
    Image.new("RGB", (64, 64), (255, 200, 60)).save(cover)
    cfg = Config(audio=song[0], out=Path("unused.mp4"), album=cover, width=320, height=180, auto=0)
    fr = FrameRenderer(cfg, feats)
    album = fr.overlays[0]
    assert album.state(feats.duration - 0.5)[0] == 0.0                  # 6 s test song: too short for an outro
    d = 60.0                                                              # timing on a normal-length song
    album.end, album.outro = d, d - OUTRO
    assert album.state(1.5)[0] == 1.0 and album.state(1.5)[2] > 0.5    # intro: cover shown, visuals dimmed
    assert album.state(INTRO + 0.1) == (0.0, 1.0, 0.0, 0.0)            # song: untouched
    assert album.state(d - 0.5)[0] == 1.0                                # outro: back for the end card
    assert album.state(d - OUTRO - 0.1)[0] == 0.0
    mid = np.asarray(fr.render(int(1.5 * FPS)))[90, 160]
    assert mid[0] > 200 and mid[1] > 150                                 # the gold cover glows at the centre
    assert main([str(song[0]), "--album", str(tmp_path / "missing.png")]) == 2


def test_album_badge_and_outro_on_last_kick(song, feats, tmp_path):
    from songviz.layers.album import INTRO, OUTRO_MAX, OUTRO_MIN, Album
    from songviz.render import Ctx
    cover = tmp_path / "album.png"
    Image.new("RGB", (64, 64), (255, 200, 60)).save(cover)
    f = analyze(song[0], fps=FPS)
    # Pretend the song is 60 s with kicks at 50, 52 and 58 s: the outro starts on the 52 s kick.
    f.duration, f.n_frames = 60.0, 60 * FPS
    f.beat_frames = np.array([50 * FPS, 52 * FPS, 58 * FPS])
    album = Album(Ctx(Config(audio=song[0], out=Path("u.mp4"), album=cover, width=320, height=180), f))
    assert album.outro == 52.0 and OUTRO_MIN <= 60 - album.outro <= OUTRO_MAX
    assert album.state(51.9)[0] == 0.0 and album.state(53.6)[0] == 1.0
    assert album.badge_alpha(1.0) == 0.0 and album.badge_alpha(30.0) > 0.8 and album.badge_alpha(55.0) == 0.0
    f.beat_frames = np.array([10 * FPS])                                   # no late kick: fixed 6 s outro
    assert Album(Ctx(Config(audio=song[0], out=Path("u.mp4"), album=cover, width=320, height=180), f)).outro == 54.0
    off = Album(Ctx(Config(audio=song[0], out=Path("u.mp4"), album=cover, badge=False, width=320, height=180), f))
    assert off.badge is None


def test_palette_from_cover(song, tmp_path):
    from songviz.palette import palette_from_image
    art = tmp_path / "art.png"
    im = Image.new("RGB", (100, 100), (0, 0, 0))
    im.paste((255, 190, 40), (0, 0, 100, 60))      # mostly gold
    im.paste((150, 60, 255), (0, 80, 100, 90))     # a purple accent
    im.save(art)
    cols = [parse_color(c) for c in palette_from_image(art).split(",")]
    assert len(cols) == 4
    r, g, b = cols[0]
    assert r > 200 and g > 120 and b < 100             # gold first (dominant)
    assert any(b > r * 0.9 and b > g * 2 for r, g, b in cols[2:])   # purple accent kept
    assert max(cols[-1]) < 200                         # deep last colour
    Image.new("RGB", (50, 50), (128, 128, 128)).save(tmp_path / "grey.png")
    assert palette_from_image(tmp_path / "grey.png") == DEFAULT_COLORS
    out = tmp_path / "o.mp4"
    assert main([str(song[0]), "--colors", "cover", "--cover", str(art), "--preview", "1",
                 "--size", "320x180", "-j", "1", "-o", str(out)]) == 0


def test_find_album(tmp_path):
    from songviz.__main__ import find_album
    for name in ("01 - A.wav", "01 - A.jpeg", "02 - B.wav", "02 - B.png"):
        (tmp_path / name).write_bytes(b"")
    assert find_album(tmp_path) is None                     # every image belongs to a song
    (tmp_path / "Dragon Coin.png").write_bytes(b"")
    assert find_album(tmp_path) == tmp_path / "Dragon Coin.png"
    (tmp_path / "Other.jpg").write_bytes(b"")
    assert find_album(tmp_path) is None                     # ambiguous: don't guess
    (tmp_path / "Album Cover.jpeg").write_bytes(b"")
    assert find_album(tmp_path) == tmp_path / "Album Cover.jpeg"  # named "album": that one


def test_find_cover_by_number(tmp_path):
    from songviz.__main__ import find_cover
    for name in ("01 - A.wav", "1 A art.png", "10 - J.wav", "10 other.jpg", "02 - B.wav"):
        (tmp_path / name).write_bytes(b"")
    assert find_cover(tmp_path / "01 - A.wav") == tmp_path / "1 A art.png"
    assert find_cover(tmp_path / "10 - J.wav") == tmp_path / "10 other.jpg"
    assert find_cover(tmp_path / "02 - B.wav") is None


def test_cover_fits_in_disc():
    from PIL import ImageDraw
    from songviz.layers.circular import fit_in_circle
    round_art = Image.new("RGB", (200, 200))
    ImageDraw.Draw(round_art).ellipse((10, 10, 190, 190), fill=(220, 170, 40))
    assert np.array_equal(np.asarray(fit_in_circle(round_art, 100)),
                          np.asarray(round_art.resize((100, 100), Image.LANCZOS)))   # already fits: untouched
    square_art = Image.new("RGB", (200, 200), (220, 170, 40))                      # fills the corners
    out = np.asarray(fit_in_circle(square_art, 100)).astype(int)
    assert out[1, 1].sum() < 60                     # corner is now the dark disc background
    assert out[50, 50].sum() > 300                  # art still in the middle


def test_coins(song, feats):
    from songviz.layers.coins import Coins
    from songviz.render import Ctx
    cfg = Config(audio=song[0], out=Path("unused.mp4"), width=320, height=180)
    a, b = Coins(Ctx(cfg, feats)), Coins(Ctx(cfg, feats))
    assert len(a.coins) > 0 and len(a.coins) == len(b.coins)               # deterministic: workers agree
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a.coins, b.coins))
    assert all(c[2].max() <= a.floor - c[3] + 1e-6 for c in a.coins)         # never below the floor
    fps, drops = feats.fps, a.drops
    assert all(q - p >= 12 * fps for p, q in zip(drops, drops[1:]))
    i = int(feats.beat_frames[5]) + 10
    assert list(a._active(i))                                                # coins on screen after kicks
    off = FrameRenderer(Config(audio=song[0], out=Path("unused.mp4"), width=320, height=180, coins=False), feats)
    assert not any(type(l).__name__ == "Coins" for l in off.looks[0][0])


def test_breath_and_coin_flip(song, feats):
    from songviz.layers.dragon import Breath, CoinFlip
    from songviz.render import Ctx
    f = analyze(song[0], fps=FPS)
    f.drops = [(40, 0.2), (100, 0.5)]
    ctx = Ctx(Config(audio=song[0], out=Path("u.mp4"), width=320, height=180), f)
    br = Breath(ctx)
    assert br.start == 100                                          # the biggest drop, not the first
    from PIL import ImageDraw
    before, during = Image.new("RGB", (320, 180)), Image.new("RGB", (320, 180))
    br.draw(ImageDraw.Draw(before), 99)
    br.draw(ImageDraw.Draw(during), 110)
    assert np.asarray(before).max() == 0 and np.asarray(during).max() > 200
    flip = CoinFlip(ctx, [90])
    img_far, img_cut = Image.new("RGB", (320, 180)), Image.new("RGB", (320, 180))
    flip.overlay(img_far, 60)
    flip.overlay(img_cut, 90)
    assert np.asarray(img_far).max() == 0                          # no coin away from switches
    assert (np.asarray(img_cut).sum(axis=2) > 0).mean() > 0.3      # big coin covers the cut
    # Drops skip the album intro/outro windows.
    assert all(4.5 * FPS <= b < f.n_frames - 12 * FPS for b, _ in feats.drops or [])


def test_preview_coins_match_full(song, feats):
    from songviz.layers.coins import Coins
    from songviz.render import Ctx
    cfg = Config(audio=song[0], out=Path("u.mp4"), width=320, height=180)
    part = analyze(song[0], fps=FPS, max_seconds=3.0)
    full, prev = Coins(Ctx(cfg, feats)), Coins(Ctx(cfg, part))
    for i in (40, 70, 89):
        a = [(x, y, r, c) for _, _, x, y, r, c, _ in full._active(i)]
        b = [(x, y, r, c) for _, _, x, y, r, c, _ in prev._active(i)]
        assert a == b


def test_style_seed(tmp_path):
    from songviz.__main__ import build_parser, pick_style
    song = tmp_path / "08 - Boss Fight.wav"
    a = pick_style(build_parser().parse_args([str(song)]), song)
    b = pick_style(build_parser().parse_args([str(song)]), song)
    assert a == b                                                    # same song, same style
    other = pick_style(build_parser().parse_args([str(song), "--seed", "7"]), song)
    assert other["seed"] == 7 and other != a
    fixed = pick_style(build_parser().parse_args([str(song), "--preset", "stacks", "--trail", "0.5", "--auto", "0"]), song)
    assert fixed["preset"] == "stacks" and fixed["trail"] == 0.5 and fixed["auto"] == 0   # explicit wins


def test_treasure_pile(song, feats):
    from songviz.layers.coins import Coins
    from songviz.render import Ctx
    cfg = Config(audio=song[0], out=Path("u.mp4"), width=320, height=180)
    c = Coins(Ctx(cfg, feats), rate=4.0)
    assert len(c.landed) > 5                                         # coins came to rest and stayed
    assert all(c.floor - y <= 0.1 * 180 + 10 for _, _, y, _, _ in c.landed)   # pile height capped
    assert list(c.land_frames) == sorted(c.land_frames)
    none = Coins(Ctx(cfg, feats), rate=4.0, pile=False)
    assert not none.landed


def test_calm_mode(song, feats, tmp_path):
    from songviz.__main__ import build_parser, pick_style
    from songviz.themes import THEMES
    CALM_PRESETS = THEMES["dragon-coin"].calm_looks
    s = tmp_path / "09 - One More Coin.wav"
    calm = pick_style(build_parser().parse_args([str(s), "--calm"]), s)
    busy = pick_style(build_parser().parse_args([str(s)]), s)
    assert calm["preset"] in CALM_PRESETS and calm["auto"] >= 28 and calm["coin_rate"] < busy["coin_rate"]
    fr = FrameRenderer(Config(audio=song[0], out=Path("u.mp4"), width=320, height=180, calm=True, preset="neon"), feats)
    assert len(fr.looks) == len(CALM_PRESETS)                        # only the cleaner looks rotate
    parts = [l for l in fr.looks[0][0] if type(l).__name__ == "Particles"][0]
    assert len(parts.theta) == 85


def test_clip_from_start(song, feats, tmp_path):
    from songviz.render import clip_range
    f = analyze(song[0], fps=FPS)
    f.drops = [(60, 0.2), (120, 0.6)]
    assert clip_range(Config(audio=song[0], out=Path("u"), start="drop", preview=1.0), f) == (105, 135)
    f.duration, f.n_frames = 60.0, 60 * FPS
    f.drops = [(10 * FPS, 0.2), (15 * FPS, 0.3), (58 * FPS, 0.9)]              # strongest is too late to fit
    assert clip_range(Config(audio=song[0], out=Path("u"), start="drop", preview=40.0), f)[0] == 8 * FPS  # no drop leaves room: latest start clear of the outro
    f.drops = [(4 * FPS, 0.5)]                                                  # a drop inside the intro: shift past it
    assert clip_range(Config(audio=song[0], out=Path("u"), start="drop", preview=40.0), f)[0] == 4 * FPS
    assert clip_range(Config(audio=song[0], out=Path("u"), start=2.0, preview=1.5), f) == (60, 105)
    out = tmp_path / "clip.mp4"
    assert main([str(song[0]), "--start", "2", "--preview", "2", "--size", "320x180", "-j", "2", "-o", str(out)]) == 0
    h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", probe(out)).groups()
    assert abs(float(s) - 2.0) < 0.1
    with pytest.raises(SystemExit):
        main([str(song[0]), "--start", "soon"])


def test_portrait_skips_wave_look(song, feats):
    wide = FrameRenderer(Config(audio=song[0], out=Path("u"), width=320, height=180, preset="neon"), feats)
    tall = FrameRenderer(Config(audio=song[0], out=Path("u"), width=180, height=320, preset="neon"), feats)
    assert len(tall.looks) == len(wide.looks) - 1
    start_wave = FrameRenderer(Config(audio=song[0], out=Path("u"), width=180, height=320, preset="wave"), feats)
    assert not any(type(l).__name__ == "Waveform" for look in start_wave.looks for l in look[0] if l.__dict__.get("amp", 0) > 30)


def test_seamless_loop_clip(song, feats, tmp_path):
    from songviz.render import ClipFrames, FrameRenderer, clip_range
    cfg = Config(audio=song[0], out=Path("u"), width=160, height=284, start=1.0, loop=True, preview=2.0, auto=0)
    first, end = clip_range(cfg, feats)
    bar = 4 * 60 / feats.bpm * FPS
    assert abs((end - first) / bar - round((end - first) / bar)) < 0.2       # whole bars (kick-snapped)
    clip = ClipFrames(cfg, feats)
    plain = FrameRenderer(cfg, feats)
    a0 = np.asarray(clip.render(first), float)
    tail, head = np.asarray(plain.render(end), float), np.asarray(FrameRenderer(cfg, feats).render(first), float)
    assert np.abs(a0 - tail).mean() < np.abs(a0 - head).mean()             # starts as the end's continuation
    out = tmp_path / "loop.mp4"
    assert main([str(song[0]), "--start", "1", "--loop", "--preview", "2", "--caption", "POV: the dungeon wakes",
                 "--size", "180x320", "-j", "1", "-o", str(out)]) == 0
    h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", probe(out)).groups()
    assert abs(float(s) - (end - first) / FPS) < 0.1


def test_theme_packs(song, feats, tmp_path):
    from songviz.__main__ import build_parser, pick_style
    kinds = lambda fr: {type(l).__name__ for look in fr.looks for l in look[0]} | {type(o).__name__ for o in fr.overlays}
    dragon = FrameRenderer(Config(audio=song[0], out=Path("u"), width=320, height=180, auto=1.5), feats)
    plain = FrameRenderer(Config(audio=song[0], out=Path("u"), width=320, height=180, auto=1.5, theme="plain"), feats)
    assert {"Coins", "Breath", "CoinFlip"} <= kinds(dragon)
    assert not {"Coins", "Breath", "CoinFlip", "CoinStacks"} & kinds(plain)
    s = tmp_path / "x.wav"
    from songviz.themes import THEMES
    assert pick_style(build_parser().parse_args([str(s), "--theme", "plain"]), s)["preset"] in THEMES["plain"].looks
    with pytest.raises(SystemExit):
        main([str(s), "--theme", "nope"])


def test_motion_toolkit(feats):
    from PIL import ImageDraw
    from songviz.layers.motion import BarClock, decode, draw_partial, ease, morph, polygon
    for name in ("linear", "in_cubic", "out_cubic", "in_out_cubic", "out_back", "out_elastic"):
        assert abs(ease(name, 0.0)) < 1e-9 and abs(ease(name, 1.0) - 1) < 1e-9
    clock = BarClock(feats)
    assert abs(clock.frames_per_beat - 60 / feats.bpm * FPS) < 1e-9 and abs(clock.frames_per_beat - 15) < 0.3  # 120 BPM
    assert clock.beat(clock.anchor) == 0 and abs(clock.bar(clock.anchor + 4 * clock.frames_per_beat) - 1) < 1e-9
    hexagon, circle = polygon(6, 40, 50, 50), polygon(64, 40, 50, 50)
    assert np.allclose(morph(hexagon, circle, 0.0)[0], hexagon[0]) and np.allclose(morph(hexagon, circle, 1.0)[-1], circle[-1])
    half, full = Image.new("L", (100, 20)), Image.new("L", (100, 20))
    line = [(0, 10), (99, 10)]
    draw_partial(ImageDraw.Draw(half), line, 0.5, 255, 3)
    draw_partial(ImageDraw.Draw(full), line, 1.0, 255, 3)
    lit = lambda im: np.nonzero(np.asarray(im)[10])[0].max()
    assert 45 <= lit(half) <= 55 and lit(full) >= 98
    assert decode("Boss Fight", 1.0, 3) == "Boss Fight" and decode("Boss Fight", 0.0, 3) != "Boss Fight"
    assert decode("Boss Fight", 0.0, 3)[4] == " "


def test_space_theme(song, feats):
    f = analyze(song[0], fps=FPS)
    f.drops = [(60, 0.3), (120, 0.6)]
    cfg = Config(audio=song[0], out=Path("u"), width=320, height=180, theme="space", preset="orbit", auto=1.5)
    a, b = FrameRenderer(cfg, f), FrameRenderer(cfg, f)
    kinds = {type(l).__name__ for look in a.looks for l in look[0]} | {type(o).__name__ for o in a.overlays}
    assert {"WarpStars", "Supernova", "Planet", "HUD", "Iris", "Comet", "Constellation"} <= kinds and not {"Coins", "Particles", "CoinFlip"} & kinds
    assert next(o for o in a.overlays if type(o).__name__ == "Text").decode        # title decodes in
    for i in (30, 90, 121):                                                       # deterministic between workers
        assert np.array_equal(np.asarray(a.render(i)), np.asarray(b.render(i)))
    part = analyze(song[0], fps=FPS, max_seconds=4.5)
    part.drops = f.drops
    p = FrameRenderer(cfg, part)
    for i in (100, 121, 130):                                                     # preview-exact through the jump
        assert np.array_equal(np.asarray(p.render(i)), np.asarray(FrameRenderer(cfg, f).render(i)))
    flash = np.asarray(FrameRenderer(cfg, f).render(120)).mean()
    assert flash > np.asarray(FrameRenderer(cfg, f).render(100)).mean() + 20       # hyperspace flash on the big drop
    chart = next(l for l in a.looks[0][0] if type(l).__name__ == "Constellation")
    chart.clock.anchor = len(f.beat) - 1                                           # first kick after the intro:
    a.render(len(f.beat) - 5)                                                      # no chart yet, no crash


def test_space_fx(song, feats):
    from songviz.layers.twists import FX
    f = analyze(song[0], fps=FPS)
    f.drops = [(60, 0.3), (130, 0.6)]
    cfg = Config(audio=song[0], out=Path("u"), width=320, height=180, theme="space", preset="orbit", fx=",".join(FX))
    a, b = FrameRenderer(cfg, f), FrameRenderer(cfg, f)
    kinds = {type(l).__name__ for look in a.looks for l in look[0] + look[1]} | {type(o).__name__ for o in a.overlays}
    assert {"Route", "Bloom", "Fracture", "Converge", "BlackHole", "Glitch"} <= kinds and "Planet" not in kinds
    for i in (61, 64, 140, 175):                                                  # deterministic between workers
        assert np.array_equal(np.asarray(a.render(i)), np.asarray(b.render(i)))
    assert main([str(song[0]), "--fx", "sparkles", "-o", "x.mp4"]) == 2           # unknown twist: refused


def test_story_theme(song, feats):
    cfg = Config(audio=song[0], out=Path("u"), width=180, height=320, theme="story", start=0.0, preview=4.0,
                 caption="you fell asleep in orbit. the ship didn't.", title="Test")
    a, b = FrameRenderer(cfg, feats), FrameRenderer(cfg, feats)
    kinds = {type(l).__name__ for look in a.looks for l in look[0]} | {type(o).__name__ for o in a.overlays}
    assert kinds == {"Storyboard", "WarpStars", "HUD"}                            # nothing but motion graphics
    board = a.looks[0][0][1]
    assert board.hook == ["YOU", "FELL", "ASLEEP", "IN", "ORBIT"] and board.twist == ["THE", "SHIP", "DIDN'T"]  # no "."
    from songviz.layers.story import _split
    assert _split("somewhere down there is home") == (["SOMEWHERE", "DOWN", "THERE"], ["IS", "HOME"])
    fpscene = int(2 * board.fpbar)
    for i in [k * fpscene + fpscene // 2 for k in range(6) if k * fpscene < len(feats.beat)]:  # every scene, same in each worker
        assert np.array_equal(np.asarray(a.render(i)), np.asarray(b.render(i)))


def test_story_dragon(song, feats):
    cfg = Config(audio=song[0], out=Path("u"), width=180, height=320, theme="story", story="dragon", start=0.0,
                 preview=4.0, caption="you found the dragon… it's vibing", title="Test")
    a, b = FrameRenderer(cfg, feats), FrameRenderer(cfg, feats)
    board = a.looks[0][0][1]
    assert type(board).__name__ == "DragonStoryboard" and board.hook == ["YOU", "FOUND", "THE", "DRAGON"]
    fpscene = int(2 * board.fpbar)
    for i in [k * fpscene + fpscene // 2 for k in range(6) if k * fpscene < len(feats.beat)]:
        assert np.array_equal(np.asarray(a.render(i)), np.asarray(b.render(i)))


def test_story_loop_is_one_pass(feats):
    from songviz.render import loop_frames
    from songviz.layers.story import BARS, SCENES
    cfg = Config(audio=Path("x.wav"), out=Path("u"), theme="story", loop=True, preview=22.0)
    bar = 4 * 60 / feats.bpm * feats.fps
    assert loop_frames(cfg, feats, 0) == min(int(round(BARS * SCENES * bar)), feats.n_frames - int(0.5 * feats.fps))


def test_phonk_theme(song, feats):
    f = analyze(song[0], fps=FPS)
    f.drops = [(130, 0.6)]
    cfg = Config(audio=song[0], out=Path("u"), width=320, height=180, theme="phonk", preset="minimal", title="No", auto=1.5)
    a, b = FrameRenderer(cfg, f), FrameRenderer(cfg, f)
    kinds = {type(l).__name__ for look in a.looks for l in look[0]} | {type(o).__name__ for o in a.overlays}
    assert {"Streaks", "Grade", "Tach", "PhonkText"} <= kinds and not {"Particles", "Text"} & kinds
    for i in (60, 131, 133, 175):                                                 # punch, strobe: same in every worker
        assert np.array_equal(np.asarray(a.render(i)), np.asarray(b.render(i)))
    img = np.asarray(a.render(140))
    assert img[:5].max() == 0                                                     # letterbox bar (the timeline sits on the bottom one)


def test_find_cover_fuzzy(tmp_path):
    from songviz.__main__ import find_album, find_cover
    for name in ("NO.wav", "THROTTLE.wav", "Track 1 NO.jpeg", "Track 5 THROTLE.jpeg", "Cover.jpeg"):
        (tmp_path / name).write_bytes(b"")
    assert find_cover(tmp_path / "NO.wav") == tmp_path / "Track 1 NO.jpeg"
    assert find_cover(tmp_path / "THROTTLE.wav") == tmp_path / "Track 5 THROTLE.jpeg"   # typo tolerated
    assert find_album(tmp_path) == tmp_path / "Cover.jpeg"


def test_story_phonk(song, feats):
    cfg = Config(audio=song[0], out=Path("u"), width=180, height=320, theme="story", story="phonk", start=0.0, preview=4.0,
                 caption="too fast for the light, REDSHIFT", title="REDSHIFT", album_words="NO,LIMITS,REDSHIFT")
    a, b = FrameRenderer(cfg, feats), FrameRenderer(cfg, feats)
    board = a.looks[0][0][1]
    assert type(board).__name__ == "PhonkStoryboard" and board.words == ["NO", "LIMITS", "REDSHIFT"]
    assert board.hook == ["TOO", "FAST", "FOR", "THE", "LIGHT"] and board.drop_lines == ["REDSHIFT"]
    assert {type(o).__name__ for o in a.overlays} == {"Grade"}
    fpscene = int(2 * board.fpbar)
    for i in [k * fpscene + fpscene // 2 for k in range(6) if k * fpscene < len(feats.beat)]:
        assert np.array_equal(np.asarray(a.render(i)), np.asarray(b.render(i)))


def test_voyage_theme(song, feats, tmp_path):
    f = analyze(song[0], fps=FPS)
    f.drops = [(60, 0.3), (130, 0.6)]
    art = tmp_path / "c.png"
    Image.new("RGB", (64, 64), (40, 20, 80)).save(art)
    cfg = Config(audio=song[0], out=Path("u"), width=320, height=180, theme="voyage", preset="gargantua", title="Void",
                 bg=art, fx="megacomet,tendrils,shatter,ember,deeplens", auto=1.5)
    a, b = FrameRenderer(cfg, f), FrameRenderer(cfg, f)
    kinds = {type(l).__name__ for look in a.looks for l in look[0]} | {type(o).__name__ for o in a.overlays}
    assert {"Gargantua", "MegaComet", "Tendrils", "Shatter", "Ember", "TimeDilation", "DistanceHUD", "Grade"} <= kinds
    assert type(a.bg).__name__ == "Lens" and a.trail_at[130] > a.trail_at[10]     # time dilation stretches the trails
    for i in (61, 125, 131, 150):                                                 # same in every worker, mid-dilation too
        assert np.array_equal(np.asarray(a.render(i)), np.asarray(b.render(i)))


def test_open_art_trims_paper(tmp_path):
    from songviz.palette import open_art
    im = Image.new("RGB", (100, 140), (235, 235, 235))
    im.paste((10, 10, 20), (20, 20, 80, 120))                                     # a dark poster on white paper
    im.save(tmp_path / "mock.png")
    assert open_art(tmp_path / "mock.png").size[0] < 70                           # margins gone
    Image.new("RGB", (60, 60), (5, 5, 5)).save(tmp_path / "dark.png")
    assert open_art(tmp_path / "dark.png").size == (60, 60)                       # dark art untouched


def test_story_voyage(song, feats):
    cfg = Config(audio=song[0], out=Path("u"), width=540, height=960, theme="story", story="voyage", start=0.0, preview=4.0,
                 caption="no light escapes the, EVENT HORIZON", title="EVENT HORIZON", album_words="BEYOND,EVENT HORIZON")
    a, b = FrameRenderer(cfg, feats), FrameRenderer(cfg, feats)
    board = a.looks[0][0][1]
    assert type(board).__name__ == "VoyageStoryboard" and " ".join(board.drop_lines) == "EVENT HORIZON"
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    from songviz.layers.story import _heavy, _tracked
    assert probe.textbbox((0, 0), _tracked("EVENT HORIZON"), font=_heavy(board._word_size()))[2] <= 0.9 * 540  # fits
    fpscene = int(2 * board.fpbar)
    for i in [k * fpscene + fpscene // 2 for k in range(6) if k * fpscene < len(feats.beat)]:
        assert np.array_equal(np.asarray(a.render(i)), np.asarray(b.render(i)))


def test_short_thumb_format():
    from songviz.thumbs import SH, SW, short_thumb
    img = short_thumb(Image.new("RGB", (SW, SH), (30, 20, 50)), "Coin. Drop", "North Arrow")
    assert img.size == (1080, 1920)                                               # vertical 9:16
    a = np.asarray(img)
    assert a[int(0.78 * SH):].std() < a[: int(0.4 * SH)].std()                   # type up top, the feed's UI zone clear


def test_devil_theme(song, feats, tmp_path):
    from songviz.__main__ import find_album, find_cover
    from songviz.layers.devil import backbeats
    f = analyze(song[0], fps=FPS)
    f.drops = [(130, 0.6)]
    cfg = Config(audio=song[0], out=Path("u"), width=320, height=180, theme="devil", preset="sunburst", title="T", auto=1.5)
    a, b = FrameRenderer(cfg, f), FrameRenderer(cfg, f)
    kinds = {type(l).__name__ for look in a.looks for l in look[0]} | {type(o).__name__ for o in a.overlays}
    assert {"Sunburst", "Smoke", "Paper", "Beatbox", "Meters"} <= kinds and "Particles" not in kinds
    bb = backbeats(a.ctx)
    assert all(0 <= x < f.n_frames for x in bb) and bb == sorted(bb)
    for i in (60, 131, 140, 175):                                                 # same frame in every worker
        assert np.array_equal(np.asarray(a.render(i)), np.asarray(b.render(i)))
    (tmp_path / "Audio").mkdir(), (tmp_path / "Images").mkdir()                   # Audio/ + Images/ album layout
    for name in ("01 Song.jpg", "Album Cover.jpg", "Snake oil 05.jpg"):
        Image.new("RGB", (8, 8)).save(tmp_path / "Images" / name)
    assert find_cover(tmp_path / "Images" / "01 Song.wav").name == "01 Song.jpg"
    assert find_album(tmp_path / "Images").name == "Album Cover.jpg"


def test_devil_shorts(song, feats):
    base = dict(audio=song[0], out=Path("u"), width=180, height=320, theme="devil", preset="sunburst", title="T",
                artist="A", start=1.0, preview=4.0, loop=True)
    a = FrameRenderer(Config(**base, caption="he came. for my soul"), feats)
    assert "DevilCaption" in {type(o).__name__ for o in a.overlays} and "Caption" not in {type(o).__name__ for o in a.overlays}
    b = FrameRenderer(Config(**base, fx="punchline", caption="one | two | three"), feats)
    kinds = {type(o).__name__ for o in b.overlays}
    assert kinds == {"Paper", "Punchline"} and len(b.looks) == 1
    p = next(o for o in b.overlays if type(o).__name__ == "Punchline")
    assert len(p.patches) == 3 and p.at == sorted(p.at) and p.at[0] >= 30 and p.card_at > p.at[-1]
    for i in (p.at[0] - 1, p.at[0] + 2, min(p.card_at + 5, feats.n_frames - 1)):
        assert b.render(i).size == (180, 320)
    assert main([str(song[0]), "--fx", "nope"]) == 2


def test_find_cover_number_falls_back_to_name(tmp_path):
    from songviz.__main__ import find_cover
    Image.new("RGB", (8, 8)).save(tmp_path / "Snake oil 05 symphony.jpg")
    Image.new("RGB", (8, 8)).save(tmp_path / "06 Trouble Checks in.jpg")
    assert find_cover(tmp_path / "05 Snake Oil Symphony.wav").name == "Snake oil 05 symphony.jpg"
    assert find_cover(tmp_path / "06 Trouble Checks In.wav").name.lower() == "06 trouble checks in.jpg"  # Windows: any case


def test_stare_short(song, tmp_path):
    from songviz.stare import FPS, HOLD, Stare, render
    photo = tmp_path / "p.png"
    Image.new("RGB", (400, 400), (200, 40, 40)).save(photo)
    s = Stare(photo, 2.0, "stare at the dot", "payoff", "brand")
    assert np.asarray(s.frame(0))[5, 5].tolist() != [200, 40, 40]                # the stare shows the negative
    assert np.asarray(s.frame(round((2.0 + HOLD / 2) * FPS)))[5, 5].tolist() == [200, 200, 200]  # grey after the drop
    assert np.asarray(s.frame(round(s.length * FPS) - 1))[5, 5].tolist() == [200, 40, 40]       # the answer: the photo
    d = Stare(photo, 2.0, "h", "p", "b", box=(0.25, 0.25, 0.75, 0.75))
    assert np.asarray(d.frame(0))[5, 5].tolist() == [200, 40, 40]                # develop: the photo as is
    out = render(song[0], photo, 2.5, tmp_path / "s.mp4", stare=2.0, payoff="p", brand="b")
    assert "1080x1920" in probe(out) and "Audio" in probe(out)


def test_warp_short(song, tmp_path):
    from songviz.warp import FPS, H, HOLD, Warp, render
    photo = tmp_path / "p.png"
    Image.new("RGB", (400, 400), (200, 40, 40)).save(photo)
    w = Warp(photo, 2.0, "stare at the center", "payoff", "brand")
    a, b = np.asarray(w.frame(0)), np.asarray(w.frame(10))
    assert (a != b).any()                                                         # the spiral turns while staring
    f1, f2 = np.asarray(w.frame(round((2.0 + 1) * FPS))), np.asarray(w.frame(round((2.0 + HOLD - 1) * FPS)))
    assert (f1 == f2).all()                                                       # frozen after the drop
    assert np.asarray(w.frame(round(w.length * FPS) - 1))[H // 2, 5].tolist() == [200, 40, 40]   # the answer: the whole artwork
    out = render(song[0], photo, 2.5, tmp_path / "w.mp4", stare=2.0, payoff="p", brand="b")
    assert "1080x1920" in probe(out) and "Audio" in probe(out)


def test_whichway_short(song, tmp_path):
    from songviz.whichway import CUE, FPS, H, WhichWay, planet, render
    art = tmp_path / "a.png"
    Image.new("RGB", (400, 400), (200, 40, 40)).save(art)
    w = WhichWay(art, 2.0, "brand")
    assert (np.asarray(w.frame(0)) != np.asarray(w.frame(10))).any()             # the planet turns
    flat = np.asarray(planet(0.3)); lit = np.asarray(planet(0.3, 1)); other = np.asarray(planet(0.3, -1))
    assert len({tuple(p) for p in flat.reshape(-1, 3)}) <= 4                       # no depth cue while watching: one dot colour
    assert (lit != other).any()                                                    # the drop lights one side, then the other
    assert np.asarray(w.frame(round(w.length * FPS) - 1))[H // 2, 5].tolist() == [200, 40, 40]   # the artwork at the end
    out = render(song[0], art, 2.5, tmp_path / "w.mp4", watch=2.0, brand="b")
    assert "1080x1920" in probe(out) and "Audio" in probe(out)


def test_message_short(song, tmp_path):
    from songviz.message import FPS, H, K, NOISE, Message, field, render, word_mask
    m = word_mask("ALIVE")
    assert m.any() and not m.all()
    a = np.asarray(field(5, m))[::K, ::K, 0] > 100
    assert (a[~m] == np.roll(NOISE, 5, 0)[~m]).all() and (a[m] == np.roll(NOISE, -5, 0)[m]).all()   # the dots move apart
    assert abs(a[m].mean() - a[~m].mean()) < 20                                   # a single frame shows no word
    art = tmp_path / "a.png"
    Image.new("RGB", (400, 400), (200, 40, 40)).save(art)
    w = Message(art, "GOLDEN RECORD", 2.0, "brand")
    assert np.asarray(w.frame(round(w.length * FPS) - 1))[H // 2, 5].tolist() == [200, 40, 40]   # the artwork at the end
    out = render(song[0], art, "ALIVE", 2.5, tmp_path / "m.mp4", watch=2.0, brand="b")
    assert "1080x1920" in probe(out) and "Audio" in probe(out)


def test_transmission_theme(song, feats, tmp_path):
    from songviz.layers.transmission import TRACKS
    art = tmp_path / "a.png"
    im = Image.new("RGB", (64, 64), (5, 5, 10))
    ImageDraw.Draw(im).ellipse((20, 20, 44, 44), fill=(255, 200, 120))
    im.save(art)
    for k, cls in TRACKS.items():
        wav = tmp_path / f"0{k} T.wav"
        wav.write_bytes(song[0].read_bytes())
        cfg = Config(audio=wav, out=Path("u"), width=320, height=180, theme="transmission", preset="circle", auto=0,
                     artist="Duskglass", title="", bg=art, timeline=False)
        fr = FrameRenderer(cfg, feats)
        assert type(fr.looks[0][0][0]) is cls and len(fr.looks) == 1
        assert [type(l).__name__ for l in fr.looks[0][0][1:]] == ([] if k == 5 else ["Waveform"])  # no voice line on ALONE
        assert {type(o).__name__ for o in fr.overlays} == {"Grain", "Sentence"}
        for i in (10, int(feats.beat_frames[3]), feats.n_frames - 1):
            assert fr.render(i).size == (320, 180)


def test_transmission_short_text(song, feats):
    cfg = Config(audio=song[0], out=Path("u"), width=180, height=320, theme="transmission", preset="circle", auto=0,
                 artist="Duskglass", title="", start=1.0, preview=4.0, loop=True, caption="one. | two", timeline=False)
    fr = FrameRenderer(cfg, feats)
    st = next(o for o in fr.overlays if type(o).__name__ == "ShortText")
    assert st.lines == ["one", "two"] and st.at[0] < st.at[1] < st.card < st.end    # lines, then the word card
    assert fr.render(int(st.card) + 3).size == (180, 320)


def test_protocol_theme(song, feats, tmp_path):
    from songviz.layers.protocol import COVERS, TRACKS
    art = tmp_path / COVERS[1]
    Image.new("RGB", (64, 64), (200, 40, 160)).save(art)
    for k in TRACKS:
        wav = tmp_path / f"{k:02d} - T.wav"
        wav.write_bytes(song[0].read_bytes())
        for size in ((320, 180), (180, 320)):                                     # landscape and Shorts
            cfg = Config(audio=wav, out=Path("u"), width=size[0], height=size[1], theme="protocol", preset="circle",
                         auto=0, artist="Pohjakosketus", title="T", bg=art, timeline=False)
            fr = FrameRenderer(cfg, feats)
            names = {type(l).__name__ for l in fr.looks[0][0]} | {type(o).__name__ for o in fr.overlays}
            assert {"Ring", "Pulse", "Board", "Shout"} <= names and len(fr.looks) == 1
            assert len(names) == 5                                                 # plus this track's set piece
            for i in (0, int(feats.beat_frames[3]), feats.n_frames - 1):
                assert fr.render(i).size == size
    cfg = Config(audio=wav, out=Path("u"), width=180, height=320, theme="protocol", preset="circle", auto=0,
                 title="T", bg=art, timeline=False, caption="keep up")
    assert "Caption" in {type(o).__name__ for o in FrameRenderer(cfg, feats).overlays}   # a Short keeps its hook


def test_fiction_theme(song, feats, tmp_path):
    from songviz.layers.fiction import COVERS, TRACKS
    for k in (1, 11):                                                              # the Epilogue turns through these
        Image.new("RGB", (64, 64), (60, 40, 160)).save(tmp_path / COVERS[k])
    for k in TRACKS:
        wav = tmp_path / f"{k:02d} - T.wav"
        wav.write_bytes(song[0].read_bytes())
        for size in ((320, 180), (180, 320)):
            cfg = Config(audio=wav, out=Path("u"), width=size[0], height=size[1], theme="fiction", preset="circle",
                         auto=0, artist="Pohjakosketus", title="T", bg=tmp_path / COVERS[11 if k == 11 else 1], timeline=False)
            fr = FrameRenderer(cfg, feats)
            names = {type(o).__name__ for o in fr.overlays}
            assert {"Tag", "Echo", TRACKS[k].__name__} <= names and ("Grain" in names) == (k != 10)
            for i in (0, int(feats.beat_frames[3]), feats.n_frames - 1):
                assert fr.render(i).size == size


def test_blackwater_theme(song, feats, tmp_path):
    from songviz.layers.blackwater import TRACKS
    art = tmp_path / "c.png"
    Image.new("RGB", (64, 64), (200, 120, 60)).save(art)
    for k in TRACKS:
        wav = tmp_path / f"{k:02d} - T.wav"
        wav.write_bytes(song[0].read_bytes())
        for size in ((320, 180), (180, 320)):
            cfg = Config(audio=wav, out=Path("u"), width=size[0], height=size[1], theme="blackwater", preset="circle",
                         auto=0, artist="Pohjakosketus", title="T", bg=art, timeline=False)
            fr = FrameRenderer(cfg, feats)
            assert {"Tape", "Tag", "Typed", TRACKS[k].__name__} <= {type(o).__name__ for o in fr.overlays}
            for i in (0, int(feats.beat_frames[3]), feats.n_frames - 1):
                assert fr.render(i).size == size


def test_velvet_theme(song, feats, tmp_path):
    from songviz.layers.velvet import COVERS, Level
    cut = tmp_path / "artwork" / "cutouts"
    cut.mkdir(parents=True)
    Image.new("RGB", (64, 64), (90, 40, 120)).save(tmp_path / COVERS[1])
    Image.new("RGB", (64, 64), (40, 40, 90)).save(cut / "01 plate.png")
    Image.new("RGBA", (64, 64), (200, 80, 160, 255)).save(cut / "01 hero.png")      # level 1: cut out
    wav = tmp_path / "x.wav"
    wav.write_bytes(song[0].read_bytes())
    (tmp_path / "x cues.txt").write_text("00:00.50 system online\n", encoding="utf-8")
    for k in (1, 2, 3, 4, 10):
        audio = tmp_path / f"{k:02d} - T.wav"
        audio.write_bytes(song[0].read_bytes())
        for size in ((320, 180), (180, 320)):
            cfg = Config(audio=audio, out=Path("u"), width=size[0], height=size[1], theme="velvet", preset="circle",
                         auto=0, artist="Duskglass", title="T", bg=tmp_path / COVERS[1], timeline=False)
            fr = FrameRenderer(cfg, feats)
            assert type(fr.bg).__name__ == "Scene" and (fr.bg.hero is not None) == (k == 1)
            for i in (0, int(feats.beat_frames[3]), feats.n_frames - 1):
                assert fr.render(i).size == size
    tl = fr.bg.level.timeline                                                       # level 10: 12 % -> 0 -> 100 %
    assert tl[0] == 0.12 and tl.min() >= 0 and tl[-1] == 1.0
    cfg = Config(audio=wav, out=Path("u"), width=320, height=180, theme="velvet", preset="circle", auto=0,
                 title="T", bg=tmp_path / COVERS[1], timeline=False)
    assert FrameRenderer(cfg, feats).overlays[0].msgs[0][1] == "SYSTEM ONLINE"      # cues beat the defaults


def test_video_frames_loop_frame_exact(tmp_path):
    """A looping clip read from frame 0 through several wraps (and after a mid-clip jump) gives clip frame i % n
    exactly: no repeat or skip at the wrap (the fps filter adds a copy of the last frame at EOF)."""
    from songviz.layers.background import VideoFrames
    clip = tmp_path / "loop.mp4"
    subprocess.run([ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=30:duration=1",
                    "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv444p", str(clip)], check=True)
    raw = subprocess.run([ffmpeg_exe(), "-v", "error", "-i", str(clip), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True).stdout
    truth = np.frombuffer(raw, np.uint8).reshape(-1, 64, 64, 3).astype(np.float32)
    n = len(truth)
    assert n == 30
    v = VideoFrames(clip, 64, 64, 30, 0)
    for i in list(range(0, 3 * n + 5)) + list(range(100, 140)):               # from 0 through wraps, then a jump
        assert np.abs(v.frame(i).astype(np.float32) - truth[i % n]).mean() < 1.0, i


def test_truenorth_theme(song, feats, tmp_path):
    from songviz.layers.truenorth import COVERS, ICONS, Level
    assert all(len(r) == 9 for ic in ICONS.values() for r in ic) and len(ICONS) == 9
    Image.new("RGB", (64, 64), (40, 60, 120)).save(tmp_path / COVERS[1])
    for k in (1, 6, 7, 8, 10):
        audio = tmp_path / f"{k:02d} - T.wav"
        audio.write_bytes(song[0].read_bytes())
        for size in ((320, 180), (180, 320)):
            bg = tmp_path / COVERS[1] if k == 1 else None                          # no cover: placeholder
            cfg = Config(audio=audio, out=Path("u"), width=size[0], height=size[1], theme="truenorth", preset="circle",
                         auto=0, title="T", bg=bg, timeline=False)
            fr = FrameRenderer(cfg, feats)
            assert type(fr.bg).__name__ == "Scene"
            for i in (0, int(feats.beat_frames[3]), feats.n_frames - 1):
                assert fr.render(i).size == size
        lv = fr.bg.level
        assert lv.km[0] == 1000 - 100 * (k - 1) and lv.km.min() >= 900 - 100 * (k - 1)    # 100 km per region
        assert np.all(np.diff(lv.km) <= 0)                                           # only ever closer
    assert lv.km[lv.finale] == 0 and lv.collected(0) == 9                            # region 10: 0 km on the drop
    sc = fr.bg                                                                       # mosaic: blocky at 0, sharp mid-song
    sq = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), np.uint8))
    assert sc.mosaic(sq, 0).tobytes() != sq.tobytes() and sc.mosaic(sq, int(feats.n_frames / 2)).tobytes() == sq.tobytes()


def test_encounters_theme(song, feats, tmp_path):
    from songviz.layers.encounters import OBJECT, TITLES, gauge
    assert set(OBJECT) == set(TITLES) and all(0 < x < 1 and 0 < y < 1 for x, y, _ in OBJECT.values())
    Image.new("RGB", (64, 64), (40, 20, 90)).save(tmp_path / "cover.jpg")
    for k in (1, 2, 4, 9, 12):
        audio = tmp_path / f"{k:02d} - T.wav"
        audio.write_bytes(song[0].read_bytes())
        for size in ((320, 180), (180, 320)):
            cfg = Config(audio=audio, out=Path("u"), width=size[0], height=size[1], theme="encounters", preset="circle",
                         auto=0, title="T", bg=tmp_path / "cover.jpg" if k == 1 else None, timeline=False)
            fr = FrameRenderer(cfg, feats)
            assert type(fr.bg).__name__ == "Scene"
            for i in (0, int(feats.beat_frames[3]), fr.bg.level.finale, feats.n_frames - 1):
                assert fr.render(i).size == size
        lv = fr.bg.level
        assert lv.p[0] == 0 and np.all(np.diff(lv.p) >= 0) and lv.p[lv.finale] == 1     # gauge only moves forward
        for i in range(0, feats.n_frames, 7):
            assert len(gauge(lv, i, feats.fps)) == 5
    assert not any(lv.on(feats.n_frames - 1, k) for k in range(6))                     # 12: the HUD is off at the end
    assert np.all(np.diff(lv.off) >= 0)                                                # piece by piece, in order


def test_keepup_short(song, feats, tmp_path):
    from songviz.layers.protocol import KeepUp
    wav = tmp_path / "07 - T.wav"
    wav.write_bytes(song[0].read_bytes())
    cfg = Config(audio=wav, out=Path("u"), width=180, height=320, theme="keepup", preset="circle", auto=0,
                 title="T", timeline=False, start=0.0, preview=feats.duration)
    fr = FrameRenderer(cfg, feats)
    ku = fr.overlays[0]
    assert isinstance(ku, KeepUp) and len(fr.overlays) == 1 and ku.title == "PUNCH ON EVERY FLASH"
    assert len(ku.reps) >= 2 and all(ku.reps < ku.card)                            # no flash under the end card
    assert np.diff(ku.reps).min() >= 0.34 * feats.fps                              # at most 3 flashes a second
    for i in (0, int(ku.reps[0]), ku.card + 1):
        assert fr.render(i).size == (180, 320)


def test_radio_tuning():
    from songviz.radio import DIAL, W, dial_xy, tuning
    assert dial_xy(92) == (DIAL[92][0] * W, DIAL[92][1] * 1920)                    # printed numbers map exactly
    assert dial_xy(88)[0] < dial_xy(96)[0] < dial_xy(104)[0]                      # the band runs left to right
    assert tuning(2.7, 100, seed=5) == 100 and tuning(0.5, 100, seed=5) != 100    # wanders, then locks on


def test_trilogy_clock():
    from songviz.trilogy import CLOCK, fmt
    assert fmt(CLOCK[0]) == "7:42 PM" and fmt(CLOCK[4]) == "3:00 AM" and fmt(CLOCK[5]) == "5:51 AM"
    assert fmt(24 * 60) == "12:00 AM" and fmt(12 * 60 + 5) == "12:05 PM"


def test_velvet_fit_scale_never_overflows():
    from songviz.layers.velvet import fit_scale, pixel_mask
    for text in ("SUSPENDED", "UNKNOWN", "0000000", "BLACK HOLE  PHASE 2"):
        for width in (150, 237, 300, 413, 520):
            sc = max(1, int(round(fit_scale(text, width, 3))))           # what ptext draws
            assert pixel_mask(text, sc).width <= max(width, pixel_mask(text, 1).width)


def test_route_short(song, tmp_path):
    from songviz.route import FPS, Route, render
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (400, 400), (200, 40, 40)).save(a)
    Image.new("RGB", (400, 400), (40, 40, 200)).save(b)
    r = Route(a, b, "B", 2.0, ("x", "y"), "p", "brand")
    f0 = np.asarray(r.frame(0))
    assert f0[5, 5, 0] > f0[5, 5, 2] and f0[-5, 5, 2] > f0[-5, 5, 0]             # A on top, B below
    assert np.asarray(r.frame(round(r.length * FPS) - 1))[5, 5].tolist() == [40, 40, 200]  # B takes the screen
    out = render(song[0], a, b, 2.5, tmp_path / "r.mp4", pick=2.0)
    assert "1080x1920" in probe(out) and "Audio" in probe(out)


def test_chest_short(song, tmp_path):
    from songviz.chest import FPS, Chest, render
    bg, dr = tmp_path / "bg.png", tmp_path / "d.png"
    Image.new("RGB", (400, 400), (60, 60, 60)).save(bg)
    Image.new("RGB", (400, 400), (40, 200, 40)).save(dr)
    c = Chest(bg, dr, 2, 2.0, "h", "p", "b")
    assert c.frame(0).size == (1080, 1920) and c.frame(round(2.3 * FPS)).size == (1080, 1920)
    assert np.asarray(c.frame(round(c.length * FPS) - 1))[960, 5].tolist() == [40, 200, 40]  # the dragon takes the screen
    out = render(song[0], bg, dr, 2.5, tmp_path / "c.mp4", pick=2.0)
    assert "1080x1920" in probe(out) and "Audio" in probe(out)
