"""THE MIDNIGHT TRILOGY: Duskglass EP 1-3 (Midnight Arcade, Afterglow Static, Afterimage) as one film in three acts.

    python -m songviz.trilogy "C:/.../albums/DuskGlass" -o "The Midnight Trilogy.mp4" [--test]

Built from the 17 existing track videos (EP N/Video/<track>.mp4, each opening with a 2 s title card, which is cut):
  Act I    THE NIGHT       clean; the night clock runs forward 7:42 PM -> 6 AM; radio static between tracks
  Act II   THE MEMORY      a worn VHS replay (wobble, colour bleed, rolling tracking line, PLAY mark); the clock
                           rewinds in stutters; tape noise between tracks
  Act III  THE AFTERIMAGE  bright light leaves a drifting colour-negative ghost; the clock frozen at 5:51 AM
Between the acts: the rewind (Act I flies past backwards) and the burn (white flash into a fading negative).
Every act opens on a card; the motif meter (four dots) shows the hidden melody's state on each track.
Inside Act III, Afterimage opens as a stare test (the cut to grey lands on its first drop); over Flashpoint's
last 20 s the whole night flashes past, then the trilogy end card.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw

from .ffmpeg import ffmpeg_exe, open_video_writer
from .layers.phonk import thin_font
from .palette import open_art

W, H, FPS, SR = 1920, 1080, 30, 48000
CARD_IN = 2.0   # s of each track video's title card, cut
TRACKS = {  # act -> [(video name, motif state)]; states from Duskglass_Reference_Document.md
    1: [("Blue Hour Ignition", "clean"), ("Neon Static Drive", "clean"), ("Velvet Dashboard", "reversed"),
        ("Ghost Mode Skyline", "gone"), ("Radio Silence Rebellion", "clean"), ("Chrome Heart Aftershock", "home")],
    2: [("Static Bloom", "degraded"), ("Rearview Static", "degraded"), ("Faded Frequency", "degraded"),
        ("Glass Echo", "degraded"), ("Chrome Fade Out", "degraded"), ("Afterglow", "home")],
    3: [("Signal Burn", "clean"), ("Static Halo", "clean"), ("Retinal Drift", "degraded"),
        ("Afterimage", "degraded"), ("Flashpoint", "home")],
}
ACTS = {1: ("ACT I", "THE NIGHT", "MIDNIGHT ARCADE", "EP 1/Images/EP Cover.jpeg"),
        2: ("ACT II", "THE MEMORY", "AFTERGLOW STATIC", "EP 2/Images/EP Cover.jpeg"),
        3: ("ACT III", "THE AFTERIMAGE", "AFTERIMAGE", "EP 3/Images/Cover blank.jpeg")}
# Act I clock at each track's start (minutes; past 24 h = after midnight), the Station Surfing Shorts' times.
CLOCK = [19 * 60 + 42, 23 * 60 + 16, 25 * 60 + 28, 26 * 60 + 14, 27 * 60, 29 * 60 + 51, 30 * 60]
STATIONS = [88, 96, 100, 104, 92, 98]
DEEP = (10, 10, 16)
STARE = (3, 3, 13.1)        # Afterimage opens as a stare test; its first drop (s) cuts to grey
STARE_BOX = (0.226, 0.27, 0.73, 0.638)   # the film negative in the photo, "developed" in the answer
STARE_DOT = (0.49, 0.458)
FINALE = 20.0               # s of the night-in-a-flash montage over the end of Flashpoint


def fmt(minutes: float) -> str:
    m = int(minutes) % 1440
    h, mm = divmod(m, 60)
    return f"{(h % 12) or 12}:{mm:02d} {'AM' if h < 12 else 'PM'}"


def duration(path: Path) -> float:
    err = subprocess.run([ffmpeg_exe(), "-i", str(path)], capture_output=True, text=True, encoding="utf-8",
                         errors="replace", stdin=subprocess.DEVNULL).stderr
    h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err).groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


def read_frames(path: Path, start: float, n: int):
    """n frames at 30 fps from `start` s, 1920x1080 RGB arrays (the last one repeated if the file runs short)."""
    p = subprocess.Popen([ffmpeg_exe(), "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(path), "-frames:v", str(n),
                          "-vf", f"fps={FPS},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    last = np.zeros((H, W, 3), np.uint8)
    for _ in range(n):
        buf = p.stdout.read(W * H * 3)
        if len(buf) == W * H * 3:
            last = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        yield last
    p.stdout.close()
    p.wait()


class Film:
    def __init__(self, root: Path, seed: int = 9):
        self.root = Path(root)
        self.rng = np.random.default_rng(seed)
        self.snow = self.rng.integers(0, 256, (H + 37, W + 53), dtype=np.uint8)
        self.dur = {(a, k): duration(self.video(a, k)) - CARD_IN for a in TRACKS for k in range(len(TRACKS[a]))}
        self.i = 0                       # global frame counter
        self.last = np.zeros((H, W, 3), np.uint8)
        self.rewind_buf = []             # small frames of Act I for the rewind
        self.echo = None                 # Act III afterimage: a slow average of the picture
        self.fonts = {k: thin_font(k) for k in (22, 30, 54, 64, 120)}

    def video(self, act, k) -> Path:
        return self.root / f"EP {act}" / "Video" / f"{TRACKS[act][k][0]}.mp4"

    # ---- picture treatments -------------------------------------------------------------------------------------

    def vhs(self, a: np.ndarray, strength: float = 1.0) -> np.ndarray:
        i = self.i
        a = a.astype(np.int16)
        for y in range(0, H, 16):                                                  # tape wobble, band by band
            s = int(round(strength * (2.5 * np.sin(i * 0.21 + y * 0.013) + (np.sin(i * 1.7 + y * 0.31) > 0.995) * 9)))
            if s:
                a[y:y + 16] = np.roll(a[y:y + 16], s, axis=1)
        sh = int(3 * strength) or 1
        a[..., 0] = np.roll(a[..., 0], sh, axis=1)                                 # colour bleed
        a[..., 2] = np.roll(a[..., 2], -sh, axis=1)
        g = a.mean(axis=2, keepdims=True)
        a = (0.8 * a + 0.2 * g) * 0.92 + 12                                         # washed out, lifted blacks
        a[::2] *= 0.9                                                              # scan lines
        period = 9 * FPS                                                           # the tracking line rolls up
        ph = (i % period) / (1.5 * FPS)
        if ph < 1:
            y0 = int(H * (1 - ph))
            band = slice(max(0, y0 - 30), min(H, y0 + 30))
            a[band] = np.roll(a[band], int(25 * strength), axis=1) * 0.6 + self._snow()[band, :, None] * 0.4
        return a.clip(0, 255).astype(np.uint8)

    def ghost(self, a: np.ndarray) -> np.ndarray:
        """Act III: a slow average of the picture; where it's bright, its colour negative drifts beside the light."""
        f = a.astype(np.float32)
        self.echo = f if self.echo is None else self.echo * 0.94 + f * 0.06
        t = self.i / FPS                                                           # the ghost drifts beside the light
        e = np.roll(self.echo, (int(50 * np.sin(t * 0.27)), int(110 + 40 * np.cos(t * 0.2))), axis=(0, 1))
        bright = np.clip((e.mean(axis=2, keepdims=True) - 110) / 110, 0, 1)
        dark_here = np.clip((150 - f.mean(axis=2, keepdims=True)) / 150, 0, 1)     # only over dark parts: the light stays lit
        mask = bright * dark_here * 0.5
        return (f * (1 - mask) + (255 - e) * mask).clip(0, 255).astype(np.uint8)

    def _snow(self) -> np.ndarray:
        oy, ox = (self.i * 7) % 37, (self.i * 13) % 53
        return self.snow[oy:oy + H, ox:ox + W].astype(np.float32)

    # ---- overlays -----------------------------------------------------------------------------------------------

    def overlay(self, img: Image.Image, act: int, k: int, pos: float):
        d = ImageDraw.Draw(img)
        x = W - 60
        label = f"{ACTS[act][0]}  ·  {ACTS[act][1]}"
        d.text((x, 44), label, font=self.fonts[22], fill=(200, 200, 215), anchor="rs")
        d.text((x, 104), self.clock(act, k, pos), font=self.fonts[54], fill=(245, 245, 250), anchor="rs")
        self.meter(d, x, 132, TRACKS[act][k][1])
        if act == 2:                                                               # the replay mark
            d.polygon([(60, 34), (60, 64), (86, 49)], fill=(240, 240, 240))
            d.text((100, 60), "PLAY", font=self.fonts[30], fill=(240, 240, 240), anchor="ls")

    def clock(self, act, k, pos) -> str:
        if act == 1:
            return fmt(CLOCK[k] + (CLOCK[k + 1] - CLOCK[k]) * min(1.0, pos / self.dur[(1, k)]))
        if act == 2:                                                               # rewinding, in stutters
            before = sum(self.dur[(2, j)] for j in range(k))
            q = (before + pos) / sum(self.dur[(2, j)] for j in range(len(TRACKS[2])))
            step = self.i // 45
            q = round(q * 40) / 40 + np.random.default_rng([step]).uniform(-0.01, 0.01)
            return fmt(CLOCK[-2] - (CLOCK[-2] - CLOCK[0]) * min(1.0, max(0.0, q)))
        flick = np.random.default_rng([self.i // 4]).random() < 0.03               # frozen at the burn, flickering
        return "5:5_ AM" if flick else "5:51 AM"

    def meter(self, d, x, y, state):
        """Four dots for the motif's four notes, right-aligned at x."""
        t = self.i / FPS
        for n in range(4):
            cx, cy, r = x - 12 - (3 - n) * 34, y, 9
            if state == "gone":
                d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(150, 150, 165), width=2)
                continue
            a = 1.0
            if state == "reversed":                                                # lights run right to left
                a = 1.0 if (3 - n) == int(t * 2) % 4 else 0.25
            elif state == "degraded":
                rng = np.random.default_rng([self.i // 3, n])
                a = rng.uniform(0.2, 1.0)
                cx, cy = cx + rng.uniform(-3, 3), cy + rng.uniform(-3, 3)
            if state == "home":
                d.ellipse((cx - r - 6, cy - r - 6, cx + r + 6, cy + r + 6), fill=(90, 70, 120))
            c = int(245 * a)
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(c, c, min(255, c + 10)))

    # ---- set pieces ---------------------------------------------------------------------------------------------

    def _square(self, path: Path) -> Image.Image:
        return open_art(path).convert("RGB").resize((H, H), Image.LANCZOS)

    def stare(self, video: Image.Image, pos: float) -> Image.Image:
        """Afterimage's opening as the stare test: the photo (its film is a negative) with a dot; on the drop, grey;
        then the film "developed"; then back to the video."""
        if not hasattr(self, "_stare"):
            from .stare import develop
            sq = self._square(self.root / "EP 3/Images/Track 4 Afterimage.jpeg")
            look = Image.new("RGB", (W, H), DEEP)
            look.paste(sq, ((W - H) // 2, 0))
            real = look.copy()
            real.paste(develop(sq, STARE_BOX), ((W - H) // 2, 0))
            self._stare = (look, real, Image.new("RGB", (W, H), (200, 200, 200)))
        look, real, grey = self._stare
        drop = STARE[2]
        dot = ((W - H) / 2 + STARE_DOT[0] * H, STARE_DOT[1] * H)
        if pos < drop:
            img = look.copy()
            d = ImageDraw.Draw(img)
            left = 1 - pos / drop
            d.arc((dot[0] - 60, dot[1] - 60, dot[0] + 60, dot[1] + 60), -90, -90 + 360 * left, fill=(255, 255, 255), width=4)
            words = ("stare at", "the dot") if pos < drop / 2 else ("don't", "blink")      # in the dark side panel
            for n, w in enumerate(words):
                d.text(((W - H) / 4, H / 2 - 45 + 90 * n), w, font=self.fonts[64], fill=(245, 245, 250), anchor="mm")
            d.text(((W - H) / 4, H / 2 + 150), f"{int(drop - pos) + 1}", font=self.fonts[54], fill=(200, 200, 215), anchor="mm")
        elif pos < drop + 3.5:
            img = grey.copy()
            d = ImageDraw.Draw(img)
        elif pos < drop + 4.5:
            return Image.blend(grey, real, pos - drop - 3.5)
        elif pos < drop + 6.5:
            img = real.copy()
            d = ImageDraw.Draw(img)
            for n, w in enumerate(("almost", "there")):
                d.text(((W - H) / 4, H / 2 - 45 + 90 * n), w, font=self.fonts[64], fill=(245, 245, 250), anchor="mm")
            return img
        else:
            return Image.blend(real, video, min(1.0, pos - drop - 6.5))
        d.ellipse((dot[0] - 11, dot[1] - 11, dot[0] + 11, dot[1] + 11), fill=(230, 20, 30), outline=DEEP, width=3)
        return img

    def finale(self, x: float) -> Image.Image:
        """The whole night in FINALE seconds: every track's image flashes past, the clock spins, the dots light."""
        if not hasattr(self, "_night"):
            self._night = []
            for ep in (1, 2, 3):
                for f in sorted((self.root / f"EP {ep}" / "Images").glob("Track*.jpeg")):
                    frame = Image.new("RGB", (W, H), DEEP)
                    frame.paste(self._square(f), ((W - H) // 2, 0))
                    self._night.append(frame)
        imgs = self._night
        u = x / FINALE
        k = min(len(imgs) - 1, int(u * len(imgs)))
        img = imgs[k].copy()
        flash = 1 - (u * len(imgs) - k)                                            # each cut opens with a flash
        if flash > 0.85:
            img = Image.blend(img, Image.new("RGB", img.size, (255, 255, 255)), (flash - 0.85) / 0.15 * 0.6)
        d = ImageDraw.Draw(img)
        d.text((W - 60, 104), fmt(CLOCK[0] + (CLOCK[-2] - CLOCK[0]) * u), font=self.fonts[54], fill=(245, 245, 250), anchor="rs")
        lit = int(u * 5)                                                           # the four notes come home, one by one
        for n in range(4):
            cx, cy, r = W - 72 - (3 - n) * 34, 132, 9
            c = 245 if n < lit else 70
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(c, c, min(255, c + 10)))
        return img

    def end_card(self, seconds=6.0):
        n = round(seconds * FPS)
        covers = [self._square(self.root / ACTS[a][3]).resize((420, 420), Image.LANCZOS) for a in (1, 2, 3)]
        for j in range(n):
            t = j / FPS
            a = min(1.0, t / 1.0, (seconds - t) / 1.0)
            img = Image.new("RGB", (W, H), DEEP)
            for m, c in enumerate(covers):
                img.paste(Image.blend(Image.new("RGB", c.size, DEEP), c, a), (W // 2 - 660 + m * 450, 180))
            d = ImageDraw.Draw(img)
            col = tuple(int(c * a) for c in (245, 245, 250))
            d.text((W / 2, 760), "   ".join(" ".join(w) for w in "THE MIDNIGHT TRILOGY".split()), font=self.fonts[64],
                   fill=col, anchor="mm")
            d.text((W / 2, 840), "  ".join("DUSKGLASS"), font=self.fonts[30], fill=tuple(int(c * a) for c in (170, 170, 190)),
                   anchor="mm")
            self.i += 1
            yield img
        self._audio_noise("card", n)

    # ---- segments -----------------------------------------------------------------------------------------------

    def track(self, act, k, start, end):
        """Frames of a track from `start` to `end` s of the song (title card already skipped)."""
        n = round((end - start) * FPS)
        for j, a in enumerate(read_frames(self.video(act, k), CARD_IN + start, n)):
            if act == 1 and j % 15 == 0:
                self.rewind_buf.append(np.asarray(Image.fromarray(a).resize((480, 270))))
            pos = start + j / FPS
            pic = self.vhs(a) if act == 2 else self.ghost(a) if act == 3 else a
            img = Image.fromarray(pic)
            if (act, k) == STARE[:2] and pos < STARE[2] + 7.5:
                img = self.stare(img, pos)
            if (act, k) == (3, len(TRACKS[3]) - 1) and pos >= self.dur[(act, k)] - FINALE:
                img = self.finale(pos - (self.dur[(act, k)] - FINALE))
            else:
                self.overlay(img, act, k, pos)
            self.last = a
            yield img
        self._audio_cut(self.video(act, k), CARD_IN + start, n)

    def transition(self, kind, seconds, nxt=None, label=""):
        """Radio static, tape noise, rewind, burn or a card; `nxt` is the next segment's first picture."""
        n = round(seconds * FPS)
        prev = self.last.astype(np.float32)
        nxt = prev if nxt is None else nxt.astype(np.float32)
        for j in range(n):
            u = j / max(1, n - 1)
            if kind in ("radio", "tape"):
                base = prev if u < 0.5 else nxt
                noise = 1 - abs(u - 0.5) * 2                                       # peaks in the middle
                a = base * (1 - 0.75 * noise) + self._snow()[..., None] * 0.75 * noise
                pic = self.vhs(a.clip(0, 255).astype(np.uint8), 2.0 * noise + 0.3)
                img = Image.fromarray(pic)
                if kind == "radio" and u > 0.35:
                    ImageDraw.Draw(img).text((W / 2, H / 2), label, font=self.fonts[120], fill=(255, 150, 90), anchor="mm")
            elif kind == "rewind":
                buf = self.rewind_buf or [np.zeros((270, 480, 3), np.uint8)]
                small = buf[int(round((1 - u) * (len(buf) - 1)))]
                pic = self.vhs(np.asarray(Image.fromarray(small).resize((W, H))), 3.0)
                img = Image.fromarray(pic)
                d = ImageDraw.Draw(img)
                d.polygon([(86, 34), (86, 64), (60, 49)], fill=(240, 240, 240))
                d.polygon([(112, 34), (112, 64), (86, 49)], fill=(240, 240, 240))
                d.text((126, 60), "REWIND", font=self.fonts[30], fill=(240, 240, 240), anchor="ls")
            elif kind == "burn":
                if u < 0.12:
                    a = prev + (255 - prev) * (u / 0.12)
                else:
                    a = (255 - prev) * (1 - (u - 0.12) / 0.88)                       # the negative fades to black
                img = Image.fromarray(a.clip(0, 255).astype(np.uint8))
            self.i += 1
            yield img
        self._audio_noise(kind, n)

    def card(self, act, seconds=4.0):
        num, name, ep, cover = ACTS[act]
        n = round(seconds * FPS)
        art = open_art(self.root / cover).resize((520, 520), Image.LANCZOS)
        for j in range(n):
            t = j / FPS
            a = min(1.0, t / 0.8, (seconds - t) / 0.8)
            img = Image.new("RGB", (W, H), DEEP)
            img.paste(Image.blend(Image.new("RGB", art.size, DEEP), art, a), (W // 2 - 260, 150))
            d = ImageDraw.Draw(img)
            col = tuple(int(c * a) for c in (245, 245, 250))
            d.text((W / 2, 740), "  ".join(num), font=self.fonts[30], fill=col, anchor="mm")
            d.text((W / 2, 820), "   ".join(" ".join(w) for w in name.split()), font=self.fonts[64], fill=col, anchor="mm")
            d.text((W / 2, 900), "  ".join(ep), font=self.fonts[22], fill=tuple(int(c * a) for c in (170, 170, 190)), anchor="mm")
            self.last = np.asarray(img)
            self.i += 1
            yield img
        self._audio_noise("card", n)

    # ---- audio --------------------------------------------------------------------------------------------------

    def _audio_cut(self, path, start, n):
        out = self.tmp / f"a{len(self.parts):04d}.wav"
        L = n / FPS
        subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(path), "-vn",
                        "-ac", "2", "-ar", str(SR), "-af", f"apad,atrim=0:{L:.4f}", "-c:a", "pcm_s16le", str(out)],
                       check=True, stdin=subprocess.DEVNULL)
        self.parts.append(out)

    def _audio_noise(self, kind, n):
        L = round(n / FPS * SR)
        t = np.arange(L) / SR
        rng = np.random.default_rng(len(self.parts))
        white = rng.standard_normal((L, 2)).astype(np.float32)
        pink = np.cumsum(white, axis=0)
        pink -= np.convolve(pink[:, 0], np.ones(400) / 400, mode="same")[:, None]  # drift removed: a hiss
        pink /= np.abs(pink).max() + 1e-9
        env = np.minimum(1, np.minimum(t / 0.05, (t[-1] - t + 1e-3) / 0.05))[:, None]
        if kind == "radio":
            y = 0.14 * pink + 0.03 * white * (rng.random((L, 1)) < 0.002)          # hiss and crackle
        elif kind == "tape":
            y = 0.08 * white
        elif kind == "rewind":
            sweep = np.sin(2 * np.pi * np.cumsum(1500 + 2500 * (t / t[-1])) / SR)[:, None]
            y = 0.06 * white + 0.05 * sweep * (0.6 + 0.4 * np.sin(2 * np.pi * 9 * t))[:, None]
        elif kind == "burn":
            y = 0.2 * pink * np.exp(-t / 0.6)[:, None]
        else:                                                                      # card: near silence
            y = 0.008 * pink
        out = self.tmp / f"a{len(self.parts):04d}.wav"
        sf.write(out, (y * env).astype(np.float32), SR, subtype="PCM_16")
        self.parts.append(out)

    # ---- the whole film -----------------------------------------------------------------------------------------

    def render(self, spec: list[tuple], out: Path) -> Path:
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="songviz_trilogy_") as tmp:
            self.tmp, self.parts = Path(tmp), []
            video = self.tmp / "v.mp4"
            p = open_video_writer(video, W, H, FPS)
            for n, seg in enumerate(spec):
                nxt = self._first(spec[n + 1]) if n + 1 < len(spec) else None
                kind = seg[0]
                if kind == "track":
                    gen = self.track(*seg[1:])
                elif kind == "card":
                    gen = self.card(seg[1])
                elif kind == "end":
                    gen = self.end_card(seg[1])
                else:
                    gen = self.transition(kind, seg[1], nxt, seg[2] if len(seg) > 2 else "")
                for img in gen:
                    p.stdin.write(img.tobytes())
                    if kind == "track":
                        self.i += 1
                print(f"  {seg[0]} {seg[1:]} done", flush=True)
            p.stdin.close()
            if p.wait() != 0:
                raise RuntimeError("ffmpeg failed while encoding")
            lst = self.tmp / "audio.txt"
            lst.write_text("".join(f"file '{a.as_posix()}'\n" for a in self.parts))
            subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(video), "-f", "concat", "-safe", "0",
                            "-i", str(lst), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "320k",
                            "-shortest", "-movflags", "+faststart", str(out)], check=True, stdin=subprocess.DEVNULL)
        return out

    def _first(self, seg):
        if seg[0] != "track":
            return None
        act, k, start = seg[1], seg[2], seg[3]
        a = next(read_frames(self.video(act, k), CARD_IN + start, 1))
        return self.vhs(a) if act == 2 else a


def full_spec(film: Film) -> list[tuple]:
    spec = []
    for act in (1, 2, 3):
        spec.append(("card", act))
        for k in range(len(TRACKS[act])):
            if k and act == 1:
                spec.append(("radio", 2.0, f"{STATIONS[k]} FM"))
            elif k and act == 2:
                spec.append(("tape", 1.0))
            spec.append(("track", act, k, 0.0, film.dur[(act, k)]))
        if act == 1:
            spec.append(("rewind", 4.0))
        elif act == 2:
            spec.append(("burn", 2.5))
    spec.append(("end", 6.0))
    return spec


def test_spec(film: Film) -> list[tuple]:
    """About 3 minutes: the end of Act I with a radio change, the rewind, the Act II card, the start of Act II."""
    d5, d6 = film.dur[(1, 4)], film.dur[(1, 5)]
    return [("track", 1, 4, d5 - 15, d5), ("radio", 2.0, "98 FM"), ("track", 1, 5, 0.0, 25.0),
            ("track", 1, 5, d6 - 15, d6), ("rewind", 4.0), ("card", 2), ("track", 2, 0, 0.0, 60.0),
            ("tape", 1.0), ("track", 2, 1, 0.0, 25.0), ("burn", 2.5), ("card", 3), ("track", 3, 0, 0.0, 20.0)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="songviz.trilogy", description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path, help="the DuskGlass albums folder (holding EP 1, EP 2, EP 3)")
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--test", action="store_true", help="render the ~3 minute test instead of the whole film")
    a = ap.parse_args(argv)
    film = Film(a.root)
    print(film.render(test_spec(film) if a.test else full_spec(film), a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
