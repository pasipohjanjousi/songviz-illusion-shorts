from __future__ import annotations

from ..palette import open_art
from PIL import Image, ImageChops

INTRO = 4.0   # seconds the album cover owns the start
OUTRO = 6.0   # default outro length, used when no kick lands in the window below
OUTRO_MIN, OUTRO_MAX = 5.5, 12.0  # outro starts on the last kick this far before the end (YouTube end screens need 5+ s)


def smooth(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


class Album:
    """Album cover intro and outro.

    Intro: the visuals start dimmed, the cover fades in large with a slow push-in, then
    shrinks into the ring's centre while fading out. Outro: it fades back in on the song's last
    kick. In between, a small badge sits in the top-right corner (cfg.badge).
    The cover is screen-blended, so a black background vanishes and only the art glows.
    """

    def __init__(self, ctx):
        self.ctx = ctx
        self.size = int(0.78 * ctx.M)
        self.cover = open_art(ctx.cfg.album).resize((self.size, self.size), Image.LANCZOS)
        self.black = Image.new("RGB", (ctx.W, ctx.H))
        self.end = ctx.f.duration
        f = ctx.f
        late = [b / f.fps for b in f.beat_frames if OUTRO_MIN <= self.end - b / f.fps <= OUTRO_MAX]
        self.outro = late[-1] if late else self.end - OUTRO
        self.badge = None
        if ctx.cfg.badge:
            b = max(24, int(0.1 * ctx.M))
            self.badge = self.cover.resize((b, b), Image.LANCZOS)
            margin = int(0.035 * ctx.M)
            self.badge_pos = (ctx.W - margin - b, margin)

    def state(self, t: float) -> tuple[float, float, float, float]:
        """(cover opacity, cover scale, dim of the visuals, move toward the ring 0..1) at time t."""
        if t < INTRO:
            fade_in = smooth(t / 0.8)
            leave = smooth((t - (INTRO - 1.0)) / 1.0)  # last second: shrink into the ring
            return fade_in * (1 - leave), (0.92 + 0.08 * t / INTRO) * (1 - 0.7 * leave), 0.7 * (1 - leave), leave
        if t >= self.outro and self.outro > INTRO + 5:  # no outro on very short clips
            a = smooth((t - self.outro) / 1.5)
            return a, 0.95 + 0.05 * a, 0.7 * a, 0.0
        return 0.0, 1.0, 0.0, 0.0

    def badge_alpha(self, t: float) -> float:
        """Badge visible between intro and outro, fading over 1 s at each end."""
        return 0.85 * smooth(t - INTRO) * smooth(self.outro - t)

    def overlay(self, img: Image.Image, i: int):
        ctx = self.ctx
        t = i / ctx.fps
        a, scale, dim, move = self.state(t)
        if dim > 0:
            img.paste(Image.blend(img, self.black, dim))
        ba = self.badge_alpha(t) if self.badge else 0.0
        if ba > 0.004:
            box = self.badge_pos + (self.badge_pos[0] + self.badge.width, self.badge_pos[1] + self.badge.height)
            badge = self.badge.point(lambda v: int(v * ba))
            img.paste(ImageChops.screen(img.crop(box), badge), box[:2])
        if a <= 0.004:
            return
        d = max(2, int(self.size * scale))
        cover = self.cover.resize((d, d), Image.BILINEAR).point(lambda v: int(v * a))
        # Centre drifts from the frame middle to the ring centre as it leaves.
        cx = ctx.W / 2 + (ctx.cx - ctx.W / 2) * move
        cy = ctx.H / 2 + (ctx.cy - ctx.H / 2) * move
        x, y = int(round(cx - d / 2)), int(round(cy - d / 2))
        box = (max(0, x), max(0, y), min(ctx.W, x + d), min(ctx.H, y + d))
        region = img.crop(box)
        part = cover.crop((box[0] - x, box[1] - y, box[2] - x, box[3] - y))
        img.paste(ImageChops.screen(region, part), box[:2])
