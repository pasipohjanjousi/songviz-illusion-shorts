"""Dragon Coin set pieces: dragon breath on the biggest drop, coin-flip look transitions."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from ..palette import rgb
from .coins import FACE, RIM, SHINE

# Flame colour by age (0 = just breathed, 1 = gone): white-hot, gold, orange, ember red.
FLAME = [(0.0, (255, 250, 225)), (0.25, (255, 205, 70)), (0.55, (255, 115, 15)), (1.0, (110, 15, 0))]


def flame_colour(t: float) -> tuple[float, float, float]:
    for (t0, c0), (t1, c1) in zip(FLAME, FLAME[1:]):
        if t <= t1:
            u = (t - t0) / (t1 - t0)
            return tuple(a + (b - a) * u for a, b in zip(c0, c1))
    return FLAME[-1][1]


class Breath:
    """A stream of fire from off-screen left that sweeps across the frame on the biggest drop.

    Hundreds of flame puffs, each growing and cooling as it travels; the neon bloom and trails
    turn them into one glowing blast. Precomputed from the drop frame, so frames stay pure.
    """

    SWEEP, LIFE, RATE = 1.6, 0.9, 30  # seconds of breathing, seconds a puff lives, puffs per frame

    def __init__(self, ctx, seed: int = 21):
        self.ctx = ctx
        drops = ctx.f.drops or []
        self.start = max(drops, key=lambda d: d[1])[0] if drops else None
        if self.start is None:
            return
        fps, W, H, M = ctx.fps, ctx.W, ctx.H, ctx.M
        rng = np.random.default_rng([seed, self.start])
        n = int(self.SWEEP * fps) * self.RATE
        e = np.repeat(np.arange(int(self.SWEEP * fps)), self.RATE)          # emission frame
        sweep = e / (self.SWEEP * fps)
        self.emit = e + self.start
        self.theta = -0.3 + 0.5 * sweep + rng.normal(0, 0.07, n)            # aims upward, sweeps down
        self.speed = 1.5 * W / fps * rng.uniform(0.75, 1.2, n)
        self.size = M * rng.uniform(0.6, 1.4, n)
        self.origin = (-0.06 * W, 0.52 * H)                                  # below the title block
        self.life = int(self.LIFE * fps)

    def draw(self, d, i: int):
        if self.start is None or not (self.start <= i < self.start + self.SWEEP * self.ctx.fps + self.life):
            return
        age = i - self.emit
        live = np.nonzero((age >= 0) & (age < self.life))[0]
        ox, oy = self.origin
        rise = 0.15 * self.ctx.M / self.ctx.fps ** 2
        for k in live[np.argsort(-age[live])]:                              # oldest (largest) first
            a = int(age[k])
            t = a / self.life
            x = ox + math.cos(self.theta[k]) * self.speed[k] * a
            y = oy + math.sin(self.theta[k]) * self.speed[k] * a - rise * a * a   # hot air rises
            r = self.size[k] * (0.012 + 0.075 * t)
            d.ellipse((x - r, y - r, x + r, y + r), fill=rgb(flame_colour(t), (1 - t) ** 1.2))


def gold(d: int) -> Image.Image:
    """Polished gold disc: light from the top left, shading to deep gold at the far edge."""
    y, x = np.mgrid[0:d, 0:d] / max(d - 1, 1)
    light = np.clip(1 - np.hypot(x - 0.3, y - 0.25) / 1.1, 0, 1)[..., None]
    shine, face, rim = (np.array(c, np.float32) for c in (SHINE, FACE, RIM))
    a = np.where(light > 0.5, face + (shine - face) * (light - 0.5) * 2, rim + (face - rim) * light * 2)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def coin_face(d: int, art: Image.Image | None) -> Image.Image:
    """A d x d coin face with a gold rim: the album art inside if given, else embossed gold."""
    im = gold(d)
    g = ImageDraw.Draw(im)
    inner = int(d * 0.07)
    if art is not None:
        im.paste(art.convert("RGB").resize((d - 2 * inner, d - 2 * inner), Image.LANCZOS), (inner, inner),
                 circle_mask(d - 2 * inner))
    else:
        g.ellipse((d * 0.16, d * 0.16, d * 0.84, d * 0.84), outline=RIM, width=max(2, d // 40))
        c, s = d / 2, d * 0.2                                                # the ♦ from the Dragon Coin logo
        g.polygon([(c, c - s), (c + s * 0.6, c), (c, c + s), (c - s * 0.6, c)], fill=RIM)
    g.ellipse((inner, inner, d - inner, d - inner), outline=RIM, width=max(2, d // 90))
    return im


def circle_mask(d: int) -> Image.Image:
    big = Image.new("L", (d * 2, d * 2), 0)
    ImageDraw.Draw(big).ellipse((0, 0, d * 2 - 1, d * 2 - 1), fill=255)
    return big.resize((d, d), Image.LANCZOS)


class CoinFlip:
    """At every auto-mode switch a giant coin spins in, hides the cut at its biggest, spins away.

    Three half-turns over FLIP s; the album-art side faces the viewer, biggest, at the cut,
    the embossed gold side shows on the way in and out.
    """

    FLIP = 1.2

    def __init__(self, ctx, switches: list[int]):
        self.ctx, self.switches = ctx, switches
        self.D = int(0.95 * ctx.M)
        art = Image.open(ctx.cfg.album) if ctx.cfg.album else None
        self.front, self.back = coin_face(self.D, art), coin_face(self.D, None)
        self.mask = circle_mask(self.D)
        self.half = int(self.FLIP * ctx.fps / 2)

    def overlay(self, img: Image.Image, i: int):
        for s in self.switches:
            if abs(i - s) <= self.half:
                break
        else:
            return
        p = (i - s + self.half) / (2 * self.half)                           # 0..1 across the flip
        phi = math.pi * (3 * p - 0.5)                                       # edge-on at both ends
        c = math.cos(phi)
        scale = math.sin(math.pi * p) ** 0.6                                # biggest at the cut
        h = int(self.D * scale)
        w = int(h * abs(c))
        if w < 2 or h < 2:
            return
        face = (self.front if c < 0 else self.back).resize((w, h), Image.BILINEAR)  # album art at the cut
        # Shade the face as it turns away from the light.
        face = face.point(lambda v: int(v * (0.55 + 0.45 * abs(c))))
        ctx = self.ctx
        img.paste(face, (int(ctx.cx - w / 2), int(ctx.cy - h / 2)), self.mask.resize((w, h), Image.BILINEAR))
