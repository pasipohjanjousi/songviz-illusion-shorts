from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from ..palette import open_art, rgb
from .background import is_video


def fit_in_circle(img: Image.Image, d: int) -> Image.Image:
    """Cover art on a d x d dark square, scaled so (nearly) all of it shows inside the circle.

    Round art on black already fits and stays full size; square art (a title along the bottom
    edge, corner decorations) shrinks until 99.5% of its non-dark pixels are inside, so only
    stray corner bits get trimmed.
    """
    img = ImageOps.fit(img, (d, d), Image.LANCZOS)
    lum = np.asarray(img.convert("L").resize((256, 256)), np.float32)
    y, x = np.mgrid[0:256, 0:256]
    dist = np.hypot(x - 127.5, y - 127.5) / 128
    reach = float(np.percentile(dist[lum > 40], 99.5)) if (lum > 40).any() else 1.0
    scale = min(1.0, 0.98 / max(reach, 1e-3))
    if scale >= 0.999:
        return img
    s = max(2, int(d * scale))
    out = Image.new("RGB", (d, d), (8, 6, 16))
    out.paste(img.resize((s, s), Image.LANCZOS), ((d - s) // 2, (d - s) // 2))
    return out


class Ring:
    """Mirrored radial spectrum around a pulsing centre disc (cover art if given)."""

    def __init__(self, ctx):
        self.ctx = ctx
        M, s = ctx.M, ctx.s
        self.base_r = 0.19 * M
        self.max_len = 0.17 * M
        self.pulse = 0.07
        nb = ctx.f.spectrum.shape[1]
        # Bass at the top, highs at the bottom, mirrored left/right.
        half = -math.pi / 2 + (np.arange(nb) + 0.5) / nb * math.pi
        self.angles = np.concatenate([half, math.pi - half])
        self.band = np.concatenate([np.arange(nb), np.arange(nb)])
        self.u = np.concatenate([np.arange(nb), np.arange(nb)]) / nb
        self.bar_w = max(2, int(2 * math.pi * self.base_r / len(self.angles) * 0.55))

        # Centre disc: cover art, or a dark disc. Pre-rendered at the largest size with an
        # antialiased circular mask; scaled per frame.
        dmax = int(2 * self.base_r * (1 + self.pulse)) + 2
        self.dmax = dmax
        bg = ctx.cfg.bg
        cover = ctx.cfg.cover or (bg if bg and not is_video(bg) else None)
        if cover:
            self.disc = fit_in_circle(open_art(cover), dmax)
        else:
            y, x = np.ogrid[-1:1:dmax * 1j, -1:1:dmax * 1j]
            r = np.sqrt(x ** 2 + y ** 2)
            c = np.asarray(ctx.palette.colors[0], np.float32)
            a = np.array([8, 6, 16], np.float32) + (c * 0.12) * np.clip(1 - r, 0, 1)[..., None]
            self.disc = Image.fromarray(a.clip(0, 255).astype(np.uint8))
        big = Image.new("L", (dmax * 4, dmax * 4), 0)
        ImageDraw.Draw(big).ellipse((0, 0, dmax * 4 - 1, dmax * 4 - 1), fill=255)
        self.mask = big.resize((dmax, dmax), Image.LANCZOS)
        self.edge_w = max(2, int(3 * s))

    def radius(self, i):
        return self.base_r * (1 + self.pulse * float(self.ctx.f.beat[i]))

    def draw(self, d, i: int):
        ctx = self.ctx
        t = i / ctx.fps
        r0 = self.radius(i) + 8 * ctx.s
        v = ctx.f.spectrum[i][self.band]
        length = 4 * ctx.s + v * self.max_len
        ca, sa = np.cos(self.angles), np.sin(self.angles)
        x0, y0 = ctx.cx + r0 * ca, ctx.cy + r0 * sa
        x1, y1 = ctx.cx + (r0 + length) * ca, ctx.cy + (r0 + length) * sa
        cols = ctx.palette.at(self.u, t)
        for k in range(len(v)):
            d.line((x0[k], y0[k], x1[k], y1[k]), fill=rgb(cols[k], 0.45 + 0.55 * v[k]), width=self.bar_w)
        # Glowing edge around the disc.
        rr = self.radius(i) + 2 * ctx.s
        edge = rgb(ctx.palette.at(0.0, t), 0.6 + 0.4 * float(ctx.f.beat[i]))
        d.ellipse((ctx.cx - rr, ctx.cy - rr, ctx.cx + rr, ctx.cy + rr), outline=edge, width=self.edge_w)

    def overlay(self, img: Image.Image, i: int):
        ctx = self.ctx
        dia = max(2, int(round(2 * self.radius(i))))
        disc = self.disc.resize((dia, dia), Image.BILINEAR)
        mask = self.mask.resize((dia, dia), Image.BILINEAR)
        img.paste(disc, (int(round(ctx.cx - dia / 2)), int(round(ctx.cy - dia / 2))), mask)
