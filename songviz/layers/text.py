from __future__ import annotations

import os

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..palette import rgb
from .album import INTRO
from .motion import decode

BOLD_FONTS = [
    "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]
REGULAR_FONTS = [
    "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]


def load_font(size: int, user_font: str | None = None, bold: bool = True):
    for path in ([user_font] if user_font else []) + (BOLD_FONTS if bold else REGULAR_FONTS):
        if path and os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def fmt_time(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 60}:{sec % 60:02d}"


class Text:
    """Title + artist (+ BPM/key with --info), top-left, with a soft shadow; fades in over the first seconds.

    With decode=True the title resolves from scrambled glyphs, letter by letter, while it fades in,
    and scrambles and resolves again at each frame in `again` (the look switches).
    """

    DECODE = 1.5  # seconds for the title to decode

    def __init__(self, ctx, decode: bool = False):
        self.ctx, self.decode, self.again = ctx, decode, []
        cfg, s = ctx.cfg, ctx.s
        self.patch = None
        f = ctx.f
        info = " · ".join(x for x in (f"{f.bpm:.0f} BPM" if f.bpm else "", f.key.upper()) if x) if cfg.info else ""
        if not (cfg.title or cfg.artist or info):
            return
        self.title_f = load_font(int(64 * s), cfg.font, bold=True)
        artist_f = load_font(int(32 * s), cfg.font, bold=False)
        self.pad = int(30 * s)
        lines = []
        if cfg.artist:
            lines.append((cfg.artist.upper(), artist_f, rgb(ctx.palette.colors[-1] * 0.5 + 255 * 0.5)))
        if info:
            info_f = load_font(int(24 * s), cfg.font, bold=False)
            if "·" in info and bytes(info_f.getmask("·")) == bytes(info_f.getmask("")):  # no middle dot: draws the missing-glyph box
                info_f = load_font(int(24 * s), bold=False)
            lines.append((info, info_f, (190, 190, 210)))
        self.rest = lines
        self.pos = (int(0.045 * ctx.W) - self.pad, int(0.06 * ctx.H) - self.pad)
        self.rgb, self.alpha = self._build(cfg.title)
        self.patch = True

    def _build(self, title):
        """The text block (with its shadow) as an RGB image and an alpha mask."""
        s, pad = self.ctx.s, self.pad
        lines = ([(title, self.title_f, (255, 255, 255))] if title else []) + self.rest
        probe = ImageDraw.Draw(Image.new("L", (1, 1)))
        w = max(probe.textbbox((0, 0), txt, font=fn)[2] for txt, fn, _ in lines) + 2 * pad
        h = sum(probe.textbbox((0, 0), txt, font=fn)[3] for txt, fn, _ in lines) + int(14 * s) + 2 * pad

        txt_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(txt_layer)
        y = pad
        for txt, fn, col in lines:
            d.text((pad, y), txt, font=fn, fill=col + (255,))
            y += d.textbbox((0, 0), txt, font=fn)[3] + int(14 * s)
        shadow_a = txt_layer.getchannel("A").filter(ImageFilter.GaussianBlur(10 * s)).point(lambda a: int(a * 0.8))
        shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        shadow.putalpha(shadow_a)
        patch = Image.alpha_composite(shadow, txt_layer)
        return patch.convert("RGB"), patch.getchannel("A")

    def overlay(self, img: Image.Image, i: int):
        if self.patch is None:
            return
        t = i / self.ctx.fps
        start = (INTRO - 0.8) if self.ctx.cfg.album else 0.3  # after the album intro, if any
        a = min(1.0, max(0.0, (t - start) / 1.5))
        a = a * a * (3 - 2 * a)
        if a <= 0:
            return
        rgb_, alpha = self.rgb, self.alpha
        x = (t - start) / self.DECODE
        past = [k for k in self.again if k <= i]
        if past and t - start > self.DECODE:
            x = (i - past[-1]) / self.ctx.fps / self.DECODE
        if self.decode and self.ctx.cfg.title and x < 1:
            rgb_, alpha = self._build(decode(self.ctx.cfg.title, x, i // 2))  # new glyphs every 2 frames
        mask = alpha if a >= 1 else alpha.point(lambda v: int(v * a))
        img.paste(rgb_, self.pos, mask)


class Timeline:
    """Thin progress bar with elapsed / total time along the bottom edge."""

    def __init__(self, ctx):
        self.ctx = ctx
        s = ctx.s
        self.font = load_font(int(22 * s), ctx.cfg.font, bold=False)
        self.x0, self.x1 = 0.045 * ctx.W, 0.87 * ctx.W
        self.y = ctx.H - 0.035 * ctx.H
        self.w = max(2, int(4 * s))
        self.total = fmt_time(ctx.f.duration)

    def overlay(self, img: Image.Image, i: int):
        ctx = self.ctx
        t = i / ctx.fps
        p = min(1.0, t / max(ctx.f.duration, 1e-6))
        d = ImageDraw.Draw(img)
        xe = self.x0 + p * (self.x1 - self.x0)
        d.line((self.x0, self.y, self.x1, self.y), fill=(70, 70, 90), width=self.w)
        col = rgb(ctx.palette.at(0.0, t))
        d.line((self.x0, self.y, xe, self.y), fill=col, width=self.w)
        r = self.w * 1.6
        d.ellipse((xe - r, self.y - r, xe + r, self.y + r), fill=(255, 255, 255))
        label = f"{fmt_time(t)} / {self.total}"
        d.text((self.x1 + 22 * ctx.s, self.y), label, font=self.font, fill=(210, 210, 225), anchor="lm")


class Caption:
    """A big text hook at the start of a clip (Shorts): bold white with a heavy dark outline, wrapped
    to fit, between the title block and the ring; holds for HOLD s, then fades.

    With decode=True (sci-fi themes) it arrives as a transmission: a small mono label types in above
    it, the caption resolves from scrambled glyphs in DECODE s and HUD brackets draw themselves around it.
    """

    HOLD, FADE = 2.6, 0.5
    DECODE = 0.6

    def __init__(self, ctx, text: str, first: int, decode: bool = False, label: str = ""):
        self.ctx, self.first, self.decode, self.label = ctx, first, decode, label.replace(".", "")
        text = text.replace("…", " ").replace(".", "")  # no full stops in Shorts
        W, H, s = ctx.W, ctx.H, ctx.s
        size = int(74 * s)
        probe = ImageDraw.Draw(Image.new("L", (1, 1)))
        while True:  # wrap to 86% of the width, shrinking the font if a single word is too wide
            font = load_font(size, ctx.cfg.font, bold=True)
            lines, line = [], ""
            for word in text.split():
                trial = f"{line} {word}".strip()
                if probe.textbbox((0, 0), trial, font=font)[2] <= 0.86 * W or not line:
                    line = trial
                else:
                    lines.append(line)
                    line = word
            lines.append(line)
            if all(probe.textbbox((0, 0), l, font=font)[2] <= 0.86 * W for l in lines) or size < 30:
                break
            size -= 6
        self.lines, self.font, self.size = lines, font, size
        self.pad, self.stroke = int(40 * s), max(3, int(9 * s))
        self.lh = int(size * 1.15)
        self.tw = max(probe.textbbox((0, 0), l, font=font)[2] for l in lines)
        if decode:
            from .space import mono_font  # the HUD's font
            self.mono = mono_font(int(30 * s))
        self.top = int(46 * s) if decode else 0  # room for the label
        self.rgb, self.alpha = self._build(lines, 1.0, 1.0)
        self.pos = (0, int(0.165 * H) - self.pad)  # between the title block and the ring (label pushes it down)

    def _build(self, lines, frame: float, typed: float):
        """The caption patch; `frame` 0..1 draws the brackets in, `typed` 0..1 types the label."""
        W, s, pad, lh, top = self.ctx.W, self.ctx.s, self.pad, self.lh, self.top
        patch = Image.new("RGBA", (W, top + lh * len(lines) + 2 * pad), (0, 0, 0, 0))
        d = ImageDraw.Draw(patch)
        for k, l in enumerate(lines):
            d.text((W // 2, top + pad + k * lh), l, font=self.font, fill=(255, 255, 255, 255), anchor="ma",
                   stroke_width=self.stroke, stroke_fill=(20, 8, 30, 255))
        if self.decode:
            from .motion import draw_partial
            col = tuple(int(c) for c in self.ctx.palette.colors[0]) + (255,)
            x0, x1 = W / 2 - self.tw / 2 - 24 * s, W / 2 + self.tw / 2 + 24 * s
            y0, y1 = top + pad * 0.6, top + pad + lh * len(lines) + pad * 0.1
            c = 34 * s
            for (x, y, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
                draw_partial(d, [(x, y + dy * c), (x, y), (x + dx * c, y)], frame, fill=col, width=max(2, int(4 * s)))
            if self.label and typed > 0:
                txt = self.label[:int(round(typed * len(self.label)))] + ("_" if typed < 1 else "")
                d.text((x0, top + pad * 0.6 - 10 * s), txt, font=self.mono, fill=col, anchor="ls",
                       stroke_width=max(2, int(4 * s)), stroke_fill=(20, 8, 30, 255))
        return patch.convert("RGB"), patch.getchannel("A")

    def overlay(self, img: Image.Image, i: int):
        t = (i - self.first) / self.ctx.fps
        if t < 0 or t > self.HOLD + self.FADE:
            return
        rgb_, alpha = self.rgb, self.alpha
        if self.decode and t < self.DECODE:
            x = t / self.DECODE
            lines = [decode(l, x, i // 2 + 7 * k) for k, l in enumerate(self.lines)]  # new glyphs every 2 frames
            rgb_, alpha = self._build(lines, x, min(1.0, t / (self.DECODE * 0.8)))
        a = 1.0 if t <= self.HOLD else 1 - (t - self.HOLD) / self.FADE
        mask = alpha if a >= 1 else alpha.point(lambda v: int(v * a))
        img.paste(rgb_, self.pos, mask)
