"""Dragon Coin theme: gold coins that rain on kicks, bounce on the floor and explode on drops.

Every coin's path is simulated once up front from the song's kicks (fixed seed), so a frame is
still a pure function of its index and parallel chunks agree.
"""
from __future__ import annotations

import math

import numpy as np

from PIL import ImageDraw

from ..palette import rgb

RIM, FACE, BACK, SHINE = (120, 72, 12), (255, 200, 60), (205, 140, 35), (255, 240, 170)


class Coins:
    """Coins rain on kicks and burst out of the ring on drops; they bounce, and with `pile` the
    ones that come to rest stay, building a treasure pile along the bottom over the song."""

    trail = False  # solid objects: crisp, not smeared

    def __init__(self, ctx, seed: int = 11, rate: float = 1.0, pile: bool = True, burst: int = 40):
        self.ctx = ctx
        f, M, W, H, fps = ctx.f, ctx.M, ctx.W, ctx.H, ctx.fps
        self.floor = 0.95 * H
        g = 2.4 * M / fps ** 2                    # px per frame^2
        self.coins = []                            # flying: (start, xs, ys, r, spin0, spin_rate, alpha)
        self.landed = []                           # pile: (frame, x, y, r, shade), in landing order
        n = len(f.beat)

        # Pile surface over time: per bin, (landing frame, thickness) of each coin resting there.
        # Height at frame i sums the coins landed by then, whatever order they were simulated in.
        self.bin_w = 0.03 * M
        nbins = int(W / self.bin_w) + 1
        steps = [[] for _ in range(nbins)]
        max_h = 0.1 * H

        def height(b, i):
            return sum(th for fr, th in steps[b] if fr <= i)

        def bin_of(x):
            return min(nbins - 1, max(0, int(x / self.bin_w)))

        def settle(i, x, r, rng):
            """Place a resting coin on the pile; slide to a lower neighbour if it's steep."""
            b = bin_of(x)
            for _ in range(4):
                h = height(b, i)
                lower = [c for c in (b - 1, b + 1) if 0 <= c < nbins and height(c, i) < h - r * 0.9]
                if not lower:
                    break
                b = lower[0] if len(lower) == 1 else lower[int(rng.integers(2))]
            h = height(b, i)
            if h > max_h:
                return False                        # pile is full here: this coin fades away instead
            x = (b + rng.uniform(0.15, 0.85)) * self.bin_w
            steps[b].append((i, r * 0.42))
            self.landed.append((i, x, self.floor - h - r * 0.3, r, rng.uniform(0.7, 1.0)))
            return True

        def launch(rng, start, x, y, vx, vy, r):
            spin = rng.uniform(0, 2 * math.pi), rng.uniform(4, 11) * rng.choice([-1, 1]) / fps  # before flight
            xs, ys, alpha = [], [], []
            bounces, rest, k = 0, 0, 0
            while start + k < n and k < 12 * fps:
                i = start + k
                surface = self.floor - (height(bin_of(x), i) if pile else 0.0)
                vy += g
                x += vx
                y += vy
                if y > surface - r and vy > 0:              # ping: bounce, losing energy
                    y = surface - r
                    vy *= -0.5
                    vx *= 0.8
                    bounces += 1
                    if bounces > 3 or abs(vy) < 2 * g:
                        vy, vx = 0.0, 0.0
                        if pile and settle(i, x, r, rng):
                            break                           # it's part of the pile now
                if vy == 0.0 and y >= surface - r - 0.5:
                    rest += 1
                a = 1.0 - rest / (0.6 * fps)
                if a <= 0 or x < -3 * r or x > W + 3 * r:
                    break
                xs.append(x)
                ys.append(y)
                alpha.append(a)
                k += 1
            if xs:
                self.coins.append((start, np.array(xs), np.array(ys), r, *spin, np.array(alpha)))

        # Each kick/drop seeds its own generator and coins are simulated in launch order, so a
        # preview gets exactly the full render's coins and pile.
        events = []
        for b in f.beat_frames:                              # rain: a few coins per kick, more when loud
            if 2 * fps <= b < n:
                events.append((int(b), 0))
        self.drops = [b for b, _ in f.drops or []]
        events += [(b, 1) for b in self.drops if b < n]      # bursts out of the ring on drops
        for b, kind in sorted(events):
            count = np.random.default_rng([seed, kind, b]).poisson(
                rate * (0.35 + 1.4 * float(f.beat[b]) * min(1.0, float(f.rms[b])))) if kind == 0 else burst
            for j in range(count):
                rng = np.random.default_rng([seed, kind, b, j + 1])      # one generator per coin
                if kind == 0:
                    r = rng.uniform(0.017, 0.03) * M
                    launch(rng, b, rng.uniform(0.03, 0.97) * W, -r, rng.normal(0, 0.03) * M / fps,
                           rng.uniform(0.0, 0.3) * M / fps, r)
                else:
                    a = rng.uniform(-math.pi, 0)                    # upward half, then gravity
                    sp = rng.uniform(0.9, 1.9) * M / fps
                    r = rng.uniform(0.02, 0.036) * M
                    launch(rng, b, ctx.cx, ctx.cy, math.cos(a) * sp, math.sin(a) * sp - 0.3 * M / fps, r)
        self.starts = np.array([c[0] for c in self.coins], dtype=int)
        self.ends = self.starts + np.array([len(c[1]) for c in self.coins], dtype=int)
        self.landed.sort(key=lambda c: c[0])
        self.land_frames = np.array([c[0] for c in self.landed], dtype=int)

    def _active(self, i):
        for j in np.nonzero((self.starts <= i) & (self.ends > i))[0]:
            start, xs, ys, r, spin0, rate, alpha = self.coins[j]
            k = i - start
            yield start, k, xs[k], ys[k], r, math.cos(spin0 + rate * k), alpha[k]

    def draw(self, d, i: int):
        """Soft gold halo on the neon canvas; the bloom turns it into the coin's glow."""
        for _, _, x, y, r, c, a in self._active(i):
            w = r * max(0.14, abs(c)) * 1.1
            d.ellipse((x - w, y - r * 1.1, x + w, y + r * 1.1), fill=rgb(FACE, 0.55 * a))

    def overlay(self, img, i: int):
        """The pile, then the flying coins, drawn crisp on top of the glow (alpha-blended so they can fade)."""
        d = ImageDraw.Draw(img, "RGBA")
        for fr, x, y, r, shade in self.landed[:int(np.searchsorted(self.land_frames, i, side="right"))]:
            d.ellipse((x - r, y - r * 0.4, x + r, y + r * 0.4), fill=RIM + (255,))       # lying flat
            face = tuple(int(v * shade) for v in FACE)
            d.ellipse((x - r * 0.86, y - r * 0.36, x + r * 0.86, y + r * 0.26), fill=face + (255,))
            if (fr + i // 9) % 23 == 0:                                                 # the pile glitters
                L = 1.2 * r
                d.line((x - L, y - r * 0.1, x + L, y - r * 0.1), fill=SHINE + (230,), width=max(1, int(r / 8)))
                d.line((x, y - r * 0.1 - L, x, y - r * 0.1 + L), fill=SHINE + (230,), width=max(1, int(r / 8)))
        for start, k, x, y, r, c, a in self._active(i):
            A = int(255 * a)
            w = r * max(0.14, abs(c))                                 # edge-on when |cos| is small
            d.ellipse((x - w, y - r, x + w, y + r), fill=RIM + (A,))
            wi, ri = w * 0.8, r * 0.8
            d.ellipse((x - wi, y - ri, x + wi, y + ri), fill=(FACE if c > 0 else BACK) + (A,))
            if abs(c) > 0.45:                                         # embossed centre + shine
                d.ellipse((x - wi * 0.45, y - ri * 0.45, x + wi * 0.45, y + ri * 0.45), outline=RIM + (A // 2,),
                          width=max(1, int(r / 10)))
                d.ellipse((x - wi * 0.6, y - ri * 0.65, x - wi * 0.1, y - ri * 0.2), fill=SHINE + (int(A * 0.8),))
            if c > 0.93 and (start + k // 6) % 5 == 0:               # glint as it faces the camera
                L, lw = 1.9 * r, max(1, int(r / 7))
                d.line((x - L, y, x + L, y), fill=SHINE + (A,), width=lw)
                d.line((x, y - L, x, y + L), fill=SHINE + (A,), width=lw)


class CoinStacks:
    """Spectrum as stacks of gold coins (bass left), each with a floating coin as its peak cap."""

    trail = False

    def __init__(self, ctx, columns: int = 22):
        self.ctx = ctx
        W, H = ctx.W, ctx.H
        self.n = columns
        nb = ctx.f.spectrum.shape[1]
        self.groups = np.array_split(np.arange(nb), columns)
        x0, x1 = 0.07 * W, 0.93 * W
        step = (x1 - x0) / columns
        self.xs = x0 + (np.arange(columns) + 0.5) * step
        self.w = step * 0.4                          # coin half-width
        self.h = self.w * 0.34                       # half-height of a coin seen from above the rim
        self.gap = self.h * 0.85                     # vertical step between stacked coins
        self.base = 0.8 * H
        self.max_coins = int(0.45 * H / self.gap)

    def levels(self, i):
        f = self.ctx.f
        v = np.array([f.spectrum[i][g].mean() for g in self.groups])
        p = np.array([f.peaks[i][g].mean() for g in self.groups])
        return v, p

    def draw(self, d, i: int):
        """Warm glow behind each stack for the bloom."""
        v, _ = self.levels(i)
        tint = self.ctx.palette.at(np.arange(self.n) / self.n, i / self.ctx.fps)
        for k in range(self.n):
            top = self.base - int(v[k] * self.max_coins) * self.gap
            x, w = self.xs[k], self.w
            d.rectangle((x - w, top - self.h, x + w, self.base + self.h), fill=rgb(np.array(FACE) * 0.6 + tint[k] * 0.4, 0.35))

    def overlay(self, img, i: int):
        d = ImageDraw.Draw(img)
        v, p = self.levels(i)
        tint = self.ctx.palette.at(np.arange(self.n) / self.n, i / self.ctx.fps)
        w, h = self.w, self.h
        for k in range(self.n):
            x = self.xs[k]
            face = tuple(int(c) for c in np.array(FACE) * 0.8 + tint[k] * 0.2)
            count = max(1, int(v[k] * self.max_coins))
            for j in range(count):                      # bottom up: each coin covers the one below
                y = self.base - j * self.gap
                d.ellipse((x - w, y - h, x + w, y + h), fill=RIM)
                d.ellipse((x - w * 0.92, y - h, x + w * 0.92, y + h * 0.55), fill=face if j % 2 else BACK)
            yt = self.base - (count - 1) * self.gap        # shiny top coin
            d.ellipse((x - w * 0.9, yt - h * 0.95, x + w * 0.9, yt + h * 0.5), fill=face)
            d.ellipse((x - w * 0.5, yt - h * 0.7, x, yt - h * 0.1), fill=SHINE)
            yp = self.base - p[k] * self.max_coins * self.gap - 3 * self.gap    # peak: a floating coin
            if yp < yt - 2 * self.gap:
                d.ellipse((x - w * 0.8, yp - h * 0.8, x + w * 0.8, yp + h * 0.8), fill=RIM)
                d.ellipse((x - w * 0.65, yp - h * 0.7, x + w * 0.65, yp + h * 0.45), fill=SHINE)
