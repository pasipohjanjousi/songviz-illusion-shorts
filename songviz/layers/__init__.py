"""Visual layers.

Every layer is constructed once per render process with a `Ctx` and is then asked
for frame `i`. Layers are pure functions of the frame index (all state is precomputed
in `Features`), so frames can be rendered in any order / in parallel.

Kinds of hooks a layer may implement:
  draw(draw, i)    — draw onto the additive "neon" canvas (gets the glow treatment)
  overlay(img, i)  — paint directly onto the final frame after glow compositing
"""
from .album import Album
from .background import Background
from .bars import Bars
from .circular import Ring
from .looks import Aurora, Peaks, Rings, Tunnel
from .particles import Particles
from .text import Text, Timeline
from .waveform import Waveform

__all__ = ["Album", "Aurora", "Background", "Bars", "Peaks", "Ring", "Rings", "Tunnel", "Particles", "Text", "Timeline", "Waveform"]
