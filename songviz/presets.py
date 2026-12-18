"""Named looks. Each preset is a list of layers plus per-layer options."""

ALL_LAYERS = ("background", "particles", "ring", "bars", "wave", "rings", "tunnel", "aurora", "peaks", "stacks", "planet", "warpfield", "gargantua", "sunburst",
              "text", "timeline")

PRESETS = {
    # The default: everything that looks cool together.
    "neon": {
        "layers": ["background", "particles", "ring", "wave", "text"],
        "wave": {"y": 0.90, "amp": 0.05},
        "flash": 0.10,
    },
    "circle": {
        "layers": ["background", "ring", "text"],
        "flash": 0.06,
    },
    "bars": {
        "layers": ["background", "particles", "bars", "text"],
        "flash": 0.06,
    },
    "wave": {
        "layers": ["background", "particles", "wave", "text"],
        "wave": {"y": 0.55, "amp": 0.22, "width": 4.0, "x0": 0.0, "x1": 1.0},
        "flash": 0.05,
    },
    "minimal": {
        "layers": ["background", "wave", "text", "timeline"],
        "wave": {"y": 0.55, "amp": 0.12, "width": 2.5, "x0": 0.2, "x1": 0.8},
        "flash": 0.0,
    },
    "rings": {
        "layers": ["background", "particles", "rings", "text"],
        "flash": 0.06,
    },
    "tunnel": {
        "layers": ["background", "tunnel", "particles", "text"],
        "flash": 0.06,
    },
    "aurora": {
        "layers": ["background", "aurora", "text"],
        "flash": 0.04,
    },
    "peaks": {
        "layers": ["background", "particles", "peaks", "text"],
        "flash": 0.05,
    },
    "stacks": {
        "layers": ["background", "particles", "stacks", "text"],
        "flash": 0.05,
    },
    "orbit": {
        "layers": ["background", "particles", "planet", "text"],
        "flash": 0.06,
    },
    "gargantua": {
        "layers": ["background", "gargantua", "text"],
        "flash": 0.05,
    },
    "sunburst": {
        "layers": ["background", "sunburst", "text"],
        "flash": 0.04,
    },
    "warp": {
        "layers": ["background", "warpfield", "text"],
        "flash": 0.07,
    },
}
