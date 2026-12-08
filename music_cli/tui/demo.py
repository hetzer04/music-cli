"""Offline demo frame (`mc ui --snapshot`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .lyrics import Lyrics
from .models import Track
from .scene import SceneRenderer, SceneState


def render_demo(out: Path, width: int = 1100, height: int = 380) -> None:
    yy, xx = np.mgrid[:400, :400]
    cover = Image.fromarray(
        np.dstack([(xx * 0.6).clip(0, 255), (yy * 0.3 + 60).clip(0, 255), (255 - xx * 0.5).clip(0, 255)]).astype("uint8")
    )
    r = SceneRenderer(width, height)
    r.set_cover("demo", cover)
    words = ["Neon rain on the avenue", "Needle drops and the room goes slow", "Every groove is a memory", "Spin it round and let it glow"]
    st = SceneState(
        track=Track("Demo Track", "music-cli", "Vinyl Sessions", 200, "local"),
        lyrics=Lyrics([(i * 5.0, t) for i, t in enumerate(words)], True),
        lyrics_status="ok",
        pos=7.2,
        duration=200,
        playing=True,
        source_label="local",
    )
    for _ in range(20):
        img = r.render(0.1, st)
    img.save(out)
