"""Shared data types for the graphical TUI."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class Track:
    title: str
    artist: str = ""
    album: str = ""
    duration: float = 0.0  # seconds, 0 = unknown
    source: str = "local"  # local | youtube | spotify
    uri: str = ""  # file path, video URL or spotify:track:...
    cover_url: str = ""
    cover_path: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.source}:{self.uri}"

    def subtitle(self) -> str:
        return " · ".join(p for p in (self.artist, self.album) if p)


@dataclass
class Collection:
    """A browsable container (playlist, album, folder) that loads lazily."""

    title: str
    subtitle: str = ""
    load: Callable[[], list[Track | Collection]] = lambda: []


Item = Track | Collection


def fmt_time(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 60}:{sec % 60:02d}"
