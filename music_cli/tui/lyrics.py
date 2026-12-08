"""Synced lyrics: local .lrc sidecars and the free LRCLIB service."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .models import Track

LRCLIB = "https://lrclib.net/api"
_STAMP = re.compile(r"\[(\d+):(\d+(?:[.:]\d+)?)\]")
_NOISE = re.compile(
    r"\s*[\(\[][^)\]]*(official|video|audio|lyric|lyrics|visuali[sz]er|remaster|hd|4k|clip|"
    r"live|mv|клип|текст)[^)\]]*[\)\]]",
    re.I,
)


@dataclass
class Lyrics:
    lines: list[tuple[float, str]]
    synced: bool

    def index_at(self, t: float) -> int:
        """Index of the line active at time ``t`` (-1 before the first line)."""
        lo, hi = 0, len(self.lines)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.lines[mid][0] <= t:
                lo = mid + 1
            else:
                hi = mid
        return lo - 1


def parse_lrc(text: str) -> list[tuple[float, str]]:
    out: list[tuple[float, str]] = []
    for raw in text.splitlines():
        stamps = _STAMP.findall(raw)
        if not stamps:
            continue
        line = _STAMP.sub("", raw).strip()
        for m, s in stamps:
            out.append((int(m) * 60 + float(s.replace(":", ".")), line))
    out.sort(key=lambda x: x[0])
    return out


def _plain_to_lines(text: str, duration: float) -> list[tuple[float, str]]:
    rows = [r.strip() for r in text.splitlines()]
    while rows and not rows[-1]:
        rows.pop()
    if not rows:
        return []
    step = (duration * 0.92 / len(rows)) if duration else 4.0
    return [(i * step, r) for i, r in enumerate(rows)]


def clean_title(title: str) -> str:
    prev = None
    while prev != title:
        prev = title
        title = _NOISE.sub("", title)
    return re.sub(r"\s+", " ", title).strip(" -–—|")


def guess_artist_title(track: Track) -> tuple[str, str]:
    artist = re.sub(r"\s*-\s*Topic$", "", track.artist or "", flags=re.I).strip()
    title = clean_title(track.title)
    if " - " in title and (not artist or track.source == "youtube"):
        a, t = title.split(" - ", 1)
        if a and t:
            artist, title = a.strip(), t.strip()
    return artist, title


def _get(url: str, timeout: float = 8.0):
    req = urllib.request.Request(url, headers={"User-Agent": "music-cli (tui) 1.0"})  # noqa: S310
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def _from_record(rec: dict, duration: float) -> Lyrics | None:
    if rec.get("syncedLyrics"):
        lines = parse_lrc(rec["syncedLyrics"])
        if lines:
            return Lyrics(lines, True)
    if rec.get("plainLyrics"):
        lines = _plain_to_lines(rec["plainLyrics"], duration or rec.get("duration") or 0)
        if lines:
            return Lyrics(lines, False)
    return None


def _score(rec: dict, duration: float) -> float:
    s = 0.0
    if rec.get("syncedLyrics"):
        s += 100
    if duration and rec.get("duration"):
        s -= min(abs(rec["duration"] - duration), 60)
    return s


def fetch_lyrics(track: Track, cache_dir: Path | None = None) -> Lyrics | None:
    """Blocking lookup — call from a worker thread."""
    if track.source == "local" and track.uri:
        side = Path(track.uri).with_suffix(".lrc")
        if side.is_file():
            lines = parse_lrc(side.read_text("utf-8", errors="ignore"))
            if lines:
                return Lyrics(lines, True)

    artist, title = guess_artist_title(track)
    if not title:
        return None
    cache_file = None
    if cache_dir:
        h = hashlib.sha1(f"{artist}|{title}|{int(track.duration)}".encode()).hexdigest()  # noqa: S324
        cache_file = cache_dir / f"{h}.json"
        if cache_file.is_file():
            try:
                d = json.loads(cache_file.read_text("utf-8"))
                return Lyrics([(a, b) for a, b in d["lines"]], d["synced"]) if d else None
            except (OSError, ValueError, KeyError):
                pass

    result: Lyrics | None = None
    try:
        if artist and track.duration:
            q = urllib.parse.urlencode(
                {
                    "artist_name": artist,
                    "track_name": title,
                    "album_name": track.album,
                    "duration": int(round(track.duration)),
                }
            )
            try:
                result = _from_record(_get(f"{LRCLIB}/get?{q}"), track.duration)
            except Exception:  # noqa: BLE001  (404 etc.)
                result = None
        if result is None or not result.synced:
            queries = []
            if artist:
                queries.append({"artist_name": artist, "track_name": title})
            queries.append({"q": f"{artist} {title}".strip()})
            best: dict | None = None
            for params in queries:
                try:
                    recs = _get(f"{LRCLIB}/search?{urllib.parse.urlencode(params)}")
                except Exception:  # noqa: BLE001
                    continue
                recs = [r for r in recs if r.get("syncedLyrics") or r.get("plainLyrics")]
                if recs:
                    best = max(recs, key=lambda r: _score(r, track.duration))
                    break
            if best:
                found = _from_record(best, track.duration)
                if found and (result is None or found.synced):
                    result = found
    except Exception:  # noqa: BLE001
        return result

    if cache_file:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)  # type: ignore[union-attr]
            cache_file.write_text(
                json.dumps({"lines": result.lines, "synced": result.synced} if result else None),
                "utf-8",
            )
        except OSError:
            pass
    return result
