"""Content sources for the TUI: local files, YouTube Music, cover art."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

from PIL import Image

from .models import Item, Track

AUDIO_EXT = {".mp3", ".m4a", ".flac", ".wav", ".ogg", ".opus", ".aac", ".wma", ".webm", ".mp4"}
_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


# ------------------------------------------------------------------ local
def scan_local(path: Path, limit: int = 5000) -> list[Track]:
    path = path.expanduser()
    if path.is_file():
        return [_local_track(path)]
    files: list[Path] = []
    for root, _d, names in os.walk(path, onerror=lambda _e: None):
        for n in names:
            if Path(n).suffix.lower() in AUDIO_EXT:
                files.append(Path(root) / n)
                if len(files) >= limit:
                    break
        if len(files) >= limit:
            break
    files.sort(key=lambda p: str(p).lower())
    return [_local_track(f) for f in files]


def _local_track(p: Path) -> Track:
    title = p.stem
    artist = ""
    if " - " in title:
        artist, title = (s.strip() for s in title.split(" - ", 1))
    return Track(title=title, artist=artist, source="local", uri=str(p), extra={"probed": False})


def probe_local(track: Track) -> None:
    """Fill tags/duration via ffprobe (blocking)."""
    if track.extra.get("probed"):
        return
    track.extra["probed"] = True
    exe = shutil.which("ffprobe")
    if not exe:
        return
    try:
        out = subprocess.run(  # noqa: S603
            [exe, "-v", "quiet", "-print_format", "json", "-show_format", track.uri],
            capture_output=True,
            timeout=15,
            creationflags=_NOWIN,
        )
        fmt = json.loads(out.stdout or b"{}").get("format", {})
    except (OSError, subprocess.SubprocessError, ValueError):
        return
    tags = {k.lower(): v for k, v in (fmt.get("tags") or {}).items()}
    if fmt.get("duration"):
        track.duration = float(fmt["duration"])
    if tags.get("title"):
        track.title = tags["title"]
    if tags.get("artist") or tags.get("album_artist"):
        track.artist = tags.get("artist") or tags["album_artist"]
    if tags.get("album"):
        track.album = tags["album"]


def local_cover(track: Track) -> Image.Image | None:
    exe = shutil.which("ffmpeg")
    if exe:
        try:
            out = subprocess.run(  # noqa: S603
                [exe, "-v", "quiet", "-nostdin", "-i", track.uri, "-an", "-map", "0:v:0", "-frames:v", "1",
                 "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
                capture_output=True,
                timeout=20,
                creationflags=_NOWIN,
            )
            if out.stdout:
                return Image.open(io.BytesIO(out.stdout)).convert("RGB")
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    folder = Path(track.uri).parent
    for name in ("cover", "folder", "front", "album", "artwork"):
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            f = folder / (name + ext)
            if f.is_file():
                try:
                    return Image.open(f).convert("RGB")
                except OSError:
                    pass
    return None


# ------------------------------------------------------------------ covers
def fetch_cover(url: str, cache_dir: Path) -> Image.Image | None:
    if not url:
        return None
    cache = cache_dir / (hashlib.sha1(url.encode()).hexdigest() + ".img")  # noqa: S324
    try:
        if cache.is_file():
            return Image.open(cache).convert("RGB")
        req = urllib.request.Request(url, headers={"User-Agent": "music-cli (tui) 1.0"})  # noqa: S310
        with urllib.request.urlopen(req, timeout=10) as r:  # noqa: S310
            data = r.read()
        img = Image.open(io.BytesIO(data)).convert("RGB")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)
        return img
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------ youtube
class YouTubeError(RuntimeError):
    pass


def _hires(url: str) -> str:
    import re

    return re.sub(r"=w\d+-h\d+.*$", "=w600-h600-l90-rj", url) if "googleusercontent" in url or "ggpht" in url else url


def yt_search(query: str, limit: int = 25) -> list[Item]:
    query = query.strip()
    if query.startswith(("http://", "https://")):
        return yt_url(query)
    out: list[Item] = []
    try:
        from ytmusicapi import YTMusic

        api = YTMusic()
        seen: set[str] = set()
        for flt in ("songs", "videos"):
            for r in api.search(query, filter=flt, limit=limit):
                vid = r.get("videoId")
                if not vid or vid in seen:
                    continue
                seen.add(vid)
                thumbs = r.get("thumbnails") or []
                out.append(
                    Track(
                        title=r.get("title", "?"),
                        artist=", ".join(a["name"] for a in r.get("artists") or [] if a.get("name")),
                        album=(r.get("album") or {}).get("name", "") if isinstance(r.get("album"), dict) else "",
                        duration=float(r.get("duration_seconds") or 0),
                        source="youtube",
                        uri=f"https://www.youtube.com/watch?v={vid}",
                        cover_url=_hires(thumbs[-1]["url"]) if thumbs else "",
                    )
                )
            if len(out) >= 12:
                break
        if out:
            return out
    except ImportError:
        pass
    except Exception:  # noqa: BLE001  fall back to yt-dlp
        pass
    return _ytdlp_flat(f"ytsearch{limit}:{query}")


def yt_url(url: str) -> list[Item]:
    return _ytdlp_flat(url)


def _ytdlp_flat(spec: str) -> list[Item]:
    try:
        import yt_dlp
    except ImportError as e:
        raise YouTubeError("pip install yt-dlp ytmusicapi") from e
    opts = {"quiet": True, "no_warnings": True, "extract_flat": "in_playlist", "skip_download": True}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(spec, download=False)
    except Exception as e:  # noqa: BLE001
        raise YouTubeError(str(e).splitlines()[-1][:120]) from e
    entries = info.get("entries") or [info]
    out: list[Item] = []
    for e in entries:
        if not e or not e.get("id"):
            continue
        thumbs = e.get("thumbnails") or []
        out.append(
            Track(
                title=e.get("title", "?"),
                artist=(e.get("artist") or e.get("uploader") or e.get("channel") or "").removesuffix(" - Topic"),
                duration=float(e.get("duration") or 0),
                source="youtube",
                uri=e.get("url") if str(e.get("url", "")).startswith("http") else f"https://www.youtube.com/watch?v={e['id']}",
                cover_url=thumbs[-1]["url"] if thumbs else f"https://i.ytimg.com/vi/{e['id']}/hqdefault.jpg",
            )
        )
    return out


def yt_resolve(url: str) -> tuple[str, dict]:
    """Resolve a direct audio stream URL (blocking)."""
    try:
        import yt_dlp
    except ImportError as e:
        raise YouTubeError("pip install yt-dlp") from e
    opts = {"quiet": True, "no_warnings": True, "format": "bestaudio/best", "noplaylist": True, "skip_download": True}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as e:  # noqa: BLE001
        raise YouTubeError(str(e).splitlines()[-1][:120]) from e
    return info["url"], info
