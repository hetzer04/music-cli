"""The interactive graphical TUI (`mc ui`)."""

from __future__ import annotations

import queue
import random
import shutil
import sys
import threading
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from . import gfx
from .engine import AudioEngine, Engine, EngineError, SpotifyEngine
from .keys import Keyboard
from .lyrics import Lyrics, fetch_lyrics
from .models import Collection, Item, Track, fmt_time
from .scene import SceneRenderer, SceneState, ensure_utf8
from .sources import (
    YouTubeError,
    fetch_cover,
    local_cover,
    probe_local,
    scan_local,
    yt_resolve,
    yt_search,
)
from .spotify import SpotifyAPI, SpotifyError

ESC = "\x1b"
TABS = ("local", "youtube", "spotify")
TAB_TITLES = {"local": "Local", "youtube": "YouTube Music", "spotify": "Spotify"}
RESET = f"{ESC}[0m"
MIN_COLS, MIN_ROWS = 70, 22


def _fg(c) -> str:
    return f"{ESC}[38;2;{c[0]};{c[1]};{c[2]}m"


def _bg(c) -> str:
    return f"{ESC}[48;2;{c[0]};{c[1]};{c[2]}m"


def _cw(ch: str) -> int:
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in "WF" else 1


def _width(s: str) -> int:
    return sum(_cw(c) for c in s)


def _fit(s: str, n: int) -> str:
    """Truncate/pad to exactly ``n`` display cells."""
    out, w = [], 0
    for ch in s:
        c = _cw(ch)
        if w + c > n - (0 if _width(s) <= n else 1):
            break
        out.append(ch)
        w += c
    text = "".join(out)
    if _width(s) > n:
        text += "…"
        w += 1
    return text + " " * max(0, n - w)


@dataclass
class TabState:
    name: str
    items: list[Item] = field(default_factory=list)
    all_items: list[Item] = field(default_factory=list)  # local: unfiltered
    stack: list[tuple[str, list[Item], int]] = field(default_factory=list)
    label: str = ""
    sel: int = 0
    top: int = 0
    query: str = ""
    hint: list[str] = field(default_factory=list)
    is_search: bool = False
    busy: bool = False


class App:
    def __init__(
        self,
        path: Path | None = None,
        tab: str = "local",
        protocol: str | None = None,
        cell: tuple[int, int] | None = None,
        colors: int = 64,
    ) -> None:
        from ..config import get_config

        cfg = get_config()
        self.cfg_dir: Path = Path(cfg.config_dir)
        self.cache_dir = self.cfg_dir / "tui"
        self.proto = gfx.detect_protocol(protocol)
        self.cell = cell
        self.colors = colors
        self.tabs = {n: TabState(n) for n in TABS}
        self.tab = tab if tab in TABS else "local"
        self.events: queue.Queue[Callable[[], None]] = queue.Queue()
        self.running = True
        self.dirty_text = True
        self.dirty_scene = True
        self.msg = ""
        self.msg_until = 0.0
        self.input_mode = False
        self.input_buf = ""
        self.input_prompt = ""
        self.input_cb: Callable[[str], None] | None = None
        self.input_live: Callable[[str], None] | None = None

        self.cur: Track | None = None
        self.queue_: list[Track] = []
        self.qi = -1
        self.lyrics: Lyrics | None = None
        self.lyr_status = "none"
        self.cover: Image.Image | None = None
        self.loading = False
        self.tok = 0
        self.shuffle = False
        self.repeat = "all"  # off | all | one
        self.volume = 0.8

        self.audio: AudioEngine | None = None
        self.spot_api = SpotifyAPI(self.cfg_dir)
        self.spot: SpotifyEngine | None = None
        self.renderer: SceneRenderer | None = None
        self.size = (0, 0)
        self.prev_lines: dict[int, str] = {}
        self.frame_dt = 0.1
        self.local_root = path
        self.spot_login_running = False

    # ---------------------------------------------------------------- helpers
    def bg(self, work: Callable[[], object], done: Callable[[object], None], fail: Callable[[Exception], None] | None = None) -> None:
        def run():
            try:
                res = work()
            except Exception as e:  # noqa: BLE001
                self.events.put(lambda e=e: (fail or self._show_error)(e))
                return
            self.events.put(lambda: done(res))

        threading.Thread(target=run, daemon=True).start()

    def _show_error(self, e: Exception) -> None:
        self.say(str(e) or e.__class__.__name__, 6)

    def say(self, text: str, secs: float = 3.0) -> None:
        self.msg, self.msg_until = text, time.monotonic() + secs
        self.dirty_text = True

    @property
    def ts(self) -> TabState:
        return self.tabs[self.tab]

    def engine_for(self, track: Track) -> Engine | None:
        if track.source == "spotify":
            if self.spot is None:
                self.spot = SpotifyEngine(self.spot_api)
            return self.spot
        if self.audio is None:
            try:
                self.audio = AudioEngine()
            except EngineError as e:
                self.say(str(e), 8)
                return None
        return self.audio

    @property
    def engine(self) -> Engine | None:
        if not self.cur:
            return None
        return self.spot if self.cur.source == "spotify" else self.audio

    # ----------------------------------------------------------------- tabs
    def switch_tab(self, name: str) -> None:
        if name == self.tab:
            return
        self.tab = name
        self.dirty_text = True
        self.input_mode = False
        self._init_tab(name)

    def _init_tab(self, name: str) -> None:
        ts = self.tabs[name]
        if name == "local" and not ts.all_items and not ts.busy:
            self._load_local(self.local_root or Path("~/Music").expanduser())
        elif name == "youtube" and not ts.hint:
            ts.hint = [
                "Press  /  to search YouTube Music",
                "or paste a video / playlist URL",
            ]
        elif name == "spotify" and not ts.items and not ts.busy:
            self._spotify_start()

    def _load_local(self, path: Path) -> None:
        ts = self.tabs["local"]
        ts.busy = True
        ts.hint = [f"Scanning {path} …"]

        def done(tracks):
            ts.busy = False
            ts.all_items = ts.items = list(tracks)  # type: ignore[arg-type]
            ts.label = str(path)
            ts.sel = ts.top = 0
            ts.hint = [] if tracks else [f"No audio files in {path}", "Press / and type a file or folder path"]
            self.dirty_text = True
            threading.Thread(target=self._probe_all, args=(list(tracks),), daemon=True).start()  # type: ignore[arg-type]

        self.bg(lambda: scan_local(path), done, lambda e: (setattr(ts, "busy", False), self.say(str(e))))

    def _probe_all(self, tracks: list[Track]) -> None:
        for t in tracks[:600]:
            if not self.running:
                return
            probe_local(t)
            self.dirty_text = True

    # --------------------------------------------------------------- spotify
    def _spotify_start(self) -> None:
        api, ts = self.spot_api, self.tabs["spotify"]
        if not api.client_id:
            ts.hint = [
                "Spotify needs your own (free) app Client ID — one-time setup:",
                "1. https://developer.spotify.com/dashboard → Create app",
                f"2. Redirect URI:  {api.redirect_uri}",
                "3. APIs: tick 'Web API'. Playback control needs Spotify Premium.",
                "Paste the Client ID now and press Enter  (Esc to cancel)",
            ]
            self.begin_input("Client ID: ", self._set_client_id)
            return
        if not api.logged_in:
            self._spotify_login()
            return
        self._spotify_root()

    def _set_client_id(self, value: str) -> None:
        if value.strip():
            self.spot_api.save_client_id(value)
            self.tabs["spotify"].hint = []
            self._spotify_login()

    def _spotify_login(self) -> None:
        if self.spot_login_running:
            return
        self.spot_login_running = True
        ts = self.tabs["spotify"]
        ts.hint = ["Waiting for the browser login …", f"(redirect URI must be {self.spot_api.redirect_uri})"]
        self.dirty_text = True

        def done(_):
            self.spot_login_running = False
            ts.hint = []
            self._spotify_root()

        def fail(e):
            self.spot_login_running = False
            ts.hint = [f"Spotify login failed: {e}", "Press L to retry, or I to change Client ID"]
            self.dirty_text = True

        self.bg(self.spot_api.login, done, fail)

    def _spotify_root(self) -> None:
        ts = self.tabs["spotify"]
        ts.busy = True

        def done(items):
            ts.busy = False
            ts.items, ts.label, ts.stack, ts.sel, ts.top = list(items), "Spotify", [], 0, 0  # type: ignore[arg-type]
            ts.is_search = False
            self.dirty_text = True

        def fail(e):
            ts.busy = False
            ts.hint = [f"Spotify: {e}", "Press L to log in again"]
            self.dirty_text = True

        self.bg(self.spot_api.root, done, fail)

    # ----------------------------------------------------------------- input
    def begin_input(self, prompt: str, cb: Callable[[str], None], live: Callable[[str], None] | None = None, initial: str = "") -> None:
        self.input_mode, self.input_prompt, self.input_buf = True, prompt, initial
        self.input_cb, self.input_live = cb, live
        self.dirty_text = True

    def _begin_search(self) -> None:
        name = self.tab
        if name == "local":
            self.begin_input("Filter / path: ", self._local_submit, self._local_filter, self.ts.query)
        elif name == "youtube":
            self.begin_input("YouTube search: ", self._yt_submit)
        else:
            if not self.spot_api.logged_in:
                self._spotify_start()
                return
            self.begin_input("Spotify search: ", self._spot_submit)

    def _local_filter(self, q: str) -> None:
        ts = self.tabs["local"]
        ts.query = q
        ql = q.lower().strip()
        if not ql:
            ts.items = list(ts.all_items)
        else:
            ts.items = [t for t in ts.all_items if isinstance(t, Track) and ql in f"{t.title} {t.artist} {t.album} {Path(t.uri).name}".lower()]
        ts.sel = ts.top = 0

    def _local_submit(self, q: str) -> None:
        q = q.strip().strip('"')
        if q and Path(q).expanduser().exists():
            self.tabs["local"].query = ""
            self._load_local(Path(q).expanduser())

    def _push_results(self, name: str, label: str, items: list[Item]) -> None:
        ts = self.tabs[name]
        if not ts.is_search and (ts.items or ts.label):
            ts.stack.append((ts.label, ts.items, ts.sel))
        ts.items, ts.label, ts.sel, ts.top, ts.is_search, ts.busy = items, label, 0, 0, True, False
        ts.hint = [] if items else ["Nothing found"]
        self.dirty_text = True

    def _yt_submit(self, q: str) -> None:
        q = q.strip()
        if not q:
            return
        ts = self.tabs["youtube"]
        ts.busy = True
        ts.hint = [f"Searching “{q}” …"] if not ts.items else ts.hint
        self.say(f"Searching “{q}” …", 20)
        self.bg(lambda: yt_search(q), lambda r: (self._push_results("youtube", f"Results: {q}", r), self.say(f"{len(r)} results")), self._yt_fail)  # type: ignore[arg-type]

    def _yt_fail(self, e: Exception) -> None:
        self.tabs["youtube"].busy = False
        self._show_error(e)

    def _spot_submit(self, q: str) -> None:
        q = q.strip()
        if not q:
            return
        self.say(f"Searching “{q}” …", 20)
        self.bg(lambda: self.spot_api.search(q), lambda r: (self._push_results("spotify", f"Results: {q}", r), self.say(f"{len(r)} results")))  # type: ignore[arg-type]

    # ------------------------------------------------------------- navigation
    def activate(self) -> None:
        ts = self.ts
        if not ts.items:
            if ts.name == "spotify":
                self._spotify_start()
            return
        item = ts.items[ts.sel]
        if isinstance(item, Collection):
            self.say(f"Opening {item.title} …", 20)

            def done(items):
                ts.stack.append((ts.label, ts.items, ts.sel))
                ts.items, ts.label, ts.sel, ts.top, ts.is_search = list(items), item.title, 0, 0, False  # type: ignore[arg-type]
                self.say("")
                self.dirty_text = True

            self.bg(item.load, done)
            return
        tracks = [i for i in ts.items if isinstance(i, Track)]
        self.queue_ = tracks
        self.qi = tracks.index(item)
        self.start_track(item, play=True)

    def back(self) -> None:
        ts = self.ts
        if ts.stack:
            ts.label, ts.items, ts.sel = ts.stack.pop()
            ts.top = 0
            ts.is_search = False
            self.dirty_text = True
        elif ts.name == "local" and ts.query:
            self._local_filter("")
            ts.query = ""
            self.dirty_text = True

    def move(self, delta: int) -> None:
        ts = self.ts
        if ts.items:
            ts.sel = min(max(ts.sel + delta, 0), len(ts.items) - 1)
            self.dirty_text = True

    # -------------------------------------------------------------- playback
    def start_track(self, track: Track, play: bool = True) -> None:
        self.tok += 1
        tok = self.tok
        for eng in (self.audio, self.spot):
            if eng is not None and eng is not self.engine_for_name(track):
                eng.stop()
        self.cur = track
        self.lyrics, self.lyr_status = None, "loading"
        self.cover = None
        self.loading = play and track.source == "youtube"
        self.dirty_scene = self.dirty_text = True

        def meta():
            if track.source == "local":
                probe_local(track)
                img = local_cover(track)
            else:
                img = fetch_cover(track.cover_url, self.cache_dir / "covers")
            self.events.put(lambda: self._on_cover(tok, track, img))
            lyr = fetch_lyrics(track, self.cache_dir / "lyrics")
            self.events.put(lambda: self._on_lyrics(tok, lyr))

        threading.Thread(target=meta, daemon=True).start()
        if not play:
            return
        if track.source == "youtube":
            def done(res):
                url, info = res  # type: ignore[misc]
                if tok != self.tok:
                    return
                if not track.duration and info.get("duration"):
                    track.duration = float(info["duration"])
                eng = self.engine_for(track)
                self.loading = False
                if eng:
                    eng.set_volume(self.volume)
                    eng.play(track, 0.0, url)

            def fail(e):
                if tok == self.tok:
                    self.loading = False
                self._show_error(e)

            self.say("Resolving stream …", 20)
            self.bg(lambda: yt_resolve(track.uri), lambda r: (done(r), self.say("")), fail)
        else:
            eng = self.engine_for(track)
            if eng:
                eng.set_volume(self.volume)
                if isinstance(eng, SpotifyEngine):
                    eng.set_queue(self.queue_)
                eng.play(track, 0.0)

    def engine_for_name(self, track: Track) -> Engine | None:
        return self.spot if track.source == "spotify" else self.audio

    def _on_cover(self, tok: int, track: Track, img: Image.Image | None) -> None:
        if tok != self.tok:
            return
        self.cover = img
        if self.renderer:
            self.renderer.set_cover(track.key, img)
        self.dirty_scene = True

    def _on_lyrics(self, tok: int, lyr: Lyrics | None) -> None:
        if tok != self.tok:
            return
        self.lyrics = lyr
        self.lyr_status = "ok" if lyr else "none"
        self.dirty_scene = True

    def toggle(self) -> None:
        eng = self.engine
        if eng:
            eng.toggle()
            self.dirty_scene = True

    def seek_by(self, delta: float) -> None:
        eng = self.engine
        if not eng or not self.cur:
            return
        dur = self.cur.duration or 1e9
        eng.seek(min(max(eng.position() + delta, 0.0), max(dur - 1, 0)))

    def step(self, direction: int, auto: bool = False) -> None:
        if not self.queue_:
            return
        if auto and self.repeat == "one" and self.cur:
            self.start_track(self.cur)
            return
        if self.shuffle and len(self.queue_) > 1:
            ni = random.choice([i for i in range(len(self.queue_)) if i != self.qi])
        else:
            ni = self.qi + direction
            if ni >= len(self.queue_) or ni < 0:
                if auto and self.repeat != "all":
                    return
                ni %= len(self.queue_)
        self.qi = ni
        self.start_track(self.queue_[ni])
        ts = self.ts
        if self.queue_[ni] in ts.items:
            ts.sel = ts.items.index(self.queue_[ni])

    def prev(self) -> None:
        eng = self.engine
        if eng and eng.position() > 4:
            eng.seek(0)
        else:
            self.step(-1)

    def change_volume(self, delta: float) -> None:
        self.volume = min(max(self.volume + delta, 0.0), 1.0)
        for e in (self.audio, self.spot):
            if e:
                e.set_volume(self.volume)
        self.say(f"Volume {int(round(self.volume * 100))}%", 1.2)

    def tick_engine(self) -> None:
        a = self.audio
        if a and a.ended and self.cur and self.cur.source != "spotify":
            a.ended = False
            self.step(1, auto=True)
        s = self.spot
        if s and self.cur and self.cur.source == "spotify":
            new = s.poll()
            if new is not None:
                self.qi = next((i for i, t in enumerate(self.queue_) if t.uri == new.uri), self.qi)
                self.start_track(new, play=False)
            if s.error:
                self.say(f"Spotify: {s.error}", 6)
                s.error = None

    # ------------------------------------------------------------------ keys
    def on_key(self, key: str) -> None:
        if self.input_mode:
            self._on_input_key(key)
            return
        ts = self.ts
        h = self.list_rows()
        simple = {
            "up": lambda: self.move(-1),
            "down": lambda: self.move(1),
            "pgup": lambda: self.move(-h),
            "pgdn": lambda: self.move(h),
            "home": lambda: self.move(-10**9),
            "end": lambda: self.move(10**9),
            "enter": self.activate,
            "backspace": self.back,
            "esc": self.back,
            "space": self.toggle,
            "left": lambda: self.seek_by(-5),
            "right": lambda: self.seek_by(5),
            "<": lambda: self.seek_by(-30),
            ">": lambda: self.seek_by(30),
            "n": lambda: self.step(1),
            "p": self.prev,
            "+": lambda: self.change_volume(0.05),
            "=": lambda: self.change_volume(0.05),
            "-": lambda: self.change_volume(-0.05),
            "/": self._begin_search,
            "tab": lambda: self.switch_tab(TABS[(TABS.index(self.tab) + 1) % 3]),
            "1": lambda: self.switch_tab("local"),
            "2": lambda: self.switch_tab("youtube"),
            "3": lambda: self.switch_tab("spotify"),
            "z": self._toggle_shuffle,
            "r": self._cycle_repeat,
            "q": self._quit,
            "ctrl-c": self._quit,
            "L": lambda: self._spotify_login() if self.tab == "spotify" else None,
            "I": lambda: (setattr(ts, "hint", []), self.begin_input("Client ID: ", self._set_client_id)) if self.tab == "spotify" else None,
            "{": lambda: self._adjust_cell(-1),
            "}": lambda: self._adjust_cell(1),
        }
        fn = simple.get(key)
        if fn:
            fn()
            self.dirty_text = True

    def _adjust_cell(self, d: int) -> None:
        cw, ch = self.cell or (10, 20)
        self.cell = (cw, max(8, ch + d))
        self.size = (0, 0)
        self.say(f"Cell size {self.cell[0]}x{self.cell[1]}px", 2)

    def _toggle_shuffle(self) -> None:
        self.shuffle = not self.shuffle
        self.say(f"Shuffle {'on' if self.shuffle else 'off'}", 1.5)

    def _cycle_repeat(self) -> None:
        self.repeat = {"off": "all", "all": "one", "one": "off"}[self.repeat]
        self.say(f"Repeat {self.repeat}", 1.5)

    def _quit(self) -> None:
        self.running = False

    def _on_input_key(self, key: str) -> None:
        self.dirty_text = True
        if key == "enter":
            cb, buf = self.input_cb, self.input_buf
            self.input_mode = False
            if cb:
                cb(buf)
        elif key in ("esc", "ctrl-c"):
            self.input_mode = False
            if self.input_live:
                self.input_live("")
        elif key == "backspace":
            self.input_buf = self.input_buf[:-1]
        elif key == "space":
            self.input_buf += " "
        elif len(key) == 1 and key.isprintable():
            self.input_buf += key
        else:
            return
        if self.input_mode and self.input_live:
            self.input_live(self.input_buf)

    # ---------------------------------------------------------------- layout
    def list_rows(self) -> int:
        cols, rows = shutil.get_terminal_size((100, 30))
        return max(3, rows - self._scene_rows(rows) - 4)

    @staticmethod
    def _scene_rows(rows: int) -> int:
        return max(8, min(19, rows - 12))

    def _ensure_layout(self) -> None:
        cols, rows = shutil.get_terminal_size((100, 30))
        if (cols, rows) == self.size and self.renderer:
            return
        self.size = (cols, rows)
        if self.cell is None:
            self.cell = gfx.query_cell_size() or (10, 20)
        cw, ch = self.cell
        self.scene_rows = self._scene_rows(rows)
        w = min((cols - 2) * cw, 1400)
        h = self.scene_rows * ch
        self.renderer = SceneRenderer(w, h)
        if self.cur:
            self.renderer.set_cover(self.cur.key, self.cover)
        self.prev_lines.clear()
        sys.stdout.write(f"{ESC}[2J")
        self.dirty_scene = self.dirty_text = True

    # --------------------------------------------------------------- drawing
    def scene_state(self) -> SceneState:
        eng = self.engine
        pos = eng.position() if eng else 0.0
        dur = self.cur.duration if self.cur else 0.0
        if dur:
            pos = min(pos, dur)
        return SceneState(
            track=self.cur,
            lyrics=self.lyrics,
            lyrics_status=self.lyr_status,
            pos=pos,
            duration=dur,
            playing=bool(eng and eng.playing) and not self.loading,
            loading=self.loading,
            source_label=TAB_TITLES.get(self.cur.source, "") if self.cur else "",
        )

    def draw_scene(self, dt: float) -> None:
        assert self.renderer is not None
        t0 = time.monotonic()
        img = self.renderer.render(dt, self.scene_state())
        payload = gfx.encode(img, self.proto or "sixel", self.colors)  # type: ignore[arg-type]
        sys.stdout.write(f"{ESC}[?2026h{ESC}[2;2H{payload}{ESC}[?2026l")
        sys.stdout.flush()
        self.frame_dt = min(0.25, max(0.08, (time.monotonic() - t0) * 1.25))

    def draw_text(self) -> None:
        cols, rows = self.size
        accent = self.renderer._accent if self.renderer else (200, 150, 90)
        lines: dict[int, str] = {}
        # tabs
        parts = []
        for i, name in enumerate(TABS, 1):
            label = f" {i} {TAB_TITLES[name]} "
            parts.append(f"{_bg(accent)}{_fg((12, 12, 14))}{label}{RESET}" if name == self.tab else f"{_fg((140, 140, 150))}{label}{RESET}")
        lines[1] = " " + " ".join(parts)
        sy = self._scene_rows(rows) + 2
        ts = self.ts
        eng_vol = f"vol {int(round(self.volume * 100))}%"
        flags = f"{eng_vol}  shuffle {'on' if self.shuffle else 'off'}  repeat {self.repeat}"
        now = time.monotonic()
        left = ts.label or TAB_TITLES[ts.name]
        if ts.items:
            left += f"  ({len(ts.items)})"
        if self.msg and now < self.msg_until:
            mid = self.msg
        else:
            mid = "…" if ts.busy else ""
        room = cols - 2 - _width(flags) - 2
        status = _fit(f"{left}   {mid}" if mid else left, max(10, room))
        lines[sy] = f" {_fg((200, 200, 210))}{status}{_fg((120, 122, 132))}{flags}{RESET}"
        # list
        h = self.list_rows()
        if ts.sel < ts.top:
            ts.top = ts.sel
        if ts.sel >= ts.top + h:
            ts.top = ts.sel - h + 1
        for r in range(h):
            row = sy + 1 + r
            idx = ts.top + r
            if idx < len(ts.items):
                lines[row] = self._list_line(ts.items[idx], idx == ts.sel, cols, accent)
            elif not ts.items and r < len(ts.hint):
                lines[row] = f" {_fg((150, 152, 164))}{_fit('  ' + ts.hint[r], cols - 2)}{RESET}"
            else:
                lines[row] = ""
        # footer
        if self.input_mode:
            foot = f" {_fg(accent)}{self.input_prompt}{RESET}{self.input_buf}{_fg(accent)}▌{RESET}"
        else:
            foot = f" {_fg((110, 112, 122))}{_fit('↑↓ select  ⏎ play/open  ⌫ back  / search  space pause  ←→ seek  n/p track  +/- vol  z shuffle  r repeat  tab/1-3 source  q quit', cols - 2)}{RESET}"
        lines[rows] = foot
        out = []
        for row, text in lines.items():
            if self.prev_lines.get(row) != text:
                self.prev_lines[row] = text
                out.append(f"{ESC}[{row};1H{ESC}[2K{text}")
        if out:
            sys.stdout.write("".join(out))
            sys.stdout.flush()

    def _list_line(self, item: Item, selected: bool, cols: int, accent) -> str:
        width = cols - 2
        playing = isinstance(item, Track) and self.cur is not None and item.key == self.cur.key
        if isinstance(item, Track):
            dur = fmt_time(item.duration) if item.duration else ""
            icon = "▶" if playing else " "
            sub = f"  {_fg((130, 132, 142))}{item.artist}" if item.artist else ""
            body_w = width - 4 - 7
            text = _fit(f"{item.title}" + (f" — {item.artist}" if item.artist else ""), body_w)
            line = f" {icon} {text} {dur:>6} "
            if selected:
                return f" {_bg(accent)}{_fg((12, 12, 14))}{_fit(line, width)}{RESET}"
            color = accent if playing else (225, 225, 232)
            del sub
            return f" {_fg(color)}{_fit(line, width)}{RESET}"
        text = f" ▸ {item.title}" + (f"   {item.subtitle}" if item.subtitle else "")
        if selected:
            return f" {_bg(accent)}{_fg((12, 12, 14))}{_fit(text, width)}{RESET}"
        return f" {_fg((180, 200, 230))}{_fit(text, width)}{RESET}"

    # ------------------------------------------------------------------ main
    def run(self) -> None:
        if self.proto is None:
            raise SystemExit(
                "This terminal has no image protocol I can detect.\n"
                "Use Windows Terminal 1.22+, WezTerm, Kitty, iTerm2 or foot — or force one with\n"
                "  mc ui --gfx sixel|kitty|iterm"
            )
        gfx.enable_windows_vt()
        ensure_utf8()
        out = sys.stdout
        out.write(f"{ESC}[?1049h{ESC}[?25l{ESC}[2J")
        out.flush()
        try:
            with Keyboard() as kb:
                self._init_tab(self.tab)
                self._loop(kb)
        finally:
            for e in (self.audio, self.spot):
                if e:
                    e.close()
            out.write(f"{ESC}_Ga=d,q=2{ESC}\\{ESC}[0m{ESC}[?25h{ESC}[?1049l")
            out.flush()

    def _loop(self, kb: Keyboard) -> None:
        last = time.monotonic()
        next_frame = last
        while self.running:
            cols, rows = shutil.get_terminal_size((100, 30))
            if cols < MIN_COLS or rows < MIN_ROWS:
                sys.stdout.write(f"{ESC}[2J{ESC}[1;1HTerminal too small ({cols}x{rows}); need {MIN_COLS}x{MIN_ROWS}.")
                sys.stdout.flush()
                self.size = (0, 0)
                key = kb.read(0.3)
                if key in ("q", "ctrl-c"):
                    return
                continue
            self._ensure_layout()
            while True:
                try:
                    self.events.get_nowait()()
                except queue.Empty:
                    break
            self.tick_engine()
            key = kb.read(max(0.0, min(0.05, next_frame - time.monotonic())))
            while key is not None:
                self.on_key(key)
                key = kb.read(0)
            now = time.monotonic()
            if self.msg and now >= self.msg_until:
                self.msg = ""
                self.dirty_text = True
            if self.dirty_text:
                self.dirty_text = False
                self.draw_text()
            if now >= next_frame:
                eng = self.engine
                r = self.renderer
                animating = bool(eng and eng.playing) or self.loading or (r is not None and (r.omega > 0.3 or not r.arm_settled))
                if animating or self.dirty_scene or now - last > 1.0:
                    self.dirty_scene = False
                    self.draw_scene(now - last)
                    last = time.monotonic()
                    next_frame = last + (self.frame_dt if animating else 0.25)
                else:
                    next_frame = now + 0.05
