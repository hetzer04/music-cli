"""Audio engines.

``AudioEngine`` decodes with ffmpeg and plays through PortAudio (sounddevice), which
gives instant pause/volume, accurate position and cheap seeking.  ``SpotifyEngine``
remote-controls a Spotify Connect device through the Web API.
"""

from __future__ import annotations

import queue
import shutil
import subprocess
import threading
import time
from abc import ABC, abstractmethod

import numpy as np

from .models import Track

SR, CH = 44100, 2


class EngineError(RuntimeError):
    pass


class Engine(ABC):
    @abstractmethod
    def play(self, track: Track, start: float = 0.0, stream_url: str | None = None) -> None: ...
    @abstractmethod
    def toggle(self) -> None: ...
    @abstractmethod
    def seek(self, pos: float) -> None: ...
    @abstractmethod
    def stop(self) -> None: ...
    @abstractmethod
    def position(self) -> float: ...

    playing: bool = False
    volume: float = 0.8
    ended: bool = False  # set once when the track finishes naturally

    def set_volume(self, v: float) -> None:
        self.volume = min(max(v, 0.0), 1.0)

    def poll(self) -> Track | None:
        """Return a new track if the engine moved on by itself (Spotify)."""
        return None

    def close(self) -> None:
        self.stop()


class AudioEngine(Engine):
    def __init__(self) -> None:
        try:
            import sounddevice as sd
        except Exception as e:  # noqa: BLE001
            raise EngineError(
                "Audio output needs 'sounddevice' (pip install sounddevice; Linux: libportaudio2)"
            ) from e
        self._sd = sd
        self._ffmpeg = shutil.which("ffmpeg")
        if not self._ffmpeg:
            raise EngineError("ffmpeg not found in PATH")
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._q: queue.Queue[bytes | None] = queue.Queue(maxsize=96)
        self._buf = bytearray()
        self._eof = False
        self._consumed = 0
        self._start = 0.0
        self._gen = 0
        self._stream = None
        self._paused = False
        self._track: Track | None = None
        self._src: str | None = None

    # -- stream plumbing -------------------------------------------------
    def _open_stream(self) -> None:
        if self._stream is not None:
            return
        self._stream = self._sd.RawOutputStream(
            samplerate=SR, channels=CH, dtype="int16", blocksize=2048, callback=self._callback
        )
        self._stream.start()

    def _callback(self, outdata, frames, _time, _status) -> None:
        need = frames * CH * 2
        with self._lock:
            if self._paused:
                outdata[:] = b"\x00" * need
                return
            while len(self._buf) < need and not self._eof:
                try:
                    chunk = self._q.get_nowait()
                except queue.Empty:
                    break
                if chunk is None:
                    self._eof = True
                else:
                    self._buf.extend(chunk)
            take = min(need, len(self._buf))
            data = bytes(self._buf[:take])
            del self._buf[:take]
            self._consumed += take // (CH * 2)
            if take and self.volume < 0.999:
                arr = (np.frombuffer(data, dtype=np.int16) * (self.volume**2)).astype(np.int16)
                data = arr.tobytes()
            outdata[:] = data + b"\x00" * (need - take)
            if take < need and self._eof and not self._buf:
                if self.playing:
                    self.ended = True
                self.playing = False

    def _reader(self, proc: subprocess.Popen, gen: int, q: queue.Queue) -> None:
        try:
            while gen == self._gen:
                data = proc.stdout.read(16384)  # type: ignore[union-attr]
                if not data:
                    break
                while gen == self._gen:
                    try:
                        q.put(data, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        finally:
            if gen == self._gen:
                q.put(None)

    def _kill(self) -> None:
        self._gen += 1
        if self._proc and self._proc.poll() is None:
            self._proc.kill()
        self._proc = None

    # -- Engine API ------------------------------------------------------
    def play(self, track: Track, start: float = 0.0, stream_url: str | None = None) -> None:
        src = stream_url or track.uri
        self._track, self._src = track, src
        self._launch(src, start, track)

    def _launch(self, src: str, start: float, track: Track) -> None:
        self._kill()
        cmd = [self._ffmpeg, "-v", "quiet", "-nostdin"]  # type: ignore[list-item]
        if start > 0:
            cmd += ["-ss", f"{start:.2f}"]
        if track.source == "youtube" and src.startswith("http"):
            cmd += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "4"]
        cmd += ["-i", src, "-vn", "-f", "s16le", "-ac", str(CH), "-ar", str(SR), "-"]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(  # noqa: S603
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, creationflags=flags
        )
        with self._lock:
            self._proc = proc
            self._q = queue.Queue(maxsize=96)
            self._buf.clear()
            self._eof = False
            self._consumed = 0
            self._start = start
            self._paused = False
            self.ended = False
            self.playing = True
            q = self._q
        threading.Thread(target=self._reader, args=(proc, self._gen, q), daemon=True).start()
        self._open_stream()

    def toggle(self) -> None:
        if self._src is None:
            return
        with self._lock:
            self._paused = not self._paused
            self.playing = not self._paused

    def seek(self, pos: float) -> None:
        if self._src and self._track:
            was_paused = self._paused
            self._launch(self._src, max(0.0, pos), self._track)
            if was_paused:
                self._paused, self.playing = True, False

    def stop(self) -> None:
        self._kill()
        with self._lock:
            self._buf.clear()
            self._eof = True
            self.playing = False
            self._paused = False
            self._src = None

    def position(self) -> float:
        return self._start + self._consumed / SR

    def close(self) -> None:
        self.stop()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001, S110
                pass
            self._stream = None


class SpotifyEngine(Engine):
    """Controls Spotify Connect playback; position is interpolated between polls."""

    def __init__(self, api) -> None:
        self.api = api
        self._pos = 0.0
        self._stamp = time.monotonic()
        self._track: Track | None = None
        self._queue: list[Track] = []
        self._last_poll = 0.0
        self._busy = False
        self.error: str | None = None
        self.last_state: dict | None = None
        self.volume = 0.8

    def _run(self, fn, *a) -> None:
        def go():
            try:
                fn(*a)
                self.error = None
            except Exception as e:  # noqa: BLE001
                self.error = str(e)

        threading.Thread(target=go, daemon=True).start()

    def play(self, track: Track, start: float = 0.0, stream_url: str | None = None) -> None:
        self._track = track
        self._pos, self._stamp = start, time.monotonic()
        self.playing, self.ended = True, False
        self._last_poll = time.monotonic() + 1.5  # let Spotify catch up before polling
        uris = [t.uri for t in self._queue if t.uri.startswith("spotify:track:")] or [track.uri]
        if track.uri in uris:
            uris = uris[uris.index(track.uri) :][:100]
        self._run(self.api.play_uris, uris, int(start * 1000))

    def set_queue(self, tracks: list[Track]) -> None:
        self._queue = tracks

    def toggle(self) -> None:
        self._pos = self.position()
        self._stamp = time.monotonic()
        self.playing = not self.playing
        self._run(self.api.resume if self.playing else self.api.pause)

    def seek(self, pos: float) -> None:
        self._pos, self._stamp = max(0.0, pos), time.monotonic()
        self._run(self.api.seek, int(self._pos * 1000))

    def stop(self) -> None:
        if self.playing:
            self.playing = False
            self._run(self.api.pause)

    def set_volume(self, v: float) -> None:
        super().set_volume(v)
        self._run(self.api.set_volume, int(self.volume * 100))

    def position(self) -> float:
        if self.playing:
            return self._pos + (time.monotonic() - self._stamp)
        return self._pos

    def poll(self) -> Track | None:
        now = time.monotonic()
        if now - self._last_poll < 2.5 or self._busy:
            return None
        self._last_poll = now
        self._busy = True

        def go():
            try:
                self.last_state = self.api.player_state()
            except Exception as e:  # noqa: BLE001
                self.error = str(e)
            finally:
                self._busy = False

        threading.Thread(target=go, daemon=True).start()
        return self._apply_state()

    def _apply_state(self) -> Track | None:
        st, self.last_state = self.last_state, None
        if not st or not st.get("item"):
            return None
        from .spotify import track_from_api

        item = st["item"]
        new = track_from_api(item)
        self._pos = st.get("progress_ms", 0) / 1000.0
        self._stamp = time.monotonic()
        self.playing = bool(st.get("is_playing"))
        if st.get("device", {}).get("volume_percent") is not None:
            self.volume = st["device"]["volume_percent"] / 100.0
        if self._track is None or new.uri != self._track.uri:
            self._track = new
            return new
        return None
