"""Spotify Web API client (Authorization Code + PKCE, no client secret needed).

Playback is remote control of a Spotify Connect device (Premium required).
"""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path

from .models import Collection, Item, Track

AUTH_URL = "https://accounts.spotify.com/authorize"
TOKEN_URL = "https://accounts.spotify.com/api/token"
API = "https://api.spotify.com/v1"
SCOPES = (
    "user-read-playback-state user-modify-playback-state user-read-currently-playing "
    "user-library-read user-read-recently-played playlist-read-private playlist-read-collaborative"
)
DEFAULT_PORT = 8888


class SpotifyError(RuntimeError):
    pass


def track_from_api(item: dict) -> Track:
    album = item.get("album") or {}
    images = album.get("images") or []
    cover = images[0]["url"] if images else ""
    return Track(
        title=item.get("name", "?"),
        artist=", ".join(a["name"] for a in item.get("artists", [])),
        album=album.get("name", ""),
        duration=item.get("duration_ms", 0) / 1000.0,
        source="spotify",
        uri=item.get("uri", ""),
        cover_url=cover,
    )


class SpotifyAPI:
    def __init__(self, config_dir: Path) -> None:
        self.dir = config_dir
        self.cfg_file = config_dir / "spotify.json"
        self.token_file = config_dir / "spotify_token.json"
        self._token: dict | None = None
        self._lock = threading.Lock()
        self.port = int(os.environ.get("MC_SPOTIFY_PORT", DEFAULT_PORT))
        self._device_id: str | None = None

    # -- config ----------------------------------------------------------
    @property
    def client_id(self) -> str:
        if os.environ.get("MC_SPOTIFY_CLIENT_ID"):
            return os.environ["MC_SPOTIFY_CLIENT_ID"].strip()
        try:
            return json.loads(self.cfg_file.read_text("utf-8")).get("client_id", "")
        except (OSError, ValueError):
            return ""

    def save_client_id(self, client_id: str) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg_file.write_text(json.dumps({"client_id": client_id.strip()}), "utf-8")

    @property
    def redirect_uri(self) -> str:
        return f"http://127.0.0.1:{self.port}/callback"

    # -- auth ------------------------------------------------------------
    def _load_token(self) -> dict | None:
        if self._token is None:
            try:
                self._token = json.loads(self.token_file.read_text("utf-8"))
            except (OSError, ValueError):
                return None
        return self._token

    def _store_token(self, tok: dict) -> None:
        old = self._token or {}
        tok.setdefault("refresh_token", old.get("refresh_token"))
        tok["expires_at"] = time.time() + tok.get("expires_in", 3600) - 30
        self._token = tok
        self.dir.mkdir(parents=True, exist_ok=True)
        self.token_file.write_text(json.dumps(tok), "utf-8")
        try:
            os.chmod(self.token_file, 0o600)
        except OSError:
            pass

    @property
    def logged_in(self) -> bool:
        return bool(self._load_token())

    def login(self, timeout: float = 180.0) -> None:
        """Interactive browser login — blocking; call from a worker thread."""
        if not self.client_id:
            raise SpotifyError("Spotify Client ID is not set")
        verifier = secrets.token_urlsafe(64)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        state = secrets.token_urlsafe(12)
        result: dict = {}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                if urllib.parse.urlparse(self.path).path != "/callback":
                    self.send_response(404)
                    self.end_headers()
                    return
                result.update({k: v[0] for k, v in q.items()})
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write("<h2>music-cli: login complete. You can close this tab.</h2>".encode())

            def log_message(self, *a):
                pass

        try:
            server = http.server.HTTPServer(("127.0.0.1", self.port), Handler)
        except OSError as e:
            raise SpotifyError(f"Port {self.port} busy (set MC_SPOTIFY_PORT): {e}") from e
        server.timeout = 1.0
        params = {
            "client_id": self.client_id,
            "response_type": "code",
            "redirect_uri": self.redirect_uri,
            "scope": SCOPES,
            "code_challenge_method": "S256",
            "code_challenge": challenge,
            "state": state,
        }
        webbrowser.open(f"{AUTH_URL}?{urllib.parse.urlencode(params)}")
        end = time.monotonic() + timeout
        try:
            while not result and time.monotonic() < end:
                server.handle_request()
        finally:
            server.server_close()
        if result.get("state") != state or "code" not in result:
            raise SpotifyError(result.get("error", "login timed out"))
        tok = self._token_request(
            {
                "grant_type": "authorization_code",
                "code": result["code"],
                "redirect_uri": self.redirect_uri,
                "client_id": self.client_id,
                "code_verifier": verifier,
            }
        )
        self._store_token(tok)

    def logout(self) -> None:
        self._token = None
        try:
            self.token_file.unlink()
        except OSError:
            pass

    def _token_request(self, data: dict) -> dict:
        req = urllib.request.Request(  # noqa: S310
            TOKEN_URL, data=urllib.parse.urlencode(data).encode(), method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as r:  # noqa: S310
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise SpotifyError(f"auth failed: {e.read().decode(errors='ignore')[:200]}") from e

    def _access_token(self) -> str:
        with self._lock:
            tok = self._load_token()
            if not tok:
                raise SpotifyError("not logged in")
            if tok.get("expires_at", 0) < time.time():
                if not tok.get("refresh_token"):
                    raise SpotifyError("session expired — log in again (key: L)")
                self._store_token(
                    self._token_request(
                        {
                            "grant_type": "refresh_token",
                            "refresh_token": tok["refresh_token"],
                            "client_id": self.client_id,
                        }
                    )
                )
            return self._token["access_token"]  # type: ignore[index]

    # -- raw requests ----------------------------------------------------
    def request(self, method: str, path: str, params: dict | None = None, body: dict | None = None):
        url = API + path + (f"?{urllib.parse.urlencode(params)}" if params else "")
        for attempt in range(3):
            req = urllib.request.Request(  # noqa: S310
                url,
                method=method,
                data=json.dumps(body).encode() if body is not None else None,
                headers={
                    "Authorization": f"Bearer {self._access_token()}",
                    "Content-Type": "application/json",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as r:  # noqa: S310
                    raw = r.read()
                    return json.loads(raw) if raw else None
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < 2:
                    time.sleep(min(int(e.headers.get("Retry-After", "1")), 5))
                    continue
                if e.code == 401 and attempt < 2 and self._token:
                    self._token["expires_at"] = 0
                    continue
                detail = ""
                try:
                    detail = json.loads(e.read()).get("error", {}).get("message", "")
                except Exception:  # noqa: BLE001, S110
                    pass
                raise SpotifyError(f"{e.code} {detail or e.reason}") from e
            except urllib.error.URLError as e:
                raise SpotifyError(f"network: {e.reason}") from e
        raise SpotifyError("request failed")

    # -- playback --------------------------------------------------------
    def devices(self) -> list[dict]:
        return (self.request("GET", "/me/player/devices") or {}).get("devices", [])

    def _device_params(self) -> dict:
        """Pick the active device, or wake the first available one."""
        devs = self.devices()
        if not devs:
            raise SpotifyError("No Spotify device found — open Spotify on any device")
        active = next((d for d in devs if d.get("is_active")), None)
        if active:
            return {}
        dev = devs[0]
        self.request("PUT", "/me/player", body={"device_ids": [dev["id"]], "play": False})
        time.sleep(0.6)
        return {"device_id": dev["id"]}

    def play_uris(self, uris: list[str], position_ms: int = 0) -> None:
        params = self._device_params()
        try:
            self.request("PUT", "/me/player/play", params, {"uris": uris, "position_ms": position_ms})
        except SpotifyError as e:
            if "404" in str(e):
                raise SpotifyError("No active device — open Spotify somewhere and retry") from e
            raise

    def pause(self) -> None:
        self.request("PUT", "/me/player/pause")

    def resume(self) -> None:
        self.request("PUT", "/me/player/play")

    def seek(self, ms: int) -> None:
        self.request("PUT", "/me/player/seek", {"position_ms": ms})

    def set_volume(self, pct: int) -> None:
        self.request("PUT", "/me/player/volume", {"volume_percent": pct})

    def player_state(self) -> dict | None:
        return self.request("GET", "/me/player")

    # -- browsing --------------------------------------------------------
    def search(self, query: str) -> list[Item]:
        data = self.request(
            "GET", "/search", {"q": query, "type": "track,album,playlist", "limit": 10}
        ) or {}
        items: list[Item] = [
            track_from_api(t) for t in (data.get("tracks") or {}).get("items", []) if t
        ]
        for a in (data.get("albums") or {}).get("items", []):
            if a:
                items.append(self._album_collection(a))
        for p in (data.get("playlists") or {}).get("items", []):
            if p:
                items.append(self._playlist_collection(p))
        return items

    def _album_collection(self, a: dict) -> Collection:
        def load() -> list[Item]:
            res = self.request("GET", f"/albums/{a['id']}/tracks", {"limit": 50}) or {}
            out = []
            for t in res.get("items", []):
                t = dict(t)
                t["album"] = {"name": a.get("name", ""), "images": a.get("images", [])}
                out.append(track_from_api(t))
            return out

        artist = ", ".join(x["name"] for x in a.get("artists", []))
        return Collection(f"◎ {a.get('name', '?')}", f"album · {artist}", load)

    def _playlist_collection(self, p: dict) -> Collection:
        def load() -> list[Item]:
            res = None
            for path in (f"/playlists/{p['id']}/items", f"/playlists/{p['id']}/tracks"):
                try:
                    res = self.request("GET", path, {"limit": 50})
                    break
                except SpotifyError:
                    continue
            if res is None:
                raise SpotifyError("cannot read this playlist")
            out = []
            for it in res.get("items", []):
                obj = it.get("item") or it.get("track")
                if obj and obj.get("type", "track") == "track" and obj.get("uri", "").startswith("spotify:track"):
                    out.append(track_from_api(obj))
            return out

        owner = (p.get("owner") or {}).get("display_name", "")
        return Collection(f"♫ {p.get('name', '?')}", f"playlist · {owner}", load)

    def root(self) -> list[Item]:
        def liked() -> list[Item]:
            res = self.request("GET", "/me/tracks", {"limit": 50}) or {}
            return [track_from_api(i["track"]) for i in res.get("items", []) if i.get("track")]

        def recent() -> list[Item]:
            res = self.request("GET", "/me/player/recently-played", {"limit": 50}) or {}
            seen, out = set(), []
            for i in res.get("items", []):
                t = i.get("track")
                if t and t["uri"] not in seen:
                    seen.add(t["uri"])
                    out.append(track_from_api(t))
            return out

        def playlists() -> list[Item]:
            res = self.request("GET", "/me/playlists", {"limit": 50}) or {}
            return [self._playlist_collection(p) for p in res.get("items", []) if p]

        return [
            Collection("♥ Liked Songs", "your library", liked),
            Collection("◷ Recently played", "history", recent),
            Collection("☰ My playlists", "your library", playlists),
        ]
