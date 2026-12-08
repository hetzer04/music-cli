"""Tests for the graphical TUI building blocks (no terminal or audio device needed)."""

import re

import numpy as np
from PIL import Image

from music_cli.tui import gfx
from music_cli.tui.app import _fit, _width
from music_cli.tui.lyrics import Lyrics, clean_title, guess_artist_title, parse_lrc
from music_cli.tui.models import Track, fmt_time
from music_cli.tui.scene import SceneRenderer, SceneState


def decode_sixel(data: str, w: int, h: int) -> np.ndarray:
    body = data[data.index("q") + 1 : -2]
    body = re.sub(r'^"[\d;]+', "", body)
    pal: dict[int, tuple[int, int, int]] = {}
    out = np.zeros((h + 6, w, 3), dtype=np.int32)
    x = y = 0
    color = 0
    i = 0
    while i < len(body):
        c = body[i]
        if c == "#":
            m = re.match(r"#(\d+)(?:;2;(\d+);(\d+);(\d+))?", body[i:])
            assert m
            color = int(m[1])
            if m[2] is not None:
                pal[color] = tuple(round(int(v) * 255 / 100) for v in m.groups()[1:])  # type: ignore[assignment]
            i += m.end()
        elif c == "!":
            m = re.match(r"!(\d+)(.)", body[i:])
            assert m
            n, ch = int(m[1]), m[2]
            v = ord(ch) - 63
            for bit in range(6):
                if v >> bit & 1:
                    out[y + bit, x : x + n] = pal[color]
            x += n
            i += m.end()
        elif c == "$":
            x = 0
            i += 1
        elif c == "-":
            x, y = 0, y + 6
            i += 1
        else:
            v = ord(c) - 63
            for bit in range(6):
                if v >> bit & 1:
                    out[y + bit, x] = pal[color]
            x += 1
            i += 1
    return out[:h]


def test_sixel_roundtrip():
    rng = np.random.default_rng(1)
    base = np.zeros((20, 31, 3), dtype=np.uint8)
    base[:, :10] = (200, 30, 30)
    base[:, 10:20] = (30, 200, 30)
    base[5:15, 20:] = (30, 30, 200)
    base[0, 0] = rng.integers(0, 255, 3)
    img = Image.fromarray(base)
    sx = gfx.encode_sixel(img, colors=8)
    assert sx.startswith("\x1bPq") and sx.endswith("\x1b\\")
    dec = decode_sixel(sx, 31, 20)
    ref = np.asarray(img.quantize(8, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert("RGB"))
    assert np.abs(dec - ref.astype(np.int32)).max() <= 3


def test_kitty_and_iterm_payloads():
    img = Image.new("RGB", (8, 8), (10, 20, 30))
    assert gfx.encode_kitty(img).startswith("\x1b_Ga=T")
    assert gfx.encode_iterm(img).startswith("\x1b]1337;File=inline=1")


def test_detect_protocol(monkeypatch):
    for k in ("KITTY_WINDOW_ID", "WEZTERM_EXECUTABLE", "WT_SESSION", "TERM_PROGRAM", "MC_GFX"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("TERM", "xterm")
    assert gfx.detect_protocol() is None
    monkeypatch.setenv("WT_SESSION", "x")
    assert gfx.detect_protocol() == "sixel"
    assert gfx.detect_protocol("kitty") == "kitty"


def test_parse_lrc_and_index():
    lines = parse_lrc("[ti:x]\n[00:01.50]one\n[00:05.00][00:09.25]two\n[01:00.00]\n")
    assert [t for t, _ in lines] == [1.5, 5.0, 9.25, 60.0]
    lyr = Lyrics(lines, True)
    assert lyr.index_at(0.5) == -1
    assert lyr.index_at(1.5) == 0
    assert lyr.index_at(9.0) == 1
    assert lyr.index_at(999) == 3


def test_artist_title_guess():
    t = Track("Daft Punk - One More Time (Official Video)", "Daft Punk - Topic", source="youtube")
    assert guess_artist_title(t) == ("Daft Punk", "One More Time")
    assert clean_title("Song [Official Audio] (Remastered 2011)") == "Song"
    s = Track("Song", "Band", source="spotify")
    assert guess_artist_title(s) == ("Band", "Song")


def test_fit_width_and_time():
    assert _width(_fit("abcdef", 4)) == 4
    assert _fit("ab", 5) == "ab   "
    assert _width(_fit("日本語テキスト", 7)) == 7
    assert fmt_time(125) == "2:05"


def test_scene_renders_all_states():
    r = SceneRenderer(900, 320)
    st = SceneState()
    assert r.render(0.1, st).size == (900, 320)
    lyr = Lyrics([(0.0, "a long line " * 12), (3.0, "b"), (6.0, "")], True)
    st = SceneState(
        track=Track("T", "A", source="local"), lyrics=lyr, lyrics_status="ok", pos=3.2, duration=10, playing=True
    )
    a = r.render(0.1, st)
    b = r.render(0.1, st)
    assert np.asarray(a).tobytes() != np.asarray(b).tobytes()  # the record is spinning
    st.lyrics_status, st.lyrics = "none", None
    r.set_cover("k", Image.new("RGB", (64, 64), (200, 40, 40)))
    assert r.render(0.1, st).size == (900, 320)
