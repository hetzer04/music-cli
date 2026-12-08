"""Terminal raster graphics: Sixel, Kitty and iTerm2 inline-image protocols."""

from __future__ import annotations

import base64
import io
import os
import sys

import numpy as np
from PIL import Image

ESC = "\x1b"

PROTOCOLS = ("sixel", "kitty", "iterm")


def detect_protocol(override: str | None = None) -> str | None:
    """Pick the best image protocol for the current terminal (None = unsupported)."""
    forced = (override or os.environ.get("MC_GFX", "")).lower()
    if forced in PROTOCOLS:
        return forced
    env = os.environ
    term = env.get("TERM", "")
    prog = env.get("TERM_PROGRAM", "").lower()
    if env.get("KITTY_WINDOW_ID") or "kitty" in term or prog in ("ghostty", "wezterm"):
        return "kitty"
    if env.get("WEZTERM_EXECUTABLE"):
        return "kitty"
    if prog == "iterm.app":
        return "iterm"
    if env.get("WT_SESSION") or "sixel" in term or term.startswith(("foot", "mlterm", "contour")):
        return "sixel"
    return None


def enable_windows_vt() -> None:
    if os.name != "nt":
        return
    try:
        import ctypes

        k32 = ctypes.windll.kernel32
        for std in (-11, -12):
            h = k32.GetStdHandle(std)
            mode = ctypes.c_uint32()
            if k32.GetConsoleMode(h, ctypes.byref(mode)):
                k32.SetConsoleMode(h, mode.value | 0x0004)
    except Exception:  # noqa: BLE001, S110
        pass


_WEIGHTS = (1 << np.arange(6, dtype=np.uint8))[None, :, None]
_CH = [chr(v + 63) for v in range(64)]


def _band_rows(rows: np.ndarray, colors: list[int]) -> str:
    """Encode one 6-pixel-high band for all colors present, fully vectorised."""
    w = rows.shape[1]
    cs = np.asarray(colors, dtype=np.uint8)[:, None, None]
    vals = ((rows[None] == cs) * _WEIGHTS).sum(axis=1).astype(np.uint8)  # (C, W)
    flat = vals.ravel()
    brk = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    row_starts = np.arange(0, flat.size, w)
    starts = np.union1d(brk, row_starts)
    lens = np.diff(np.append(starts, flat.size)).tolist()
    vs = flat[starts].tolist()
    ch = _CH
    strs = [f"!{n}{ch[v]}" if n > 3 else ch[v] * n for n, v in zip(lens, vs, strict=True)]
    bounds = np.searchsorted(starts, np.append(row_starts, flat.size)).tolist()
    parts: list[str] = []
    for k, c in enumerate(colors):
        a, b = bounds[k], bounds[k + 1]
        if vs[b - 1] == 0:  # drop trailing blank run
            b -= 1
        if b > a:
            parts.append(f"#{c}" + "".join(strs[a:b]))
    return "$".join(parts)


def encode_sixel(img: Image.Image, colors: int = 64) -> str:
    """Encode an image as a Sixel DCS string (numpy-accelerated)."""
    q = img.convert("RGB").quantize(
        colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )
    pal = (q.getpalette() or [])[: colors * 3]
    idx = np.asarray(q, dtype=np.uint8)
    h, w = idx.shape
    pad = (-h) % 6
    if pad:
        idx = np.pad(idx, ((0, pad), (0, 0)), constant_values=255)
    out = [f'{ESC}Pq"1;1;{w};{h}']
    for i in range(len(pal) // 3):
        r, g, b = pal[i * 3 : i * 3 + 3]
        out.append(f"#{i};2;{r * 100 // 255};{g * 100 // 255};{b * 100 // 255}")
    for band in range(0, h + pad, 6):
        rows = idx[band : band + 6]
        present = [c for c in np.unique(rows).tolist() if c != 255]
        out.append(_band_rows(rows, present))
        out.append("-")
    out.append(f"{ESC}\\")
    return "".join(out)


def encode_kitty(img: Image.Image, image_id: int = 7) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "PNG", compress_level=1)
    data = base64.standard_b64encode(buf.getvalue()).decode()
    chunks = [data[i : i + 4096] for i in range(0, len(data), 4096)] or [""]
    out = []
    for n, chunk in enumerate(chunks):
        more = 1 if n < len(chunks) - 1 else 0
        head = f"a=T,f=100,i={image_id},p=1,q=2,C=1," if n == 0 else ""
        out.append(f"{ESC}_G{head}m={more};{chunk}{ESC}\\")
    return "".join(out)


def encode_iterm(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "PNG", compress_level=1)
    data = base64.standard_b64encode(buf.getvalue()).decode()
    w, h = img.size
    return (
        f"{ESC}]1337;File=inline=1;width={w}px;height={h}px;"
        f"preserveAspectRatio=0;size={len(buf.getvalue())}:{data}\x07"
    )


def encode(img: Image.Image, protocol: str, colors: int = 64) -> str:
    if protocol == "sixel":
        return encode_sixel(img, colors)
    if protocol == "kitty":
        return encode_kitty(img)
    return encode_iterm(img)


def query_cell_size(timeout: float = 0.25) -> tuple[int, int] | None:
    """Ask the terminal for its cell size in pixels (CSI 16 t). None if unanswered."""
    if not sys.stdin.isatty():
        return None
    from .keys import read_raw_reply

    sys.stdout.write(f"{ESC}[16t")
    sys.stdout.flush()
    reply = read_raw_reply(timeout)
    if reply and reply.startswith(f"{ESC}[6;") and reply.endswith("t"):
        try:
            _, h, w = reply[2:-1].split(";")
            if int(h) > 4 and int(w) > 2:
                return int(w), int(h)
        except ValueError:
            return None
    return None
