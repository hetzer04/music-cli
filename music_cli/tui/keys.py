"""Cross-platform non-blocking keyboard input."""

from __future__ import annotations

import os
import sys
import time

_WIN_MAP = {
    "H": "up",
    "P": "down",
    "K": "left",
    "M": "right",
    "G": "home",
    "O": "end",
    "I": "pgup",
    "Q": "pgdn",
    "S": "delete",
}
_CSI_MAP = {
    "A": "up",
    "B": "down",
    "C": "right",
    "D": "left",
    "H": "home",
    "F": "end",
    "5~": "pgup",
    "6~": "pgdn",
    "3~": "delete",
}
_CTRL = {"\r": "enter", "\n": "enter", "\t": "tab", "\x7f": "backspace", "\x08": "backspace"}


class Keyboard:
    """Context manager yielding key tokens ('up', 'enter', 'a', ...)."""

    def __enter__(self) -> Keyboard:
        if os.name != "nt":
            import termios
            import tty

            self._fd = sys.stdin.fileno()
            self._old = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def __exit__(self, *exc) -> None:
        if os.name != "nt":
            import termios

            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)

    def read(self, timeout: float) -> str | None:
        return _read_windows(timeout) if os.name == "nt" else _read_posix(timeout)


def _read_windows(timeout: float) -> str | None:
    import msvcrt

    end = time.monotonic() + timeout
    while not msvcrt.kbhit():
        if time.monotonic() >= end:
            return None
        time.sleep(0.005)
    ch = msvcrt.getwch()
    if ch in ("\x00", "\xe0"):
        return _WIN_MAP.get(msvcrt.getwch())
    if ch == "\x1b":
        return "esc"
    if ch == "\x03":
        return "ctrl-c"
    if ch == " ":
        return "space"
    return _CTRL.get(ch, ch)


def _read_posix(timeout: float) -> str | None:
    import select

    fd = sys.stdin.fileno()
    if not select.select([fd], [], [], timeout)[0]:
        return None
    data = os.read(fd, 64)
    text = data.decode("utf-8", "ignore")
    if not text:
        return None
    if text[0] == "\x1b":
        if len(text) == 1:
            return "esc"
        body = text[2:] if text[1] in "[O" else ""
        return _CSI_MAP.get(body[-2:]) or _CSI_MAP.get(body[-1:])
    if text[0] == "\x03":
        return "ctrl-c"
    if text[0] == " ":
        return "space"
    return _CTRL.get(text[0], text[0])


def read_raw_reply(timeout: float) -> str | None:
    """Read a raw terminal reply (e.g. cell-size report) ending in a letter."""
    buf = ""
    end = time.monotonic() + timeout
    if os.name == "nt":
        import msvcrt

        while time.monotonic() < end:
            if msvcrt.kbhit():
                buf += msvcrt.getwch()
                if buf.endswith("t") and buf.startswith("\x1b["):
                    return buf
            else:
                time.sleep(0.005)
        return None
    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while time.monotonic() < end:
            if select.select([fd], [], [], 0.02)[0]:
                buf += os.read(fd, 64).decode("utf-8", "ignore")
                if buf.endswith("t"):
                    return buf
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
    return None
