"""Scene renderer: spinning vinyl with the cover as label, tonearm, synced lyrics.

Everything is drawn with Pillow/numpy as a real raster image (no character art)
and shipped to the terminal through ``gfx``.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .lyrics import Lyrics
from .models import Track, fmt_time

_FONT_CANDIDATES = {
    False: [
        "C:/Windows/Fonts/segoeui.ttf",
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "DejaVuSans.ttf",
        "arial.ttf",
    ],
    True: [
        "C:/Windows/Fonts/seguisb.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
        "arialbd.ttf",
    ],
}


@lru_cache(maxsize=32)
def get_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    override = os.environ.get("MC_FONT")
    for path in ([override] if override else []) + _FONT_CANDIDATES[bold]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


@dataclass
class SceneState:
    track: Track | None = None
    lyrics: Lyrics | None = None
    lyrics_status: str = "none"  # loading | ok | none
    pos: float = 0.0
    duration: float = 0.0
    playing: bool = False
    loading: bool = False
    source_label: str = ""
    extra: dict = field(default_factory=dict)


def _lerp(a, b, t):
    return a + (b - a) * t


def _smooth(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def _accent_from(cover: Image.Image | None) -> tuple[int, int, int]:
    if cover is None:
        return (196, 120, 70)
    small = np.asarray(cover.convert("RGB").resize((40, 40)), dtype=np.float32) / 255.0
    mx, mn = small.max(2), small.min(2)
    sat = (mx - mn) / (mx + 1e-6)
    w = sat * mx + 0.02
    rgb = (small * w[..., None]).sum((0, 1)) / w.sum()
    rgb = rgb / max(rgb.max(), 1e-6)
    rgb = np.clip(rgb * 0.92 + 0.08, 0, 1)
    return tuple(int(v * 255) for v in rgb)  # type: ignore[return-value]


class SceneRenderer:
    def __init__(self, width: int, height: int):
        self.w, self.h = width, height
        self.pad = int(height * 0.06)
        self.D = min(height - 2 * self.pad, int(width * 0.42))
        self.R = self.D / 2
        self.cx = self.pad + self.R
        self.cy = height / 2
        self.angle = 0.0
        self.omega = 0.0
        self.arm_phi: float | None = None
        self.arm_settled = False
        self._cover_key: str | None = None
        self._disc: Image.Image | None = None
        self._bg: Image.Image | None = None
        self._accent = (196, 120, 70)
        self._sheen = self._build_sheen()
        self._layout_cache: tuple[int, int, list] | None = None
        self._set_cover_inner(None, None)

    # ------------------------------------------------------------------ cover
    def set_cover(self, key: str | None, cover: Image.Image | None) -> None:
        if key == self._cover_key and self._disc is not None:
            return
        self._set_cover_inner(key, cover)

    def _set_cover_inner(self, key: str | None, cover: Image.Image | None) -> None:
        self._cover_key = key
        self._accent = _accent_from(cover)
        self._disc = self._build_disc(cover)
        self._bg = self._build_bg()

    def _build_disc(self, cover: Image.Image | None) -> Image.Image:
        ss = 2
        S = int(self.D) * ss
        c = (S - 1) / 2
        yy, xx = np.mgrid[:S, :S].astype(np.float32)
        r = np.hypot(xx - c, yy - c) / c
        lum = 17 + 5.5 * np.sin(r * S * 1.15) + 2.5 * np.sin(r * S * 0.37)
        for gap in (0.63, 0.76, 0.87):
            band = np.exp(-(((r - gap) / 0.008) ** 2))
            lum = lum * (1 - 0.85 * band) + 9 * band
        lum = np.where(r < 0.47, 15 + 2 * np.sin(r * S * 0.2), lum)
        lum = np.where(r > 0.965, 20 + 4 * (r - 0.965) * 60, lum)
        rgb = np.stack([lum, lum, lum * 1.08], -1)
        alpha = np.clip((1 - r) * c + 0.5, 0, 1)
        # label
        rl = 0.335
        lab = int(rl * c * 2)
        if cover is not None:
            sq = cover.convert("RGB")
            m = min(sq.size)
            sq = sq.crop(((sq.width - m) // 2, (sq.height - m) // 2, (sq.width + m) // 2, (sq.height + m) // 2))
            sq = sq.resize((lab, lab), Image.Resampling.LANCZOS)
            lab_rgb = np.asarray(sq, dtype=np.float32)
        else:
            gy, gx = np.mgrid[:lab, :lab].astype(np.float32)
            d = np.hypot(gx - lab / 2, gy - lab / 2) / (lab / 2)
            base = np.array(self._accent, dtype=np.float32)
            lab_rgb = base[None, None, :] * (0.55 + 0.45 * (1 - d))[..., None]
        o = int(c - lab / 2)
        region = (slice(o, o + lab), slice(o, o + lab))
        gy, gx = np.mgrid[:lab, :lab].astype(np.float32)
        ld = np.hypot(gx - (lab - 1) / 2, gy - (lab - 1) / 2) / (lab / 2)
        lab_rgb = lab_rgb * (1 - 0.18 * ld**3)[..., None]  # soft vignette
        lab_a = np.clip((1 - ld) * (lab / 2) + 0.5, 0, 1)
        blend = lab_a[..., None]
        rgb[region] = rgb[region] * (1 - blend) + lab_rgb * blend
        # label edge ring + spindle hole
        ring = np.exp(-(((r - rl) / 0.006) ** 2))[..., None]
        rgb = rgb * (1 - 0.7 * ring)
        hole = np.clip((r - 0.026) * c + 0.5, 0, 1)
        halo = np.exp(-(((r - 0.034) / 0.008) ** 2))[..., None]
        rgb = rgb * (1 - 0.6 * halo) + 200 * 0.0
        alpha = alpha * hole
        out = np.dstack([np.clip(rgb, 0, 255), alpha * 255]).astype(np.uint8)
        img = Image.fromarray(out, "RGBA").resize((int(self.D), int(self.D)), Image.Resampling.LANCZOS)
        return img

    def _build_sheen(self) -> Image.Image:
        D = int(self.D)
        c = (D - 1) / 2
        yy, xx = np.mgrid[:D, :D].astype(np.float32)
        r = np.hypot(xx - c, yy - c) / c
        th = np.arctan2(yy - c, xx - c)
        wedge = np.clip(np.cos(2 * (th + 0.8)), 0, 1) ** 10
        fade = np.clip((r - 0.36) / 0.1, 0, 1) * np.clip((1.0 - r) / 0.02, 0, 1)
        a = wedge * fade * 0.20
        rim = np.exp(-(((r - 0.985) / 0.01) ** 2)) * 0.18
        a = np.clip(a + rim, 0, 1)
        arr = np.dstack([np.full_like(a, 235), np.full_like(a, 238), np.full_like(a, 255), a * 255])
        return Image.fromarray(arr.astype(np.uint8), "RGBA")

    def _build_bg(self) -> Image.Image:
        W, H = self.w, self.h
        ac = np.array(self._accent, dtype=np.float32)
        yy, xx = np.mgrid[:H, :W].astype(np.float32)
        t = yy / H
        base = ac[None, None, :] * (0.20 - 0.14 * t)[..., None] + 6
        d = np.hypot(xx - self.cx, yy - self.cy) / self.R
        base += ac[None, None, :] * (0.26 * np.exp(-((d / 1.45) ** 2)))[..., None]
        vig = 1 - 0.35 * (np.hypot(xx - W / 2, yy - H / 2) / math.hypot(W / 2, H / 2)) ** 2
        base *= vig[..., None]
        bg = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB")
        # platter + soft shadow
        shadow = Image.new("L", (W, H), 0)
        sd = ImageDraw.Draw(shadow)
        pr = self.R + self.pad * 0.55
        sd.ellipse([self.cx - pr + 4, self.cy - pr + 10, self.cx + pr + 4, self.cy + pr + 10], fill=170)
        shadow = shadow.filter(ImageFilter.GaussianBlur(self.pad * 0.5))
        bg.paste((0, 0, 0), (0, 0), shadow)
        ss = 3
        plat = Image.new("RGBA", (int(pr * 2) * ss, int(pr * 2) * ss), (0, 0, 0, 0))
        pd = ImageDraw.Draw(plat)
        n = plat.width
        pd.ellipse([0, 0, n - 1, n - 1], fill=(54, 54, 58, 255))
        m = int(n * 0.012)
        pd.ellipse([m, m, n - 1 - m, n - 1 - m], fill=(28, 28, 31, 255))
        plat = plat.resize((int(pr * 2), int(pr * 2)), Image.Resampling.LANCZOS)
        bg.paste(plat, (int(self.cx - pr), int(self.cy - pr)), plat)
        return bg

    # ---------------------------------------------------------------- tonearm
    def _arm_phi_for(self, frac: float) -> float:
        out = self._phi_for_radius(0.945)
        inn = self._phi_for_radius(0.50)
        return _lerp(out, inn, min(max(frac, 0), 1))

    @lru_cache(maxsize=16)  # noqa: B019
    def _phi_for_radius(self, rs: float) -> float:
        R = self.R
        px, py = 1.10 * R, -0.55 * R
        L = 1.05 * R
        phis = np.linspace(math.pi / 2, math.pi, 4000)
        sx = px + L * np.cos(phis)
        sy = py + L * np.sin(phis)
        return float(phis[np.argmin(np.abs(np.hypot(sx, sy) - rs * R))])

    @lru_cache(maxsize=96)  # noqa: B019
    def _arm_layer(self, phi_q: int) -> Image.Image:
        phi = phi_q / 200.0
        R = self.R
        ss = 3
        W, H = self.w, self.h
        # draw only the area right of the disc centre line
        x0 = int(self.cx - 0.2 * R)
        bw = int(self.cx + 1.45 * R) - x0
        layer = Image.new("RGBA", (bw * ss, H * ss), (0, 0, 0, 0))
        shadow = Image.new("RGBA", layer.size, (0, 0, 0, 0))

        def P(rx, ry):
            return ((self.cx + rx - x0) * ss, (self.cy + ry) * ss)

        px, py = 1.10 * R, -0.55 * R
        L = 1.05 * R
        tip = (px + L * math.cos(phi), py + L * math.sin(phi))
        u = (math.cos(phi), math.sin(phi))
        # counterweight end
        back = (px - 0.20 * R * u[0], py - 0.20 * R * u[1])
        # headshell: bend slightly
        hs_len = 0.13 * R
        ang_h = phi + 0.35
        hs_end = (tip[0] + hs_len * math.cos(ang_h) * 0.0 + 0, tip[1])
        hs_dir = (math.cos(ang_h), math.sin(ang_h))
        neck = (tip[0] - 0.02 * R * u[0], tip[1] - 0.02 * R * u[1])
        hs_end = (neck[0] + hs_len * hs_dir[0], neck[1] + hs_len * hs_dir[1])
        for img, off, col, wmul in ((shadow, (0.025 * R, 0.045 * R), (0, 0, 0, 150), 1.0), (layer, (0, 0), None, 1.0)):
            d = ImageDraw.Draw(img)

            def line(a, b, width, fill, o=off, d=d):
                d.line([P(a[0] + o[0], a[1] + o[1]), P(b[0] + o[0], b[1] + o[1])], fill=fill, width=int(width * ss))

            def disc(c, rad, fill, o=off, d=d):
                x, y = P(c[0] + o[0], c[1] + o[1])
                rr = rad * ss
                d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=fill)

            if col:
                line(back, (px, py), 0.085 * R, col)
                line((px, py), neck, 0.026 * R, col)
                line(neck, hs_end, 0.05 * R, col)
                disc((px, py), 0.085 * R, col)
            else:
                line(back, (px, py), 0.085 * R, (38, 38, 42, 255))
                line((px - 0.08 * R * u[0], py - 0.08 * R * u[1]), back, 0.088 * R, (70, 70, 76, 255))
                line((px, py), neck, 0.026 * R, (150, 150, 158, 255))
                line((px, py), neck, 0.010 * R, (232, 232, 238, 255), o=(-0.006 * R, -0.006 * R))
                line(neck, hs_end, 0.05 * R, (24, 24, 26, 255))
                line((neck[0], neck[1]), (neck[0] + 0.05 * R * hs_dir[0], neck[1] + 0.05 * R * hs_dir[1]), 0.03 * R, (200, 160, 70, 255))
                disc((px, py), 0.085 * R, (60, 60, 66, 255))
                disc((px, py), 0.055 * R, (130, 130, 138, 255))
                disc((px, py), 0.022 * R, (225, 225, 230, 255))
        shadow = shadow.filter(ImageFilter.GaussianBlur(4 * ss))
        shadow.alpha_composite(layer)
        out = shadow.resize((bw, H), Image.Resampling.LANCZOS)
        out.info["x0"] = x0
        return out

    # ----------------------------------------------------------------- update
    def advance(self, dt: float, playing: bool) -> None:
        target = 160.0 if playing else 0.0
        self.omega += (target - self.omega) * min(1.0, dt * (2.2 if playing else 1.4))
        if abs(self.omega) < 0.2 and not playing:
            self.omega = 0.0
        self.angle = (self.angle + self.omega * dt) % 360.0

    # ----------------------------------------------------------------- render
    def render(self, dt: float, st: SceneState) -> Image.Image:
        self.advance(dt, st.playing)
        frame = self._bg.copy()  # type: ignore[union-attr]
        D = int(self.D)
        pos = (int(self.cx - self.R), int(self.cy - self.R))
        disc = self._disc.rotate(-self.angle, resample=Image.Resampling.BICUBIC)  # type: ignore[union-attr]
        frame.paste(disc, pos, disc)
        sheen_mask = self._sheen.getchannel("A")
        # keep sheen inside the (hole-less) disc silhouette
        frame.paste(self._sheen.convert("RGB"), pos, sheen_mask)

        # tonearm: lifted at rest, tracks the groove while playing
        frac = (st.pos / st.duration) if st.duration else 0.0
        has_track = st.track is not None and not st.loading
        target = self._arm_phi_for(frac) if (st.playing and has_track) else self._phi_for_radius(0.945) - 0.30
        if self.arm_phi is None:
            self.arm_phi = target
        self.arm_phi += (target - self.arm_phi) * min(1.0, dt * 3.0)
        self.arm_settled = abs(target - self.arm_phi) < 0.004
        arm = self._arm_layer(int(round(self.arm_phi * 200)))
        frame.paste(arm, (arm.info["x0"], 0), arm)

        self._draw_panel(frame, st)
        return frame

    # ------------------------------------------------------------------ panel
    def _draw_panel(self, frame: Image.Image, st: SceneState) -> None:
        H, W = self.h, self.w
        x0 = int(self.cx + 1.30 * self.R)
        pw = W - x0 - self.pad
        if pw < 120:
            return
        d = ImageDraw.Draw(frame)
        f_title = get_font(max(14, int(H * 0.082)), True)
        f_art = get_font(max(11, int(H * 0.05)))
        f_small = get_font(max(10, int(H * 0.038)))
        accent = self._accent
        y = self.pad
        tr = st.track
        title = tr.title if tr else "Nothing playing"
        sub = tr.subtitle() if tr else "Select a track below"
        d.text((x0, y), self._fit(title, f_title, pw), font=f_title, fill=(246, 246, 248))
        y += int(f_title.size * 1.28)
        d.text((x0, y), self._fit(sub, f_art, pw - 120), font=f_art, fill=(170, 172, 182))
        if st.source_label:
            tag = st.source_label.upper()
            tw = d.textlength(tag, font=f_small)
            bx = x0 + pw - tw - 22
            d.rounded_rectangle([bx, y + 2, bx + tw + 22, y + 2 + f_small.size + 8], radius=12, outline=accent, width=1)
            d.text((bx + 11, y + 5), tag, font=f_small, fill=accent)
        y += int(f_art.size * 1.5)

        bar_h = int(H * 0.16)
        zone_top, zone_bot = y + 4, H - self.pad - bar_h
        self._draw_lyrics(frame, st, x0, zone_top, pw, zone_bot - zone_top)
        self._draw_progress(frame, st, x0, zone_bot + int(bar_h * 0.25), pw, f_small)

    @staticmethod
    def _fit(text: str, font, width: float) -> str:
        if font.getlength(text) <= width:
            return text
        while text and font.getlength(text + "…") > width:
            text = text[:-1]
        return text.rstrip() + "…"

    def _wrap(self, text: str, font, width: float) -> list[str]:
        words, lines, cur = text.split(), [], ""
        for w in words:
            trial = f"{cur} {w}".strip()
            if font.getlength(trial) <= width or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines or [""]

    def _draw_lyrics(self, frame, st: SceneState, x0, top, pw, zh) -> None:
        f = get_font(max(13, int(self.h * 0.066)))
        lh = int(f.size * 1.32)
        cy = zh / 2
        msg = None
        if st.track is None:
            msg = ""
        elif st.lyrics_status == "loading":
            msg = "Searching lyrics…"
        elif st.lyrics is None or not st.lyrics.lines:
            msg = "No lyrics found for this track"
        if msg is not None:
            if msg:
                m = Image.new("L", (pw, lh), 0)
                ImageDraw.Draw(m).text((0, 0), msg, font=f, fill=255)
                m = m.point(lambda v: int(v * 0.45))
                frame.paste((200, 200, 210), (x0, int(top + cy - lh / 2)), m)
            return

        lyr = st.lyrics
        assert lyr is not None
        cache_id = (id(lyr), pw)
        if self._layout_cache is None or self._layout_cache[:2] != cache_id:
            items, ytop = [], 0.0
            gap = lh * 0.55
            for _, text in lyr.lines:
                wrapped = self._wrap(text, f, pw - 8) if text else ["♪"]
                h = len(wrapped) * lh
                items.append((wrapped, ytop, h, ytop + h / 2))
                ytop += h + gap
            self._layout_cache = (cache_id[0], cache_id[1], items)
        items = self._layout_cache[2]

        idx = lyr.index_at(st.pos)
        if idx >= 0:
            since = st.pos - lyr.lines[idx][0]
            ease = _smooth(since / 0.5)
            prev_c = items[idx - 1][3] if idx > 0 else items[0][3] - lh * 1.8
            scroll = _lerp(prev_c, items[idx][3], ease)
        else:
            ease, scroll = 1.0, items[0][3] - lh * 1.8
        accent = np.array(self._accent, dtype=np.float32)
        bright = np.array([255, 255, 255], dtype=np.float32) * 0.82 + accent * 0.18
        dim = np.array([150, 152, 164], dtype=np.float32)
        half = zh / 2
        for i, (wrapped, _yt, h, c) in enumerate(items):
            dist = abs(c - scroll)
            if dist > half + h:
                continue
            fade = max(0.0, 1.0 - (dist / (half * 1.12)) ** 2.3)
            if fade <= 0.02:
                continue
            strength = ease if i == idx else (1 - ease if i == idx - 1 else 0.0)
            col = tuple(int(v) for v in dim + (bright - dim) * strength)
            alpha = fade * (0.68 + 0.32 * strength)
            yline = top + cy + (c - scroll) - h / 2
            for k, txt in enumerate(wrapped):
                if not txt:
                    continue
                m = Image.new("L", (pw, lh), 0)
                ImageDraw.Draw(m).text((0, 0), txt, font=f, fill=255)
                m = m.point(lambda v, a=alpha: int(v * a))
                frame.paste(col, (x0, int(yline + k * lh)), m)

    def _draw_progress(self, frame, st: SceneState, x0, y, pw, f_small) -> None:
        ss = 3
        hh = 36
        strip = Image.new("RGBA", (pw * ss, hh * ss), (0, 0, 0, 0))
        d = ImageDraw.Draw(strip)
        icon_w = 30
        bx0, bx1 = (icon_w + 12) * ss, (pw - 120) * ss
        cy = hh * ss // 2
        d.rounded_rectangle([bx0, cy - 3 * ss, bx1, cy + 3 * ss], radius=3 * ss, fill=(255, 255, 255, 50))
        frac = min(max(st.pos / st.duration, 0), 1) if st.duration else 0
        fx = bx0 + (bx1 - bx0) * frac
        ac = self._accent + (255,)
        if fx > bx0:
            d.rounded_rectangle([bx0, cy - 3 * ss, fx, cy + 3 * ss], radius=3 * ss, fill=ac)
        d.ellipse([fx - 7 * ss, cy - 7 * ss, fx + 7 * ss, cy + 7 * ss], fill=(255, 255, 255, 255))
        # play / pause glyph
        ix, iy = 4 * ss, cy
        if st.playing:
            for off in (0, 11):
                d.rounded_rectangle([ix + off * ss, iy - 9 * ss, ix + (off + 6) * ss, iy + 9 * ss], radius=ss, fill=(255, 255, 255, 255))
        else:
            d.polygon([(ix, iy - 10 * ss), (ix, iy + 10 * ss), (ix + 19 * ss, iy)], fill=(255, 255, 255, 255))
        strip = strip.resize((pw, hh), Image.Resampling.LANCZOS)
        frame.paste(strip, (x0, y), strip)
        dr = ImageDraw.Draw(frame)
        label = f"{fmt_time(st.pos)} / {fmt_time(st.duration) if st.duration else '--:--'}"
        tw = dr.textlength(label, font=f_small)
        dr.text((x0 + pw - tw, y + hh / 2 - f_small.size * 0.7), label, font=f_small, fill=(190, 192, 202))


def ensure_utf8() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001, S110
            pass
