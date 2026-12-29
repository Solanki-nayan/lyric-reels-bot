from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .base import (
    HEIGHT,
    NUM_BANDS,
    WIDTH,
    BaseStyle,
    LyricState,
    detect_script,
    load_font,
    wrap_text_lines,
)


def _vertical_gradient(top_rgb: Tuple[int, int, int], mid_rgb: Tuple[int, int, int], bot_rgb: Tuple[int, int, int]) -> Image.Image:
    y = np.linspace(0.0, 1.0, HEIGHT, dtype=np.float32)
    arr = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for c in range(3):
        upper = y <= 0.52
        col = np.empty(HEIGHT, dtype=np.float32)
        t_up = y[upper] / 0.52
        t_dn = (y[~upper] - 0.52) / 0.48
        col[upper] = top_rgb[c] * (1.0 - t_up) + mid_rgb[c] * t_up
        col[~upper] = mid_rgb[c] * (1.0 - t_dn) + bot_rgb[c] * t_dn
        arr[:, :, c] = np.clip(col[:, None], 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


class MidnightNeonStyle(BaseStyle):
    name = "midnight_neon"
    moods = ("sad", "heartbreak", "night", "lofi", "energetic", "moody", "intense", "broken", "alone")
    description = "Deep indigo night gradient, glowing cyan/magenta bokeh particles, mirrored neon bars, and neon-halo lyrics."

    def __init__(self, seed: int = 101):
        super().__init__(seed=seed)
        self.bg_base = _vertical_gradient((8, 10, 28), (18, 14, 48), (6, 8, 20))

        # Precompute static particle trajectories
        self.num_particles = 55
        self.px = self.rng.uniform(0, WIDTH, self.num_particles)
        self.py = self.rng.uniform(0, HEIGHT, self.num_particles)
        self.pspeed = self.rng.uniform(18, 65, self.num_particles)
        self.pradius = self.rng.uniform(2, 7, self.num_particles)
        self.pphase = self.rng.uniform(0, math.tau, self.num_particles)
        self.pcolor = [
            (0, 238, 255) if i % 3 != 0 else (255, 64, 180)
            for i in range(self.num_particles)
        ]

        # Precompute subtle corner radial glow layers (scaled per beat)
        self.glow_cyan = self._make_radial_glow(680, (0, 220, 255), alpha_max=70)
        self.glow_pink = self._make_radial_glow(640, (255, 48, 165), alpha_max=65)

    @staticmethod
    def _make_radial_glow(size: int, rgb: Tuple[int, int, int], alpha_max: int) -> Image.Image:
        yy, xx = np.mgrid[0:size, 0:size]
        cx = cy = (size - 1) / 2.0
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (size / 2.0)
        alpha = (np.clip(1.0 - dist, 0.0, 1.0) ** 2.1) * alpha_max
        arr = np.zeros((size, size, 4), dtype=np.uint8)
        arr[:, :, 0] = rgb[0]
        arr[:, :, 1] = rgb[1]
        arr[:, :, 2] = rgb[2]
        arr[:, :, 3] = alpha.astype(np.uint8)
        return Image.fromarray(arr, mode="RGBA")

    def render_frame(
        self,
        frame_idx: int,
        t: float,
        energy: float,
        bass: float,
        beat: float,
        bands: np.ndarray,
        lyric_state: LyricState,
        info: Dict[str, str],
        duration: float,
    ) -> Image.Image:
        frame = self.bg_base.copy().convert("RGBA")

        # 1. Beat-reactive neon ambient glows
        pulse = 0.65 + 0.55 * beat + 0.25 * energy
        cyan_layer = self.glow_cyan.copy()
        cyan_layer.putalpha(cyan_layer.getchannel("A").point(lambda a: min(255, int(a * pulse))))
        ox_c = int(-140 + 45 * math.sin(t * 0.45))
        oy_c = int(180 + 55 * math.cos(t * 0.35))
        frame.alpha_composite(cyan_layer, dest=(ox_c, oy_c))

        pink_layer = self.glow_pink.copy()
        pink_layer.putalpha(pink_layer.getchannel("A").point(lambda a: min(255, int(a * (0.6 + 0.5 * bass)))))
        ox_p = int(WIDTH - 520 + 40 * math.cos(t * 0.38))
        oy_p = int(1020 + 60 * math.sin(t * 0.28))
        frame.alpha_composite(pink_layer, dest=(ox_p, oy_p))

        # 2. Floating neon particles
        overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        for i in range(self.num_particles):
            x = (self.px[i] + 18 * math.sin(t * 0.7 + self.pphase[i])) % WIDTH
            y = (self.py[i] - t * self.pspeed[i]) % HEIGHT
            twinkle = 0.45 + 0.55 * math.sin(t * 2.2 + self.pphase[i])
            r = self.pradius[i] * (0.9 + 0.45 * beat)
            alpha = int(min(220, (70 + 115 * energy) * twinkle))
            rgb = self.pcolor[i]
            odraw.ellipse((x - r, y - r, x + r, y + r), fill=(rgb[0], rgb[1], rgb[2], alpha))

        # 3. Header metadata (top safe area for Reels UI)
        title = info.get("title", "Untitled")
        artist = info.get("artist", "")
        title_script = detect_script(title)
        title_font = load_font(title_script, 36, "sans_bold")
        artist_font = load_font(detect_script(artist), 26, "regular")

        tw = odraw.textlength(title, font=title_font)
        odraw.text(((WIDTH - tw) / 2, 185), title, font=title_font, fill=(230, 246, 255, 225))
        if artist:
            aw = odraw.textlength(artist, font=artist_font)
            odraw.text(((WIDTH - aw) / 2, 236), artist.upper(), font=artist_font, fill=(0, 230, 255, 190))

        # Subtle glowing divider under header
        line_w = int(160 + 80 * beat)
        lx0 = (WIDTH - line_w) // 2
        odraw.rounded_rectangle((lx0, 286, lx0 + line_w, 290), radius=2, fill=(0, 230, 255, 160))

        frame.alpha_composite(overlay)

        # 4. Lyrics (active with neon glow + ghosted previous cue)
        center_y = 890
        if lyric_state.previous is not None and lyric_state.active is not None:
            prev_text = lyric_state.previous.text
            prev_font = load_font(detect_script(prev_text), 44, "regular")
            pdraw = ImageDraw.Draw(frame)
            plines = wrap_text_lines(pdraw, prev_text, prev_font, WIDTH - 180)[-2:]
            py = center_y - 210 - len(plines) * 58
            p_alpha = int(85 * (1.0 - 0.35 * lyric_state.progress))
            prev_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
            pl_draw = ImageDraw.Draw(prev_layer)
            for ln in plines:
                lw = pl_draw.textlength(ln, font=prev_font)
                pl_draw.text(((WIDTH - lw) / 2, py), ln, font=prev_font, fill=(195, 210, 240, p_alpha))
                py += 62
            frame.alpha_composite(prev_layer)

        if lyric_state.active is not None and lyric_state.fade > 0.01:
            text = lyric_state.active.text
            script = detect_script(text)
            font_size = 66 if len(text) <= 44 else (56 if len(text) <= 75 else 48)
            font = load_font(script, font_size, "sans_bold")

            tmp_draw = ImageDraw.Draw(frame)
            lines = wrap_text_lines(tmp_draw, text, font, WIDTH - 150)
            line_h = int(font_size * 1.48)
            total_h = len(lines) * line_h
            slide_offset = int((1.0 - lyric_state.fade) * 34)
            start_y = center_y - total_h // 2 + slide_offset

            glow_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
            text_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
            gdraw = ImageDraw.Draw(glow_layer)
            tdraw = ImageDraw.Draw(text_layer)

            a_main = int(255 * lyric_state.fade)
            a_glow = int((145 + 90 * beat) * lyric_state.fade)

            y = start_y
            for ln in lines:
                lw = tdraw.textlength(ln, font=font)
                x = (WIDTH - lw) / 2
                # Outer cyan glow
                gdraw.text((x, y), ln, font=font, fill=(0, 232, 255, a_glow))
                # Slight shadow + crisp white core
                tdraw.text((x + 3, y + 4), ln, font=font, fill=(5, 8, 22, int(200 * lyric_state.fade)))
                tdraw.text((x, y), ln, font=font, fill=(255, 255, 255, a_main))
                y += line_h

            glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=10))
            frame.alpha_composite(glow_layer)
            frame.alpha_composite(text_layer)

        # 5. Center-mirrored neon bar audio visualizer
        viz_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        vdraw = ImageDraw.Draw(viz_layer)
        viz_y = 1430
        bar_count = NUM_BANDS
        total_w = WIDTH - 180
        gap = 8
        bar_w = max(8, (total_w - gap * (bar_count - 1)) // bar_count)
        start_x = (WIDTH - (bar_count * bar_w + (bar_count - 1) * gap)) // 2

        for i in range(bar_count):
            mag = float(bands[i])
            bh = max(10, int((mag ** 0.85) * 195 + 14 * beat))
            frac = i / max(1, bar_count - 1)
            r = int(0 * (1 - frac) + 255 * frac)
            g = int(235 * (1 - frac) + 58 * frac)
            b = int(255 * (1 - frac) + 185 * frac)
            bx0 = start_x + i * (bar_w + gap)
            bx1 = bx0 + bar_w
            vdraw.rounded_rectangle(
                (bx0, viz_y - bh // 2, bx1, viz_y + bh // 2),
                radius=bar_w // 2,
                fill=(r, g, b, 215),
            )

        # 6. Minimal playback progress bar (safe above bottom Reels UI)
        prog_y = 1595
        px0, px1 = 140, WIDTH - 140
        progress = max(0.0, min(1.0, t / max(0.01, duration)))
        vdraw.rounded_rectangle((px0, prog_y, px1, prog_y + 6), radius=3, fill=(255, 255, 255, 55))
        fill_x1 = int(px0 + (px1 - px0) * progress)
        if fill_x1 > px0:
            vdraw.rounded_rectangle((px0, prog_y, fill_x1, prog_y + 6), radius=3, fill=(0, 238, 255, 235))

        frame.alpha_composite(viz_layer)
        return frame.convert("RGB")
