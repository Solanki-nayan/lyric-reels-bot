from __future__ import annotations

import math
from typing import Dict, Tuple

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


def _sunset_gradient() -> Image.Image:
    stops = [
        (0.00, (56, 26, 48)),     # dusky plum
        (0.38, (148, 62, 54)),    # terracotta
        (0.72, (218, 128, 62)),   # warm amber
        (1.00, (44, 22, 34)),     # deep evening shadow
    ]
    y = np.linspace(0.0, 1.0, HEIGHT, dtype=np.float32)
    arr = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for c in range(3):
        xp = [s[0] for s in stops]
        fp = [s[1][c] for s in stops]
        col = np.interp(y, xp, fp)
        arr[:, :, c] = np.clip(col[:, None], 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


class GoldenHourStyle(BaseStyle):
    name = "golden_hour"
    moods = ("romantic", "love", "warm", "chill", "acoustic", "devotional", "peaceful", "happy", "soft", "soulful")
    description = "Warm sunset terracotta-amber gradient, drifting golden dust orbs, serif lyrics, and floating gold wave bars."

    def __init__(self, seed: int = 202):
        super().__init__(seed=seed)
        self.bg_base = _sunset_gradient()

        # Soft vignette for readable typography
        yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
        nx = (xx - WIDTH / 2.0) / (WIDTH / 2.0)
        ny = (yy - HEIGHT / 2.0) / (HEIGHT / 2.0)
        vig = np.clip((nx * nx * 0.75 + ny * ny * 0.65 - 0.15) * 140, 0, 155).astype(np.uint8)
        vig_arr = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
        vig_arr[:, :, 0] = 28
        vig_arr[:, :, 1] = 12
        vig_arr[:, :, 2] = 22
        vig_arr[:, :, 3] = vig
        self.bg_base = Image.alpha_composite(self.bg_base.convert("RGBA"), Image.fromarray(vig_arr, "RGBA"))

        # Soft golden sun glow behind center
        self.sun_glow = self._make_sun_glow(780)

        # Gentle floating golden dust particles
        self.num_orbs = 40
        self.ox = self.rng.uniform(0, WIDTH, self.num_orbs)
        self.oy = self.rng.uniform(0, HEIGHT, self.num_orbs)
        self.ospeed = self.rng.uniform(10, 32, self.num_orbs)
        self.oradius = self.rng.uniform(3, 13, self.num_orbs)
        self.ophase = self.rng.uniform(0, math.tau, self.num_orbs)

    @staticmethod
    def _make_sun_glow(size: int) -> Image.Image:
        yy, xx = np.mgrid[0:size, 0:size]
        cx = cy = (size - 1) / 2.0
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (size / 2.0)
        alpha = (np.clip(1.0 - dist, 0.0, 1.0) ** 2.3) * 90
        arr = np.zeros((size, size, 4), dtype=np.uint8)
        arr[:, :, 0] = 255
        arr[:, :, 1] = 212
        arr[:, :, 2] = 128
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
        frame = self.bg_base.copy()

        # 1. Warm pulsing sun halo behind lyrics
        sun_scale = 0.72 + 0.35 * beat + 0.22 * energy
        sun = self.sun_glow.copy()
        sun.putalpha(sun.getchannel("A").point(lambda a: min(255, int(a * sun_scale))))
        sx = (WIDTH - sun.width) // 2
        sy = int(600 + 18 * math.sin(t * 0.4))
        frame.alpha_composite(sun, dest=(sx, sy))

        # 2. Floating golden bokeh dust
        overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        for i in range(self.num_orbs):
            x = (self.ox[i] + 28 * math.sin(t * 0.45 + self.ophase[i])) % WIDTH
            y = (self.oy[i] - t * self.ospeed[i]) % HEIGHT
            twinkle = 0.5 + 0.5 * math.sin(t * 1.4 + self.ophase[i])
            r = self.oradius[i] * (0.9 + 0.22 * energy)
            alpha = int(min(130, (38 + 55 * energy) * twinkle))
            odraw.ellipse((x - r, y - r, x + r, y + r), fill=(255, 224, 155, alpha))
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=1.4))
        frame.alpha_composite(overlay)

        # 3. Header metadata
        hlayer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        hdraw = ImageDraw.Draw(hlayer)
        title = info.get("title", "Untitled")
        artist = info.get("artist", "")
        title_font = load_font(detect_script(title), 38, "serif_bold")
        artist_font = load_font(detect_script(artist), 25, "regular")

        tw = hdraw.textlength(title, font=title_font)
        hdraw.text(((WIDTH - tw) / 2, 195), title, font=title_font, fill=(255, 244, 220, 235))
        if artist:
            aw = hdraw.textlength(artist, font=artist_font)
            hdraw.text(((WIDTH - aw) / 2, 248), artist, font=artist_font, fill=(255, 212, 148, 210))

        # Subtle ornamental gold line + dot
        line_half = 110
        cy_line = 300
        hdraw.line((WIDTH // 2 - line_half, cy_line, WIDTH // 2 - 14, cy_line), fill=(255, 218, 150, 175), width=2)
        hdraw.line((WIDTH // 2 + 14, cy_line, WIDTH // 2 + line_half, cy_line), fill=(255, 218, 150, 175), width=2)
        hdraw.ellipse((WIDTH // 2 - 4, cy_line - 4, WIDTH // 2 + 4, cy_line + 4), fill=(255, 226, 165, 210))
        frame.alpha_composite(hlayer)

        # 4. Lyrics (warm cream serif with dark warm shadow & accent rules)
        center_y = 900
        if lyric_state.active is not None and lyric_state.fade > 0.01:
            text = lyric_state.active.text
            script = detect_script(text)
            font_size = 64 if len(text) <= 44 else (54 if len(text) <= 75 else 46)
            font = load_font(script, font_size, "serif_bold")

            tmp_draw = ImageDraw.Draw(frame)
            lines = wrap_text_lines(tmp_draw, text, font, WIDTH - 170)
            line_h = int(font_size * 1.52)
            total_h = len(lines) * line_h
            drift = int((1.0 - lyric_state.fade) * 20)
            start_y = center_y - total_h // 2 + drift

            tlayer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
            tdraw = ImageDraw.Draw(tlayer)
            alpha_main = int(255 * lyric_state.fade)
            alpha_shad = int(165 * lyric_state.fade)
            alpha_rule = int(170 * lyric_state.fade)

            # Accent rules framing the active lyric
            rule_w = int(90 + 40 * beat)
            tdraw.line(
                (WIDTH // 2 - rule_w, start_y - 34, WIDTH // 2 + rule_w, start_y - 34),
                fill=(255, 218, 150, alpha_rule),
                width=2,
            )
            tdraw.line(
                (WIDTH // 2 - rule_w, start_y + total_h + 26, WIDTH // 2 + rule_w, start_y + total_h + 26),
                fill=(255, 218, 150, alpha_rule),
                width=2,
            )

            y = start_y
            for ln in lines:
                lw = tdraw.textlength(ln, font=font)
                x = (WIDTH - lw) / 2
                tdraw.text((x + 2, y + 5), ln, font=font, fill=(38, 14, 18, alpha_shad))
                tdraw.text((x, y), ln, font=font, fill=(255, 246, 228, alpha_main))
                y += line_h
            frame.alpha_composite(tlayer)

        # 5. Floating warm gold pill visualizer
        vlayer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        vdraw = ImageDraw.Draw(vlayer)
        base_y = 1485
        count = 24
        # Subsample 32 bands smoothly into 24 rounded pills
        idx = np.linspace(0, NUM_BANDS - 1, count).astype(int)
        total_w = WIDTH - 220
        gap = 12
        pw = max(10, (total_w - gap * (count - 1)) // count)
        sx0 = (WIDTH - (count * pw + (count - 1) * gap)) // 2

        for i, bi in enumerate(idx):
            wave = 0.5 + 0.5 * math.sin(t * 2.4 + i * 0.45)
            mag = float(bands[bi]) * 0.8 + 0.2 * wave * energy
            h = max(12, int(mag * 130 + 10 * beat))
            x0 = sx0 + i * (pw + gap)
            x1 = x0 + pw
            vdraw.rounded_rectangle(
                (x0, base_y - h, x1, base_y),
                radius=pw // 2,
                fill=(255, 222, 160, 210),
            )

        # 6. Thin warm progress bar
        prog_y = 1585
        px0, px1 = 160, WIDTH - 160
        progress = max(0.0, min(1.0, t / max(0.01, duration)))
        vdraw.rounded_rectangle((px0, prog_y, px1, prog_y + 5), radius=3, fill=(255, 232, 190, 75))
        fx1 = int(px0 + (px1 - px0) * progress)
        if fx1 > px0:
            vdraw.rounded_rectangle((px0, prog_y, fx1, prog_y + 5), radius=3, fill=(255, 215, 138, 240))

        frame.alpha_composite(vlayer)
        return frame.convert("RGB")
