from __future__ import annotations

import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

WIDTH = 1080
HEIGHT = 1920
FPS = 30
SAMPLE_RATE = 22050
NUM_BANDS = 32


@dataclass
class LyricCue:
    start: float
    end: float
    text: str


@dataclass
class LyricState:
    active: Optional[LyricCue]
    previous: Optional[LyricCue]
    next_cue: Optional[LyricCue]
    progress: float      # 0..1 within active cue
    fade: float          # 0..1 smooth fade-in and fade-out envelope


def ensure_raqm() -> None:
    """Ensure Pillow has complex text shaping (HarfBuzz/FriBidi) for Devanagari & Gurmukhi."""
    if not features.check("raqm"):
        raise RuntimeError(
            "Pillow does not have libraqm/HarfBuzz shaping enabled. "
            "Devanagari and Gurmukhi scripts will render broken conjuncts without it. "
            "Install libfribidi0, libharfbuzz0b, and libraqm0 on Ubuntu."
        )


def detect_script(text: str) -> str:
    """Return 'hi' for Devanagari, 'pa' for Gurmukhi, or 'en' for Latin/other."""
    devanagari = sum(1 for ch in text if "\u0900" <= ch <= "\u097F")
    gurmukhi = sum(1 for ch in text if "\u0A00" <= ch <= "\u0A7F")
    if gurmukhi > devanagari and gurmukhi > 0:
        return "pa"
    if devanagari > 0:
        return "hi"
    return "en"


def _fc_match(pattern: str) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["fc-match", "-f", "%{file}\n", pattern],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out and Path(out).is_file():
            return out
    except (FileNotFoundError, subprocess.SubprocessError):
        pass
    return None


_FONT_CACHE: Dict[Tuple[str, str], str] = {}


def find_font_path(script: str, style_family: str = "sans_bold") -> str:
    """Locate a font file supporting Devanagari, Gurmukhi, or Latin via fontconfig."""
    key = (script, style_family)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]

    candidates = {
        ("hi", "sans_bold"): [
            "Noto Sans Devanagari:style=Bold",
            "Noto Sans Devanagari",
            ":lang=hi:weight=bold",
            ":lang=hi",
        ],
        ("hi", "serif_bold"): [
            "Noto Serif Devanagari:style=Bold",
            "Noto Serif Devanagari",
            "Noto Sans Devanagari:style=Bold",
            ":lang=hi:weight=bold",
            ":lang=hi",
        ],
        ("hi", "regular"): [
            "Noto Sans Devanagari:style=Regular",
            "Noto Sans Devanagari",
            ":lang=hi",
        ],
        ("pa", "sans_bold"): [
            "Noto Sans Gurmukhi:style=Bold",
            "Noto Sans Gurmukhi",
            ":lang=pa:weight=bold",
            ":lang=pa",
        ],
        ("pa", "serif_bold"): [
            "Noto Serif Gurmukhi:style=Bold",
            "Noto Serif Gurmukhi",
            "Noto Sans Gurmukhi:style=Bold",
            ":lang=pa:weight=bold",
            ":lang=pa",
        ],
        ("pa", "regular"): [
            "Noto Sans Gurmukhi:style=Regular",
            "Noto Sans Gurmukhi",
            ":lang=pa",
        ],
        ("en", "sans_bold"): [
            "Noto Sans:style=Bold",
            "DejaVu Sans:style=Bold",
            "sans-serif:weight=bold",
        ],
        ("en", "serif_bold"): [
            "Noto Serif:style=Bold",
            "DejaVu Serif:style=Bold",
            "serif:weight=bold",
        ],
        ("en", "regular"): [
            "Noto Sans:style=Regular",
            "DejaVu Sans",
            "sans-serif",
        ],
    }

    for pattern in candidates.get(key, candidates[("en", "regular")]):
        path = _fc_match(pattern)
        if path:
            _FONT_CACHE[key] = path
            return path

    raise FileNotFoundError(f"Could not find a suitable font for script='{script}', family='{style_family}'.")


def load_font(script: str, size: int, style_family: str = "sans_bold") -> ImageFont.FreeTypeFont:
    path = find_font_path(script, style_family)
    return ImageFont.truetype(path, size=size, layout_engine=ImageFont.Layout.RAQM)


def parse_srt(srt_path: Path) -> List[LyricCue]:
    """Parse an SRT subtitle file into sorted LyricCue objects."""
    raw = srt_path.read_text(encoding="utf-8-sig")
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n{2,}", raw.strip())
    ts_re = re.compile(
        r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
    )

    def to_sec(h: str, m: str, s: str, ms: str) -> float:
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0

    cues: List[LyricCue] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        ts_idx = next((i for i, ln in enumerate(lines) if ts_re.search(ln)), None)
        if ts_idx is None:
            continue
        match = ts_re.search(lines[ts_idx])
        if not match:
            continue
        start = to_sec(*match.groups()[:4])
        end = to_sec(*match.groups()[4:])
        text_lines = lines[ts_idx + 1 :]
        text = "\n".join(re.sub(r"<[^>]+>", "", ln).strip() for ln in text_lines if ln.strip())
        if text and end > start:
            cues.append(LyricCue(start=start, end=end, text=text))

    cues.sort(key=lambda c: c.start)
    return cues


def parse_info(info_path: Path) -> Dict[str, str]:
    """Parse key: value metadata from info.txt."""
    info = {
        "title": "Untitled",
        "artist": "Unknown Artist",
        "language": "hindi",
        "mood": "romantic",
    }
    if not info_path.is_file():
        return info
    for raw_line in info_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip().lower()
        value = value.strip()
        if value:
            info[key] = value
    return info


def get_lyric_state(t: float, cues: List[LyricCue], fade_dur: float = 0.28) -> LyricState:
    active: Optional[LyricCue] = None
    previous: Optional[LyricCue] = None
    next_cue: Optional[LyricCue] = None

    for i, cue in enumerate(cues):
        if cue.start <= t <= cue.end:
            active = cue
            if i > 0:
                previous = cues[i - 1]
            if i + 1 < len(cues):
                next_cue = cues[i + 1]
            break
        if cue.end < t:
            previous = cue
        elif cue.start > t and next_cue is None:
            next_cue = cue

    if active is None:
        return LyricState(active=None, previous=previous, next_cue=next_cue, progress=0.0, fade=0.0)

    dur = max(0.05, active.end - active.start)
    elapsed = t - active.start
    remaining = active.end - t
    eff_fade = min(fade_dur, dur * 0.35)
    fade_in = min(1.0, elapsed / eff_fade) if eff_fade > 0 else 1.0
    fade_out = min(1.0, remaining / eff_fade) if eff_fade > 0 else 1.0
    fade = max(0.0, min(fade_in, fade_out))
    # Ease-out cubic for smooth entry
    fade = 1.0 - (1.0 - fade) ** 2
    return LyricState(
        active=active,
        previous=previous,
        next_cue=next_cue,
        progress=max(0.0, min(1.0, elapsed / dur)),
        fade=fade,
    )


def wrap_text_lines(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> List[str]:
    """Wrap multi-line text while preserving explicit newlines and Indic shaping."""
    out: List[str] = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        if not words:
            continue
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            if draw.textlength(candidate, font=font) <= max_width:
                current = candidate
            else:
                out.append(current)
                current = word
        out.append(current)
    return out


class AudioFeatures:
    """Per-frame audio energy, bass, beat pulses, and FFT spectrum bands via FFmpeg + NumPy."""

    def __init__(self, duration: float, energy: np.ndarray, bass: np.ndarray, beat: np.ndarray, bands: np.ndarray):
        self.duration = duration
        self.energy = energy
        self.bass = bass
        self.beat = beat
        self.bands = bands

    @property
    def num_frames(self) -> int:
        return len(self.energy)

    @classmethod
    def from_audio(cls, audio_path: Path, fps: int = FPS, max_duration: Optional[float] = None) -> "AudioFeatures":
        cmd = ["ffmpeg", "-v", "error", "-i", str(audio_path)]
        if max_duration and max_duration > 0:
            cmd += ["-t", f"{max_duration:.3f}"]
        cmd += ["-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"]

        pcm = subprocess.check_output(cmd)
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if len(samples) == 0:
            raise ValueError(f"Decoded audio is empty: {audio_path}")

        duration = len(samples) / SAMPLE_RATE
        total_frames = max(1, int(math.ceil(duration * fps)))
        hop = SAMPLE_RATE / fps
        win_size = 2048
        window = np.hanning(win_size).astype(np.float32)
        freqs = np.fft.rfftfreq(win_size, d=1.0 / SAMPLE_RATE)

        # Log-spaced band edges between 45 Hz and 8000 Hz
        edges = np.geomspace(45.0, 8000.0, NUM_BANDS + 1)
        band_slices = []
        for i in range(NUM_BANDS):
            mask = np.where((freqs >= edges[i]) & (freqs < edges[i + 1]))[0]
            if len(mask) == 0:
                idx = int(np.argmin(np.abs(freqs - edges[i])))
                mask = np.array([idx])
            band_slices.append(mask)

        bass_mask = (freqs >= 40.0) & (freqs <= 180.0)

        energy = np.zeros(total_frames, dtype=np.float32)
        bass = np.zeros(total_frames, dtype=np.float32)
        bands = np.zeros((total_frames, NUM_BANDS), dtype=np.float32)

        padded = np.pad(samples, (win_size // 2, win_size // 2), mode="constant")
        for f in range(total_frames):
            center = int(round(f * hop)) + win_size // 2
            chunk = padded[center - win_size // 2 : center + win_size // 2]
            if len(chunk) < win_size:
                chunk = np.pad(chunk, (0, win_size - len(chunk)))
            energy[f] = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))
            spec = np.abs(np.fft.rfft(chunk * window))
            bass[f] = float(np.mean(spec[bass_mask]))
            for b, idx in enumerate(band_slices):
                bands[f, b] = float(np.mean(spec[idx]))

        def norm95(arr: np.ndarray) -> np.ndarray:
            ref = float(np.percentile(arr, 97)) if len(arr) else 1.0
            if ref <= 1e-6:
                return np.zeros_like(arr)
            return np.clip(arr / ref, 0.0, 1.0)

        energy = norm95(energy)
        bass = norm95(bass)
        for b in range(NUM_BANDS):
            bands[:, b] = norm95(bands[:, b])

        # Smooth energy & spectrum for pleasing motion (fast attack, gentle decay)
        for f in range(1, total_frames):
            energy[f] = max(energy[f], energy[f - 1] * 0.80)
            bass[f] = max(bass[f], bass[f - 1] * 0.78)
            bands[f] = np.maximum(bands[f], bands[f - 1] * 0.72)

        # Beat pulse detection from bass spikes relative to rolling mean
        beat = np.zeros(total_frames, dtype=np.float32)
        win = max(6, int(fps * 0.45))
        cooldown = 0
        for f in range(total_frames):
            lo = max(0, f - win)
            local_mean = float(np.mean(bass[lo : f + 1]))
            if cooldown == 0 and bass[f] > max(0.32, local_mean * 1.38):
                beat[f] = min(1.0, (bass[f] - local_mean) * 2.2)
                cooldown = max(4, int(fps * 0.22))
            elif cooldown > 0:
                cooldown -= 1
            if f > 0:
                beat[f] = max(beat[f], beat[f - 1] * 0.82)

        return cls(duration=duration, energy=energy, bass=bass, beat=beat, bands=bands)


class BaseStyle:
    name: str = "base"
    moods: Tuple[str, ...] = ()
    description: str = ""

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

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
        raise NotImplementedError
