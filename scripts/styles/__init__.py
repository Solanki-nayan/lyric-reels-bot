from __future__ import annotations

from typing import Dict, Optional, Type

from .base import BaseStyle
from .golden_hour import GoldenHourStyle
from .midnight_neon import MidnightNeonStyle

STYLES: Dict[str, Type[BaseStyle]] = {
    MidnightNeonStyle.name: MidnightNeonStyle,
    GoldenHourStyle.name: GoldenHourStyle,
}


def select_style(
    mood: str,
    last_style: Optional[str] = None,
    forced: Optional[str] = None,
) -> BaseStyle:
    """Pick a visual style matching mood keywords while avoiding repeating last_style."""
    if forced and forced != "auto":
        if forced not in STYLES:
            available = ", ".join(sorted(STYLES.keys()))
            raise ValueError(f"Unknown style '{forced}'. Available: {available}")
        return STYLES[forced]()

    mood_tokens = [tok.strip().lower() for tok in mood.replace("/", ",").replace(" ", ",").split(",") if tok.strip()]

    candidates = []
    for name, cls in STYLES.items():
        score = sum(1 for tok in mood_tokens if tok in cls.moods)
        candidates.append((score, name, cls))

    # Prefer highest mood match, excluding last_style whenever alternatives exist
    non_repeat = [c for c in candidates if c[1] != last_style]
    pool = non_repeat if non_repeat else candidates
    pool.sort(key=lambda x: (-x[0], x[1]))
    chosen_cls = pool[0][2]
    return chosen_cls()
