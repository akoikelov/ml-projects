"""Вывод текста на кадр. cv2.putText не умеет кириллицу, поэтому для неё берём Pillow."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",  # macOS
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


@lru_cache(maxsize=8)
def _font(size: int):
    from PIL import ImageFont

    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return None


def put_text(frame: np.ndarray, text: str, org: tuple[int, int], size: int = 28,
             color: tuple[int, int, int] = (255, 255, 255)) -> None:
    """Рисует текст; org — левый верхний угол, color в BGR."""
    if text.isascii() or _font(size) is None:
        cv2.putText(frame, text, (org[0], org[1] + size), cv2.FONT_HERSHEY_SIMPLEX,
                    size / 32, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, (org[0], org[1] + size), cv2.FONT_HERSHEY_SIMPLEX,
                    size / 32, color, 2, cv2.LINE_AA)
        return
    from PIL import Image, ImageDraw

    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    rgb = (color[2], color[1], color[0])
    draw.text(org, text, font=_font(size), fill=rgb, stroke_width=2, stroke_fill=(0, 0, 0))
    frame[:] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
