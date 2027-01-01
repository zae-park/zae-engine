"""Line charts of text. Every character has 2 x 4 dots."""

import itertools
import math
from typing import Dict, List, Optional, Tuple

from rich.text import Text

_BITS = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))
_DIM, _GRID, _BEST = "bright_black", "bright_black dim", "bold yellow"
_LABEL = 10  # columns of the numbers on the left

Series = Tuple[str, Dict[int, float]]  # color, and values by epoch or step


def _label(value: float) -> str:
    return f"{value:.4g}"[:_LABEL].rjust(_LABEL)


def _dots(values: Dict[int, float], column, row, width: int, height: int) -> set:
    """Dots of a line through the values. A value that is not finite leaves a gap."""
    dots, last = set(), None
    for x, value in sorted(values.items()):
        if not math.isfinite(value):
            last = None
            continue
        x, y = column(x), row(value)
        x0, y0 = last or (x, y)
        before = y0
        for i in range(x0, x + 1):
            now = y if i == x else round(y0 + (y - y0) * (i - x0) / (x - x0))
            dots.update((i, j) for j in range(min(before, now), max(before, now) + 1))
            before = now
        last = x, y
    return dots


def _round_places(first: int, last: int, count: int) -> List[int]:
    """The first place, and about ``count`` multiples of 1, 2 or 5 times a power of ten."""
    distance = next(d * 10**p for p in itertools.count() for d in (1, 2, 5) if (last - first) <= count * d * 10**p)
    return sorted({first, *range(-(-first // distance) * distance, last + 1, distance)})


def draw(series: List[Series], width: int, height: int, best: Optional[int] = None, braille: bool = True) -> Text:
    """
    Draw lines with axes into the given number of columns and rows.

    Later series are on top. ``best`` marks the value of the last series at this position.
    """
    values = [v for _, line in series for v in line.values() if math.isfinite(v)]
    places = [x for _, line in series for x in line]
    columns, rows = width - _LABEL - 2, height - 2
    if not values or columns < 8 or rows < 2:
        return Text("Waiting for values" if not values else "", style=_DIM)
    low, high = min(values), max(values)
    margin = (high - low) * 0.04 or abs(high) * 0.05 or 1.0
    low, high, first, last = low - margin, high + margin, min(places), max(places)

    def column(x):
        return round((x - first) / max(1, last - first) * (columns * 2 - 1))

    def row(value):
        return round((high - value) / (high - low) * (rows * 4 - 1))

    steps = max(1, min(4, (rows - 1) // 3))
    ticks = {round(i * (rows - 1) / steps) for i in range(steps + 1)}
    cells = [
        [("·" if braille else ".", _GRID) if r in ticks else (" ", "") for _ in range(columns)] for r in range(rows)
    ]
    bits = [[0] * columns for _ in range(rows)]
    for color, line in series:
        for x, y in _dots(line, column, row, columns, rows):
            bits[y // 4][x // 2] |= _BITS[y % 4][x % 2]
            # A character has one color. Keep the dots of both lines, so that none is interrupted.
            cells[y // 4][x // 2] = chr(0x2800 + bits[y // 4][x // 2]) if braille else "*", color
    if best is not None:
        cells[row(series[-1][1][best]) // 4][column(best) // 2] = "★" if braille else "@", _BEST

    vertical, tick, corner, horizontal = "│┤└─" if braille else "|++-"
    text = Text(no_wrap=True)
    for r in range(rows):
        value = high - (high - low) * (r * 4 + 1.5) / (rows * 4 - 1)
        text.append(f"{_label(value)} {tick}" if r in ticks else " " * (_LABEL + 1) + vertical, _DIM)
        for character, style in cells[r]:
            text.append(character, style)
        text.append("\n")
    text.append(" " * (_LABEL + 1) + corner + horizontal * columns + "\n", _DIM)

    line = [" "] * columns
    count = max(1, min(last - first, columns // (len(str(last)) + 6), 8))
    free = 0
    for x in _round_places(first, last, count):
        label = str(x)
        start = min(columns - len(label), column(x) // 2)
        if start >= free:
            line[start : start + len(label)] = label
            free = start + len(label) + 1
    return text.append(" " * (_LABEL + 2) + "".join(line), _DIM)
