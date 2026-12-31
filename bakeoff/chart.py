"""The report's one chart, a static SVG: tokens per word against vocabulary size.

Colours are the first three slots of a palette validated for colour-blind separation when every
pair of hues can sit side by side (a scatter); the fourth group is neutral gray. Each group also
has its own marker shape, so no reading depends on colour alone. Every point carries a <title>,
shown on hover when the SVG is opened on its own.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from xml.sax.saxutils import escape

SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"

GROUP_STYLE = {  # group -> (colour, shape)
    "ro-native": ("#257de0", "circle"),
    "european": ("#f47230", "square"),
    "multilingual": ("#00b894", "triangle"),
    "reference": ("#666666", "diamond"),
}
TICKS = (256, 1024, 8192, 32_768, 50_000, 64_000, 96_000, 128_000, 200_000, 256_000)


@dataclass(frozen=True)
class Point:
    name: str
    group: str
    x: float  # vocabulary size
    y: float  # tokens per word
    label: str | None = None  # drawn next to the point if set
    hollow: bool = False  # an open marker: the tokenizer loses text


def _k(v: float) -> str:
    """32768 -> 32K, 96000 -> 96K, 256 -> 256."""
    if v < 1000:
        return f"{v:g}"
    return f"{v // 1024}K" if v % 1024 == 0 and v % 1000 else f"{v / 1000:g}K"


def _marker(shape: str, x: float, y: float, colour: str, hollow: bool) -> str:
    fill, stroke = (SURFACE, colour) if hollow else (colour, SURFACE)
    common = f'fill="{fill}" stroke="{stroke}" stroke-width="2"'
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" {common}/>'
    if shape == "square":
        return f'<rect x="{x - 4.5:.1f}" y="{y - 4.5:.1f}" width="9" height="9" rx="1.5" {common}/>'
    if shape == "triangle":
        pts = f"{x:.1f},{y - 6:.1f} {x + 5.5:.1f},{y + 4:.1f} {x - 5.5:.1f},{y + 4:.1f}"
        return f'<polygon points="{pts}" {common} stroke-linejoin="round"/>'
    pts = f"{x:.1f},{y - 6:.1f} {x + 6:.1f},{y:.1f} {x:.1f},{y + 6:.1f} {x - 6:.1f},{y:.1f}"
    return f'<polygon points="{pts}" {common} stroke-linejoin="round"/>'


def _text_width(s: str, size: float = 11) -> float:
    return len(s) * size * 0.56


def _overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def scatter(
    points: Sequence[Point],
    title: str,
    subtitle: str,
    x_title: str = "Vocabulary size (log scale)",
    y_title: str = "Tokens per word",
    width: int = 820,
    height: int = 520,
) -> str:
    lines = subtitle.split("\n")  # one subtitle line per \n
    extra = 16 * (len(lines) - 1)
    height += extra
    left, right, top, bottom = 64, 28, 92 + extra, 58
    pw, ph = width - left - right, height - top - bottom
    xs = [p.x for p in points]
    ys = [p.y for p in points]
    x0, x1 = math.log(min(xs) / 1.12), math.log(max(xs) * 1.12)
    step = 0.2 if max(ys) - min(ys) > 0.6 else 0.1
    y0 = math.floor(min(ys) / step - 0.25) * step
    y1 = math.ceil(max(ys) / step + 0.25) * step

    def sx(v: float) -> float:
        return left + (math.log(v) - x0) / (x1 - x0) * pw

    def sy(v: float) -> float:
        return top + (y1 - v) / (y1 - y0) * ph

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="{FONT}" role="img" aria-label="{escape(title)}">',
        f"<title>{escape(title)}</title>",
        f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
        f'<text x="{left}" y="26" font-size="15" font-weight="600" fill="{INK}">{escape(title)}</text>',
    ]
    out += [
        f'<text x="{left}" y="{46 + 16 * i}" font-size="12" fill="{INK_2}">{escape(t)}</text>'
        for i, t in enumerate(lines)
    ]
    # Legend: one row, groups in a fixed order.
    lx = left
    present = [g for g in GROUP_STYLE if any(p.group == g for p in points)]
    for g in present:
        colour, shape = GROUP_STYLE[g]
        out.append(_marker(shape, lx + 6, 70 + extra, colour, False))
        out.append(f'<text x="{lx + 16}" y="{74 + extra}" font-size="12" fill="{INK_2}">{escape(g)}</text>')
        lx += 16 + _text_width(g, 12) + 22
    if any(p.hollow for p in points):
        out.append(_marker("circle", lx + 6, 70 + extra, INK_2, True))
        out.append(f'<text x="{lx + 16}" y="{74 + extra}" font-size="12" fill="{INK_2}">open marker: loses text</text>')

    # Grid and axes.
    v = y0
    while v <= y1 + 1e-9:
        y = sy(v)
        out.append(f'<line x1="{left}" x2="{left + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" font-size="11" fill="{INK_2}" text-anchor="end">{v:.1f}</text>'
        )
        v += step
    for t in TICKS:
        if not x0 <= math.log(t) <= x1:
            continue
        x = sx(t)
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{top + ph}" stroke="{GRID}" stroke-width="1"/>')
        out.append(
            f'<text x="{x:.1f}" y="{top + ph + 18}" font-size="11" fill="{INK_2}" text-anchor="middle">{_k(t)}</text>'
        )
    out.append(f'<line x1="{left}" x2="{left + pw}" y1="{top + ph}" y2="{top + ph}" stroke="{AXIS}" stroke-width="1"/>')
    out.append(
        f'<text x="{left + pw / 2}" y="{height - 14}" font-size="12" fill="{INK_2}" '
        f'text-anchor="middle">{escape(x_title)}</text>'
    )
    out.append(
        f'<text transform="translate(18 {top + ph / 2}) rotate(-90)" font-size="12" fill="{INK_2}" '
        f'text-anchor="middle">{escape(y_title)}</text>'
    )

    # Points, then labels placed where they collide with nothing drawn so far.
    placed = [(sx(p.x) - 6, sy(p.y) - 6, sx(p.x) + 6, sy(p.y) + 6) for p in points]
    labels = []
    for p in sorted(points, key=lambda p: (p.label is not None, p.y, p.name)):  # labelled ones on top
        colour, shape = GROUP_STYLE.get(p.group, (INK_2, "circle"))
        out.append(
            f"<g>{_marker(shape, sx(p.x), sy(p.y), colour, p.hollow)}"
            f"<title>{escape(p.name)}: {p.x:,.0f} tokens, {p.y:.3f} tokens per word</title></g>"
        )
    for p in sorted((p for p in points if p.label), key=lambda p: (p.y, p.name)):
        px, py = sx(p.x), sy(p.y)
        w = _text_width(p.label)
        spot = None
        for dy in (0, -13, 13, -26, 26, -39, 39, -52, 52):
            for side in (1, -1):
                x = px + 10 if side == 1 else px - 10 - w
                box = (x - 2, py + dy - 9, x + w + 2, py + dy + 4)
                if box[0] < left or box[2] > left + pw or box[1] < top or box[3] > top + ph:
                    continue
                if not any(_overlaps(box, b) for b in placed):
                    spot = (x, py + dy, side)
                    break
            if spot:
                break
        if spot is None:
            continue
        x, y, side = spot
        placed.append((x - 2, y - 9, x + _text_width(p.label) + 2, y + 4))
        if abs(y - py) > 1:
            ex = x - 2 if side == 1 else x + w + 2
            labels.append(
                f'<line x1="{px + 6 * side:.1f}" y1="{py:.1f}" x2="{ex:.1f}" y2="{y - 3:.1f}" '
                f'stroke="{AXIS}" stroke-width="1"/>'
            )
        labels.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="11" fill="{INK}">{escape(p.label)}</text>')
    out += labels
    out.append("</svg>")
    return "\n".join(out) + "\n"
