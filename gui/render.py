"""Draws engraved systems (see engraving.py) with QPainter and the Bravura music font.

The caller sets up the painter so that one unit is one staff space and the origin is the left end of the
system's top staff line; see paint_system. Glyph outlines are cached as paths, so they stay sharp at any
zoom and can be filled in any colour.
"""
import os
from typing import Callable, Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontDatabase, QPainter, QPainterPath, QPen, QPolygonF, QTransform

from gui.engraving import BEAM, GLYPHS, System

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts')
_REFERENCE_PIXELS = 100.0          # glyph outlines are made at this font size: 4 staff spaces = 100 px


class MusicFont:
    """The Bravura glyphs as outlines in staff-space units, made once per glyph."""

    def __init__(self):
        font_id = QFontDatabase.addApplicationFont(os.path.join(FONT_DIR, 'Bravura.otf'))
        families = QFontDatabase.applicationFontFamilies(font_id) if font_id >= 0 else []
        if not families:
            raise RuntimeError(f'Could not load the Bravura music font from {FONT_DIR}.')
        self.font = QFont(families[0])
        self.font.setPixelSize(int(_REFERENCE_PIXELS))
        self.font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
        self._paths: dict[str, QPainterPath] = {}
        self._to_staff_spaces = QTransform.fromScale(4.0 / _REFERENCE_PIXELS, 4.0 / _REFERENCE_PIXELS)

    def path(self, name: str) -> QPainterPath:
        """Outline of a glyph with its origin at (0, 0); one unit is one staff space."""
        if name not in self._paths:
            path = QPainterPath()
            path.addText(0.0, 0.0, self.font, GLYPHS[name])
            self._paths[name] = self._to_staff_spaces.map(path)
        return self._paths[name]


ColorOf = Callable[[Optional[int]], QColor]


def tie_path(x1: float, x2: float, y: float, below: bool) -> QPainterPath:
    """A tie as a filled crescent: thin at the ends (0.1 sp), thicker in the middle (0.22 sp)."""
    length = max(x2 - x1, 0.5)
    height = min(0.45 + 0.06 * length, 1.1)
    sign = 1.0 if below else -1.0
    inset = min(length * 0.3, 1.2)
    path = QPainterPath(QPointF(x1, y))
    path.cubicTo(QPointF(x1 + inset, y + sign * height), QPointF(x2 - inset, y + sign * height), QPointF(x2, y))
    inner = height - 0.22
    path.cubicTo(QPointF(x2 - inset, y + sign * inner), QPointF(x1 + inset, y + sign * inner), QPointF(x1, y))
    path.closeSubpath()
    return path


def paint_system(painter: QPainter, system: System, font: MusicFont, color_of: ColorOf,
                 backgrounds: Optional[dict[int, QColor]] = None):
    """Draws one system. The painter must already be translated to the system's top-left staff point and
    scaled to staff spaces. color_of gives the colour of each note (None: clef, staff and barlines);
    backgrounds optionally gives a soft highlight drawn behind some notes."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    for token, color in (backgrounds or {}).items():
        box = system.boxes.get(token)
        if box is None:
            continue
        rect = QRectF(box.left - 0.35, min(box.top, -0.6) - 0.4, box.right - box.left - 0.2,
                      max(box.bottom, 4.6) - min(box.top, -0.6) + 0.8)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(color))
        painter.drawRoundedRect(rect, 0.6, 0.6)

    pen = QPen()
    pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    for line in system.lines:
        pen.setColor(color_of(line.token))
        pen.setWidthF(line.width)
        painter.setPen(pen)
        painter.drawLine(QPointF(line.x1, line.y1), QPointF(line.x2, line.y2))

    painter.setPen(Qt.PenStyle.NoPen)
    for beam in system.beams:
        painter.setBrush(color_of(beam.token))
        painter.drawPolygon(QPolygonF([QPointF(beam.x1, beam.y1), QPointF(beam.x2, beam.y2),
                                       QPointF(beam.x2, beam.y2 + BEAM), QPointF(beam.x1, beam.y1 + BEAM)]))
    for tie in system.ties:
        painter.setBrush(color_of(tie.token))
        painter.drawPath(tie_path(tie.x1, tie.x2, tie.y, tie.below))
    for glyph in system.glyphs:
        painter.setBrush(color_of(glyph.token))
        painter.drawPath(font.path(glyph.name).translated(glyph.x, glyph.y))
    painter.restore()


def paint_duration(painter: QPainter, font: MusicFont, ticks: int, rest: bool, rect: QRectF, color: QColor):
    """A note (or rest) value as a small picture, for buttons and menus: a single symbol when the length
    has one (a dotted quarter), otherwise tied symbols (a quarter tied to a 16th). Scaled to fit rect."""
    from gui.engraving import BOXES, DOT_GAP, split_value
    parts = split_value(ticks)
    items = []        # (glyph name, x, y) in sp, notehead baseline at y = 0
    stems = []        # (x, y1, y2)
    ties = []         # (x1, x2)
    x = 0.0
    for k, (_, base, dots) in enumerate(parts):
        if rest:
            name = ('restWhole', 'restHalf', 'restQuarter', 'rest8th', 'rest16th', 'rest32nd')[base]
            y = -1.0 if base == 0 else 0.0
        else:
            name = ('noteheadWhole', 'noteheadHalf')[base] if base < 2 else 'noteheadBlack'
            y = 0.0
        items.append((name, x, y))
        right = x + BOXES[name][2]
        if not rest and base >= 1:
            stem_x = right - 0.06
            end = -3.5 - (0.6 if base == 5 else 0.0)
            stems.append((stem_x, -0.168, end))
            if base >= 3:
                flag = ('flag8thUp', 'flag16thUp', 'flag32ndUp')[base - 3]
                items.append((flag, stem_x - 0.06, end))
        for d in range(dots):
            items.append(('augmentationDot', right + DOT_GAP + d * 0.7, -0.5 if rest else -0.0))
        right += dots * 0.7 + (1.15 if not rest and base >= 3 else 0.0)
        if not rest and k + 1 < len(parts):
            ties.append((x + BOXES[name][2] + 0.1, right + 0.5))
        x = right + 0.6
    width, top, bottom = x - 0.6, -4.4, 1.2 if not rest else 1.6
    scale = min(rect.width() / max(width, 1.0), rect.height() / (bottom - top))
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.translate(rect.center().x() - width * scale / 2, rect.center().y() - (top + bottom) / 2 * scale)
    painter.scale(scale, scale)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    for name, gx, gy in items:
        painter.drawPath(font.path(name).translated(gx, gy))
    pen = QPen(color)
    pen.setWidthF(0.13)
    pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    painter.setPen(pen)
    for stem_x, y1, y2 in stems:
        painter.drawLine(QPointF(stem_x, y1), QPointF(stem_x, y2))
    painter.setPen(Qt.PenStyle.NoPen)
    for x1, x2 in ties:
        painter.drawPath(tie_path(x1, x2, 0.55, True))
    painter.restore()
