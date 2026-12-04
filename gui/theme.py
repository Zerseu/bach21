"""Colours, fonts and the Qt style sheet.

The look follows the source of the music: Bach's autograph of the works for solo violin ("Sei Solo à
Violino senza Basso accompagnato", 1720). The window is a walnut writing desk; the music is written in
brown iron-gall ink on laid paper; the notes you wrote are in Prussian blue, a pigment first made in
Berlin in Bach's lifetime, so they stand apart from the model's; gilt marks actions and whatever is
selected or playing. Text is set in EB Garamond, a revival of the type of the period, with a true
italic; the Fraktur of German title pages is kept for the wordmark.
"""
import os

from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QLinearGradient, QPainter, QPalette, QPen, QPixmap
from PySide6.QtWidgets import QApplication

from gui.render import FONT_DIR, MusicFont

# The style sheet below names these files as url("..."), with the quotes. The single-file program runs
# from a temporary folder inside the user's own folder, and a user name can have an accented letter or
# an apostrophe in it. Without the quotes Qt then rejects the style sheet, all of it.
ICON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'icons').replace(os.sep, '/')

# The desk (window chrome)
WALNUT = '#221a14'          # window background
WALNUT_RAISED = '#2b221b'   # sidebar, fields, buttons
WALNUT_LINE = '#463729'     # borders and rules
WALNUT_HOVER = '#382c22'
TEXT = '#efe5cf'            # text on walnut
TEXT_MUTED = '#ab9a80'
TEXT_DISABLED = '#6f6253'
GILT = '#c89c50'            # actions, selection, playback
GILT_LIGHT = '#ddb978'
GILT_DARK = '#8e6b33'

# The paper
PAPER = '#f4ebd8'           # laid paper
PAPER_SHADE = '#e8dcc2'     # note-value tiles, pressed paper
PAPER_LINE = '#d2c09e'      # borders drawn on paper
PAPER_MUTED = '#8b7860'     # quiet text on paper
GILT_WASH = '#eedcb0'       # gilt laid over paper: a chosen note value, a hovered key
INK = '#2a1d14'             # iron-gall ink: the model's notes, text on paper
STAFF = '#56443a'           # staff lines, clefs and barlines, a little lighter than the notes
SEED_INK = '#1c4471'        # Prussian blue: the notes of the seed phrase
ERROR = '#a3402a'           # madder red: a note the model does not know

# The keyboard
KEY_WHITE = '#f7f0e1'
KEY_BLACK = '#21180f'
KEY_DISABLED = '#cdbfa5'
KEY_BLACK_DISABLED = '#76695b'
KEY_EDGE = '#1a120c'
KEY_LABEL = '#806d56'

TITLE_FAMILY = 'UnifrakturMaguntia'
TEXT_FAMILY = 'EB Garamond'
HEADING_FAMILY = TEXT_FAMILY
UI_PIXELS = 16              # Garamond is small on its body: 16 px reads like 14 px of a sans-serif
SCROLLBAR = 10              # width of a scroll bar, in pixels (the style sheet below uses it)
PAPER_INSET = 6             # from a paper widget's left and right edge to the paper: room for its shadow


def load_fonts():
    """Registers the bundled fonts (the music font is loaded by render.MusicFont)."""
    for name in ('UnifrakturMaguntia-Book.ttf', 'EBGaramond.ttf', 'EBGaramond-Italic.ttf'):
        QFontDatabase.addApplicationFont(os.path.join(FONT_DIR, name))


def _with_figures(font: QFont, lining: bool) -> QFont:
    """Lining figures (all as tall as capitals) suit numbers in fields and tables; Garamond's default
    old-style figures suit running text and titles."""
    if hasattr(QFont, 'setFeature'):
        font.setFeature(QFont.Tag('lnum' if lining else 'onum'), 1)
    return font


def ui_font(pixels: int = UI_PIXELS, italic: bool = False, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    font = QFont(TEXT_FAMILY)
    font.setPixelSize(pixels)
    font.setItalic(italic)
    font.setWeight(weight)
    return _with_figures(font, lining=True)


def heading_font(pixels: int = 19, italic: bool = False, weight: QFont.Weight = QFont.Weight.Medium) -> QFont:
    font = QFont(HEADING_FAMILY)
    font.setPixelSize(pixels)
    font.setItalic(italic)
    font.setWeight(weight)
    return _with_figures(font, lining=False)


def title_font(pixels: int = 34) -> QFont:
    font = QFont(TITLE_FAMILY)
    font.setPixelSize(pixels)
    return font


def color(name: str, alpha: int = 255) -> QColor:
    result = QColor(name)
    result.setAlpha(alpha)
    return result


CHAIN_SPACING = 92          # pixels between the chain lines of laid paper
EDGE_TONE = 34              # pixels over which the paper's edges darken


def paint_paper(painter: QPainter, rect: QRectF, shadow: bool = True, exposed: Optional[QRectF] = None):
    """A sheet of laid paper lying on the desk: a soft shadow, the paper tone, the faint vertical chain
    lines that the wires of a paper mould leave, and edges a shade darker than the middle.

    exposed is the part that needs painting, if only a part does. The composition's paper is many
    screens long, and filling all of it for every small update is slow; with exposed, only a slice of
    the paper around that part is drawn, which looks the same there.
    """
    painter.save()
    top_edge = bottom_edge = True       # whether the slice that is drawn includes the paper's real ends
    if exposed is not None:
        reach = 2.0 * EDGE_TONE         # beyond the exposed part; more than the shadow and the toning reach
        rect = QRectF(rect)
        if exposed.top() - reach > rect.top():
            rect.setTop(exposed.top() - reach)
            top_edge = False
        if exposed.bottom() + reach < rect.bottom():
            rect.setBottom(exposed.bottom() + reach)
            bottom_edge = False
        painter.setClipRect(exposed, Qt.ClipOperation.IntersectClip)
    painter.setPen(Qt.PenStyle.NoPen)
    if shadow:
        for spread, alpha in ((14, 14), (8, 24), (3, 44)):
            painter.setBrush(QColor(12, 7, 3, alpha))
            painter.drawRoundedRect(rect.adjusted(-spread / 2, -spread / 4, spread / 2, spread), 2 + spread, 2 + spread)
    painter.setBrush(QColor(PAPER))
    painter.drawRoundedRect(rect, 1.5, 1.5)
    painter.setClipRect(rect, Qt.ClipOperation.IntersectClip)
    painter.setPen(QPen(color(INK, 10), 1.0))
    x = rect.left() + CHAIN_SPACING / 2
    while x < rect.right():
        painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
        x += CHAIN_SPACING
    painter.setPen(Qt.PenStyle.NoPen)
    tone = QColor('#a88b5e')
    edges = [(rect.topLeft(), rect.topLeft() + QPointF(EDGE_TONE, 0)),
             (rect.topRight(), rect.topRight() - QPointF(EDGE_TONE, 0))]
    if top_edge:
        edges.append((rect.topLeft(), rect.topLeft() + QPointF(0, EDGE_TONE)))
    if bottom_edge:
        edges.append((rect.bottomLeft(), rect.bottomLeft() - QPointF(0, EDGE_TONE)))
    for start, end in edges:
        gradient = QLinearGradient(start, end)
        tone.setAlpha(34)
        gradient.setColorAt(0, tone)
        tone.setAlpha(0)
        gradient.setColorAt(1, tone)
        painter.setBrush(gradient)
        painter.drawRect(rect)
    painter.restore()


def paint_ornament(painter: QPainter, center: QPointF, half_width: float, ink: QColor):
    """An engraved rule with a lozenge in the middle, as under the title of an old edition."""
    painter.save()
    gap = 9.0
    painter.setPen(QPen(ink, 0.9))
    painter.drawLine(QPointF(center.x() - half_width, center.y()), QPointF(center.x() - gap, center.y()))
    painter.drawLine(QPointF(center.x() + gap, center.y()), QPointF(center.x() + half_width, center.y()))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(ink)
    size = 4.2
    painter.drawPolygon([QPointF(center.x() - size, center.y()), QPointF(center.x(), center.y() - size),
                         QPointF(center.x() + size, center.y()), QPointF(center.x(), center.y() + size)])
    for side in (-1, 1):                            # a dot at each end of the rule
        painter.drawEllipse(QPointF(center.x() + side * (half_width + 4), center.y()), 1.4, 1.4)
    painter.restore()


def app_icon(font: MusicFont) -> QIcon:
    """The program's icon, for the title bar and the taskbar: a treble clef in gilt on a walnut tile."""
    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(WALNUT_RAISED))
        painter.drawRoundedRect(0, 0, size, size, size * 0.2, size * 0.2)
        scale = size / 8.6                    # the clef is about 7 staff spaces high
        painter.translate(size / 2 - 1.34 * scale, size / 2 + 0.85 * scale)
        painter.scale(scale, scale)
        painter.setBrush(QColor(GILT))
        painter.drawPath(font.path('gClef'))
        painter.end()
        icon.addPixmap(pixmap)
    return icon


def palette() -> QPalette:
    """The application palette, so that standard widgets (menus, dialogs) match the style sheet."""
    p = QPalette()
    for role, value in (
            (QPalette.ColorRole.Window, WALNUT), (QPalette.ColorRole.WindowText, TEXT),
            (QPalette.ColorRole.Base, WALNUT_RAISED), (QPalette.ColorRole.AlternateBase, WALNUT_HOVER),
            (QPalette.ColorRole.Text, TEXT), (QPalette.ColorRole.Button, WALNUT_RAISED),
            (QPalette.ColorRole.ButtonText, TEXT), (QPalette.ColorRole.Highlight, GILT),
            (QPalette.ColorRole.HighlightedText, INK), (QPalette.ColorRole.ToolTipBase, PAPER),
            (QPalette.ColorRole.ToolTipText, INK), (QPalette.ColorRole.PlaceholderText, TEXT_MUTED),
            (QPalette.ColorRole.Link, GILT_LIGHT)):
        p.setColor(role, QColor(value))
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        p.setColor(QPalette.ColorGroup.Disabled, role, QColor(TEXT_DISABLED))
    return p


def apply(app: QApplication):
    """Gives the application its style, palette, fonts and style sheet."""
    app.setStyle('Fusion')
    app.setPalette(palette())
    load_fonts()
    app.setFont(ui_font())
    app.setStyleSheet(STYLE_SHEET)


STYLE_SHEET = f"""
QMainWindow, QWidget#central {{ background: {WALNUT}; }}
QWidget {{ color: {TEXT}; }}
QToolTip {{ background: {PAPER}; color: {INK}; border: 1px solid {PAPER_LINE}; padding: 5px 8px; }}

QFrame#header {{ background: {WALNUT}; border-bottom: 1px solid {WALNUT_LINE}; }}
QFrame#sidebar {{ background: {WALNUT_RAISED}; border-right: 1px solid {WALNUT_LINE}; }}
QFrame#rule {{ background: {WALNUT_LINE}; max-height: 1px; min-height: 1px; border: none; }}
QLabel#muted, QLabel.muted {{ color: {TEXT_MUTED}; }}
QLabel#caption {{ color: {TEXT_MUTED}; font-style: italic; }}
QLabel#fact {{ color: {TEXT_MUTED}; }}
QLabel#factValue {{ color: {TEXT}; }}
QLabel#hint {{ color: {TEXT_MUTED}; padding: 2px 2px; font-style: italic; }}
QLabel#hint[error="true"] {{ color: #e6a48f; font-style: normal; }}

QComboBox, QSpinBox {{
    background: {WALNUT}; border: 1px solid {WALNUT_LINE}; border-radius: 3px;
    padding: 3px 8px; min-height: 22px; selection-background-color: {GILT}; selection-color: {INK};
}}
QComboBox:hover, QSpinBox:hover {{ border-color: {GILT_DARK}; }}
QComboBox:focus, QSpinBox:focus {{ border-color: {GILT}; }}
QComboBox:disabled, QSpinBox:disabled {{ color: {TEXT_DISABLED}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{ image: url("{ICON_DIR}/down.svg"); width: 10px; height: 6px; }}
QSpinBox {{ padding-right: 22px; }}
QSpinBox::up-button, QSpinBox::down-button {{ subcontrol-origin: border; width: 20px; border: none;
    background: transparent; }}
QSpinBox::up-button {{ subcontrol-position: top right; }}
QSpinBox::down-button {{ subcontrol-position: bottom right; }}
QSpinBox::up-button:hover, QSpinBox::down-button:hover {{ background: {WALNUT_HOVER}; }}
QSpinBox::up-arrow {{ image: url("{ICON_DIR}/up.svg"); width: 10px; height: 6px; }}
QSpinBox::down-arrow {{ image: url("{ICON_DIR}/down.svg"); width: 10px; height: 6px; }}
QComboBox QAbstractItemView {{ background: {WALNUT_RAISED}; border: 1px solid {WALNUT_LINE}; outline: none;
    selection-background-color: {GILT}; selection-color: {INK}; padding: 4px; }}

QPushButton, QToolButton {{
    background: transparent; border: 1px solid {WALNUT_LINE}; border-radius: 3px; padding: 5px 12px;
}}
QPushButton:hover, QToolButton:hover {{ background: {WALNUT_HOVER}; border-color: {GILT_DARK}; color: {GILT_LIGHT}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {WALNUT}; }}
QPushButton:focus, QToolButton:focus {{ border-color: {GILT}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {TEXT_DISABLED}; border-color: #352a21; }}
QToolButton:checked {{ background: {GILT}; border-color: {GILT_LIGHT}; color: {INK}; }}
QToolButton#duration {{ background: {PAPER}; border: 1px solid {PAPER_LINE}; border-radius: 3px; padding: 2px;
    color: {INK}; }}
QToolButton#duration:hover {{ background: #f8f1e2; border-color: {GILT}; color: {INK}; }}
QToolButton#duration:checked {{ background: {GILT_WASH}; border: 2px solid {GILT_DARK}; color: {INK}; }}
QToolButton#duration:disabled {{ background: #b9ab92; border-color: #a6987f; }}
QToolButton::menu-indicator {{ image: none; width: 0; }}

QPushButton#primary {{
    background: {GILT}; color: {INK}; border: 1px solid {GILT_LIGHT}; border-radius: 3px;
    padding: 7px 14px; letter-spacing: 1px;
}}
QPushButton#primary:hover {{ background: {GILT_LIGHT}; color: {INK}; }}
QPushButton#primary:pressed {{ background: {GILT_DARK}; }}
QPushButton#primary:disabled {{ background: {WALNUT_HOVER}; color: {TEXT_DISABLED}; border-color: {WALNUT_LINE}; }}
QPushButton#primary[stopping="true"] {{ background: transparent; color: {GILT_LIGHT}; border-color: {GILT}; }}
QPushButton#link {{ background: transparent; border: none; color: {GILT_LIGHT}; padding: 1px 0; text-align: left; }}
QPushButton#link:hover {{ color: {TEXT}; text-decoration: underline; background: transparent; }}
QPushButton#link:disabled {{ color: {TEXT_DISABLED}; }}

QCheckBox {{ spacing: 9px; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border: 1px solid {WALNUT_LINE}; border-radius: 2px;
    background: {WALNUT}; }}
QCheckBox::indicator:hover {{ border-color: {GILT_DARK}; }}
QCheckBox::indicator:checked {{ background: {GILT}; border-color: {GILT_LIGHT}; image: url("{ICON_DIR}/check.svg"); }}

QSlider::groove:horizontal {{ height: 2px; background: {WALNUT_LINE}; }}
QSlider::sub-page:horizontal {{ background: {GILT_DARK}; }}
QSlider::handle:horizontal {{ background: {GILT}; border: 2px solid {WALNUT_RAISED}; width: 12px; height: 12px;
    margin: -7px 0; border-radius: 8px; }}
QSlider::handle:horizontal:hover {{ background: {GILT_LIGHT}; }}

QProgressBar {{ background: {WALNUT_LINE}; border: none; height: 2px; max-height: 2px; }}
QProgressBar::chunk {{ background: {GILT}; }}

QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: {SCROLLBAR}px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {WALNUT_LINE}; border-radius: 3px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {GILT_DARK}; }}
QScrollBar:horizontal {{ background: transparent; height: {SCROLLBAR}px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {WALNUT_LINE}; border-radius: 3px; min-width: 30px; }}
QScrollBar::handle:horizontal:hover {{ background: {GILT_DARK}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}

QStatusBar {{ background: {WALNUT}; color: {TEXT_MUTED}; border-top: 1px solid {WALNUT_LINE}; font-style: italic; }}
QStatusBar QLabel {{ color: {TEXT_MUTED}; }}
QMenu {{ background: {WALNUT_RAISED}; border: 1px solid {WALNUT_LINE}; padding: 4px; }}
QMenu::item {{ padding: 5px 18px 5px 10px; border-radius: 2px; }}
QMenu::item:selected {{ background: {GILT}; color: {INK}; }}
QMenu::item:disabled {{ color: {TEXT_DISABLED}; }}
QMenu::separator {{ height: 1px; background: {WALNUT_LINE}; margin: 4px 6px; }}
QMessageBox {{ background: {WALNUT_RAISED}; }}
"""
