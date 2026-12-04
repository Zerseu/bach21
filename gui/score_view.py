"""The composition, engraved on a long sheet of laid paper, with a title in the manner of Bach's own: the
seed phrase in Prussian blue, the model's notes in iron-gall ink.

It fills in live while the model writes, follows the playback with a highlight, and lets you click a note
to start playback there (double-click plays at once).
"""
from typing import Optional

from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter
from PySide6.QtWidgets import QScrollArea, QWidget

from gui import theme
from gui.engraving import Clef, Layout, extend_layout, layout, layout_page
from gui.render import MusicFont, paint_system
from gui.vocab import Note

PAPER_SIDE = theme.PAPER_INSET   # between the widget's side edges and the paper, in pixels, as for the seed paper
PAPER_TOP = 8          # above the paper
PAPER_BOTTOM = 20      # below it: room for its shadow and a little desk
INNER_MARGIN = 56      # between the paper edge and the music
HEADER = 176           # room for the title above the music
LIVE_INTERVAL = 120    # milliseconds between two updates of the paper while the model is writing (see add_live)

# Tempo words for the quarter notes per minute below each limit, after the usual metronome ranges.
TEMPO_WORDS = ((60, 'Largo'), (66, 'Larghetto'), (76, 'Adagio'), (108, 'Andante'), (120, 'Moderato'),
               (156, 'Allegro'), (176, 'Vivace'), (200, 'Presto'), (10 ** 6, 'Prestissimo'))


def tempo_word(quarter_notes_per_minute: int) -> str:
    """'Andante' for 96, and so on."""
    return next(word for limit, word in TEMPO_WORDS if quarter_notes_per_minute < limit)


class ScorePage(QWidget):
    noteClicked = Signal(int)
    noteDoubleClicked = Signal(int)

    def __init__(self, font: MusicFont, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.font_ = font
        self.notes: list[Note] = []
        self.seed_length = 0
        self.title = ''
        self.subtitle = ''
        self.credit = ''
        self.tempo = 96
        self.clef: Optional[Clef] = None   # None: chosen from the notes
        self.playing: Optional[int] = None
        self.selected: Optional[int] = None
        self.live = False              # notes are still arriving: no final barline yet
        self.sp = 7.5                  # pixels per staff space (the zoom)
        self.empty_text = ('Your composition appears here.\n'
                           'Write a seed phrase above, or keep the one there, and press Compose.')
        self._layout: Optional[Layout] = None
        self._width_used = 0
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        # Painting is Python code and so competes with the composing thread. When the paper grows, only
        # its new part is painted (static contents), and append() repaints just the systems that changed.
        self.setAttribute(Qt.WidgetAttribute.WA_StaticContents, True)

    # ----- content

    def set_score(self, notes: list[Note], seed_length: int, title: str = '', subtitle: str = '', credit: str = '',
                  tempo: int = 96, clef: Optional[Clef] = None):
        """Shows a new piece: its notes (the first seed_length of them are the seed phrase), what the
        title page says, and the clef to write it in (None chooses one from the notes)."""
        self.notes, self.seed_length = list(notes), seed_length
        self.title, self.subtitle, self.credit, self.tempo, self.clef = title, subtitle, credit, tempo, clef
        self.playing = self.selected = None
        self.relayout()

    def append(self, notes: list[Note]):
        """Adds notes at the end. While the piece is being written (live), only its last system is
        engraved again, so this costs the same however long the piece already is."""
        self.notes.extend(notes)
        if not self.live or self._layout is None:
            self.relayout()
            return
        kept = extend_layout(self._layout, self.notes, self.music_width())
        layout_page(self._layout)
        self.fit_height(repaint=False)
        # Repaint from the first system that was engraved again to the end of the paper.
        system = self._layout.systems[kept]
        top = int(self.music_origin().y() + (system.y + system.top - 2.0) * self.sp)
        self.update(QRect(0, top, self.width(), self.height() - top))

    def set_zoom(self, sp: float):
        self.sp = max(4.5, min(14.0, sp))
        self.relayout()

    # ----- layout

    def paper_rect(self) -> QRectF:
        return QRectF(PAPER_SIDE, PAPER_TOP, self.width() - 2 * PAPER_SIDE, self.height() - PAPER_TOP - PAPER_BOTTOM)

    def music_width(self) -> float:
        """Width of a system, in staff spaces."""
        return max(30.0, (self.width() - 2 * PAPER_SIDE - 2 * INNER_MARGIN) / self.sp)

    def music_origin(self) -> QPointF:
        return QPointF(PAPER_SIDE + INNER_MARGIN, PAPER_TOP + HEADER)

    def relayout(self):
        """Engraves the whole piece for the current width and zoom, then fits the paper to it."""
        if self.notes:
            self._layout = layout(self.notes, self.music_width(), self.clef, final_barline=not self.live)
            layout_page(self._layout)
        else:
            self._layout = None
        self._width_used = self.width()
        self.fit_height()

    def fit_height(self, repaint: bool = True):
        """Makes the paper as long as the music, and at least as long as the visible area. repaint=False
        leaves the painting to the caller (who knows that only part of the paper changed)."""
        height = 0.0
        if self._layout is not None:
            height = PAPER_TOP + HEADER + self._layout.height * self.sp + 40 + PAPER_BOTTOM
        scroll = self.parentWidget().parentWidget() if self.parentWidget() else None
        if isinstance(scroll, QScrollArea):
            height = max(height, scroll.viewport().height())   # an empty paper fills the view, no more
        height = max(height, 200)
        self.setMinimumHeight(int(height))
        self.resize(self.width(), int(height))
        if repaint:
            self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if abs(self.width() - self._width_used) > 2:   # a new width needs new line breaks; a new height does not
            self.relayout()

    def token_rect(self, token: int) -> Optional[QRectF]:
        """Where a note is, in widget pixels."""
        if self._layout is None:
            return None
        origin = self.music_origin()
        for system in self._layout.systems:
            box = system.boxes.get(token)
            if box is not None:
                top = origin.y() + (system.y + min(box.top, -1.0)) * self.sp
                bottom = origin.y() + (system.y + max(box.bottom, 5.0)) * self.sp
                return QRectF(origin.x() + box.left * self.sp, top, (box.right - box.left) * self.sp, bottom - top)
        return None

    def token_at(self, point: QPointF) -> Optional[int]:
        if self._layout is None:
            return None
        origin = self.music_origin()
        x = (point.x() - origin.x()) / self.sp
        for system in self._layout.systems:
            y = (point.y() - origin.y()) / self.sp - system.y
            if system.top - 0.5 <= y <= system.bottom + 0.5:
                for token, box in system.boxes.items():
                    if box.left <= x < box.right:
                        return token
        return None

    # ----- painting

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        paper = self.paper_rect()
        theme.paint_paper(painter, paper, exposed=QRectF(event.rect()))

        if self._layout is None:
            middle = paper.center()
            theme.paint_ornament(painter, QPointF(middle.x(), middle.y() - 46), 70, theme.color(theme.PAPER_MUTED, 150))
            painter.setPen(QColor(theme.PAPER_MUTED))
            painter.setFont(theme.heading_font(21, italic=True, weight=QFont.Weight.Normal))
            painter.drawText(QRectF(paper.left(), middle.y() - 30, paper.width(), 70), Qt.AlignmentFlag.AlignHCenter,
                             self.empty_text)
            return
        self._paint_header(painter, paper)

        seed_ink, ink, staff = QColor(theme.SEED_INK), QColor(theme.INK), QColor(theme.STAFF)
        playing, selected, seed_length = self.playing, self.selected, self.seed_length

        def color_of(token: Optional[int]) -> QColor:
            if token is None:
                return staff
            return seed_ink if token < seed_length else ink

        backgrounds = {}
        if selected is not None:
            backgrounds[selected] = theme.color(theme.GILT, 60)
        if playing is not None:
            backgrounds[playing] = theme.color(theme.GILT, 130)
        origin = self.music_origin()
        exposed = QRectF(event.rect())
        for system in self._layout.systems:
            top = origin.y() + (system.y + system.top) * self.sp
            bottom = origin.y() + (system.y + system.bottom) * self.sp
            if bottom < exposed.top() - 4 or top > exposed.bottom() + 4:
                continue
            painter.save()
            painter.translate(origin.x(), origin.y() + system.y * self.sp)
            painter.scale(self.sp, self.sp)
            paint_system(painter, system, self.font_, color_of, backgrounds)
            painter.restore()

    def _paint_header(self, painter: QPainter, paper: QRectF):
        """The title block of an old edition: title, an engraved rule, the instrument in Italian and the
        credit; then the tempo, as a word and a metronome mark, above the first staff."""
        ink = QColor(theme.INK)
        middle = paper.center().x()
        painter.setPen(ink)
        painter.setFont(theme.heading_font(40, weight=QFont.Weight.Medium))
        painter.drawText(QRectF(paper.left(), paper.top() + 26, paper.width(), 52), Qt.AlignmentFlag.AlignHCenter,
                         self.title)
        theme.paint_ornament(painter, QPointF(middle, paper.top() + 90), 92, theme.color(theme.INK, 170))
        painter.setFont(theme.heading_font(20, italic=True, weight=QFont.Weight.Normal))
        painter.drawText(QRectF(paper.left(), paper.top() + 100, paper.width(), 30), Qt.AlignmentFlag.AlignHCenter,
                         self.subtitle)
        painter.setFont(theme.heading_font(17, italic=True, weight=QFont.Weight.Normal))
        painter.setPen(QColor(theme.STAFF))
        painter.drawText(QRectF(paper.left(), paper.top() + 140, paper.width() - INNER_MARGIN, 24),
                         Qt.AlignmentFlag.AlignRight, self.credit)
        if not (self._layout and self._layout.systems):
            return
        # Tempo: "Andante" in bold roman, then a quarter note from the music font and "= 96".
        first = self._layout.systems[0]
        origin = self.music_origin()
        baseline = origin.y() + (first.y + min(first.top, -2.5) - 1.0) * self.sp
        painter.setPen(ink)
        word = theme.heading_font(int(2.5 * self.sp), weight=QFont.Weight.Bold)
        painter.setFont(word)
        text = tempo_word(self.tempo)
        painter.drawText(QPointF(origin.x(), baseline), text)
        x = origin.x() + QFontMetricsF(word).horizontalAdvance(text) + 1.2 * self.sp
        painter.save()
        painter.translate(x, baseline - 0.15 * self.sp)
        painter.scale(0.95 * self.sp, 0.95 * self.sp)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(ink)
        painter.drawPath(self.font_.path('metNoteQuarterUp'))
        painter.restore()
        painter.setPen(ink)
        painter.setFont(theme.ui_font(int(2.5 * self.sp)))
        painter.drawText(QPointF(x + 2.0 * self.sp, baseline), f'= {self.tempo}')

    # ----- mouse

    def mousePressEvent(self, event):
        token = self.token_at(event.position())
        if token is not None and event.button() == Qt.MouseButton.LeftButton:
            self.selected = token
            self.update()
            self.noteClicked.emit(token)

    def mouseDoubleClickEvent(self, event):
        token = self.token_at(event.position())
        if token is not None and event.button() == Qt.MouseButton.LeftButton:
            self.noteDoubleClicked.emit(token)

    def mouseMoveEvent(self, event):
        over = self.token_at(event.position()) is not None
        self.setCursor(Qt.CursorShape.PointingHandCursor if over else Qt.CursorShape.ArrowCursor)


class ScoreView(QScrollArea):
    """Scrolls the score page vertically; keeps the playing note (or the newest system) in view.

    The scroll bar always has its place at the right, shown or not, so the paper does not change its
    width (and the music its line breaks) when a piece grows longer than the window.
    """
    noteClicked = Signal(int)
    noteDoubleClicked = Signal(int)

    def __init__(self, font: MusicFont, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.page = ScorePage(font)
        self.setWidget(self.page)
        self.setWidgetResizable(False)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.verticalScrollBar().rangeChanged.connect(self._show_scroll_handle)
        self._show_scroll_handle(0, 0)
        self.viewport().setAutoFillBackground(False)
        self.page.noteClicked.connect(self.noteClicked)
        self.page.noteDoubleClicked.connect(self.noteDoubleClicked)
        self._follow_end = False       # while the model writes: keep the end of the music in view

    def sizeHint(self) -> QSize:
        return QSize(800, 420)

    def _show_scroll_handle(self, minimum: int, maximum: int):
        """With nothing to scroll, the handle of the (always present) scroll bar is not drawn."""
        hidden = '' if maximum > minimum else 'QScrollBar::handle:vertical { background: transparent; }'
        if self.verticalScrollBar().styleSheet() != hidden:
            self.verticalScrollBar().setStyleSheet(hidden)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.page.resize(self.viewport().width(), self.page.height())   # engraves again if the width changed
        self.page.fit_height()

    def wheelEvent(self, event):
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.page.set_zoom(self.page.sp * (1.1 if event.angleDelta().y() > 0 else 1 / 1.1))
            event.accept()
            return
        super().wheelEvent(event)

    # ----- content

    def set_score(self, notes: list[Note], seed_length: int, title: str = '', subtitle: str = '', credit: str = '',
                  tempo: int = 96, clef: Optional[Clef] = None):
        self.page.resize(self.viewport().width(), self.page.height())
        self.page.set_score(notes, seed_length, title, subtitle, credit, tempo, clef)

    def start_live(self):
        """The piece on the paper is still being written: its new notes will come through add_live,
        and the view follows the end of the music."""
        self._follow_end = True
        self.page.live = True

    def add_live(self, notes: list[Note]):
        """Adds the notes the model has written since the last call. The caller collects them and calls
        this every LIVE_INTERVAL or so: one update for several notes keeps the window out of the
        composing thread's way."""
        bar = self.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 40      # unless the user has scrolled back to read
        self.page.append(notes)
        if self._follow_end and at_end:
            bar.setValue(bar.maximum())                 # the scroll bar already knows the paper's new length

    def stop_live(self):
        """The piece is finished (or stopped): engraves it once more as a whole, with its final barline."""
        self.page.live = False
        self.page.relayout()
        self._follow_end = False
        QTimer.singleShot(0, lambda: self.verticalScrollBar().setValue(0))   # back to the title

    def show_playing(self, token: Optional[int]):
        """Moves the playback highlight to a note (None: no note), repainting only where it was and is."""
        previous, self.page.playing = self.page.playing, token
        margin = int(self.page.sp) + 2
        for changed in (previous, token):
            rect = self.page.token_rect(changed) if changed is not None else None
            if rect is not None:
                self.page.update(rect.toAlignedRect().adjusted(-margin, -margin, margin, margin))
        if token is not None:
            rect = self.page.token_rect(token)
            if rect is not None:
                self.ensureVisible(int(rect.center().x()), int(rect.center().y()), 40, int(rect.height() / 2 + 60))
