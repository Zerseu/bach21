"""The composition, engraved on a long sheet of laid paper, with a title in the manner of Bach's own: the
seed phrase in Prussian blue, the model's notes in iron-gall ink.

It fills in live while the model writes, follows the playback with a highlight, and lets you click a note
to start playback there (double-click plays at once).
"""
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter
from PySide6.QtWidgets import QScrollArea, QWidget

from gui import theme
from gui.engraving import Layout, layout, layout_page
from gui.render import MusicFont, paint_system
from gui.vocab import Note

PAPER_MARGIN = 18      # between the widget edge and the paper, in pixels
INNER_MARGIN = 56      # between the paper edge and the music
HEADER = 176           # room for the title above the music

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
        self.playing: Optional[int] = None
        self.selected: Optional[int] = None
        self.live = False              # notes are still arriving: no final barline yet
        self.sp = 7.5
        self.empty_text = ('Your composition appears here.\n'
                           'Write a seed phrase above, or keep the one there, and press Compose.')
        self._layout: Optional[Layout] = None
        self._width_used = 0
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.ArrowCursor)

    # ----- content

    def set_score(self, notes: list[Note], seed_length: int, title: str = '', subtitle: str = '', credit: str = '',
                  tempo: int = 96):
        self.notes, self.seed_length = list(notes), seed_length
        self.title, self.subtitle, self.credit, self.tempo = title, subtitle, credit, tempo
        self.playing = self.selected = None
        self.relayout()

    def append(self, notes: list[Note]):
        self.notes.extend(notes)
        self.relayout()

    def set_zoom(self, sp: float):
        self.sp = max(4.5, min(14.0, sp))
        self.relayout()

    # ----- layout

    def music_width(self) -> float:
        """Width of a system, in staff spaces."""
        return max(30.0, (self.width() - 2 * PAPER_MARGIN - 2 * INNER_MARGIN) / self.sp)

    def music_origin(self) -> QPointF:
        return QPointF(PAPER_MARGIN + INNER_MARGIN, PAPER_MARGIN + HEADER)

    def relayout(self):
        if self.notes:
            self._layout = layout(self.notes, width=self.music_width(), final_barline=not self.live)
            layout_page(self._layout)
            height = PAPER_MARGIN * 2 + HEADER + self._layout.height * self.sp + 40
        else:
            self._layout = None
            height = 360
        scroll = self.parentWidget().parentWidget() if self.parentWidget() else None
        if isinstance(scroll, QScrollArea):
            height = max(height, scroll.viewport().height())   # the paper fills at least the visible area
        self._width_used = self.width()
        self.setMinimumHeight(int(height))
        self.resize(self.width(), int(height))
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if abs(self.width() - self._width_used) > 2:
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
        paper = QRectF(PAPER_MARGIN, PAPER_MARGIN, self.width() - 2 * PAPER_MARGIN,
                       self.height() - 2 * PAPER_MARGIN)
        theme.paint_paper(painter, paper)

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
        if token is not None:
            self.noteDoubleClicked.emit(token)

    def mouseMoveEvent(self, event):
        over = self.token_at(event.position()) is not None
        self.setCursor(Qt.CursorShape.PointingHandCursor if over else Qt.CursorShape.ArrowCursor)


class ScoreView(QScrollArea):
    """Scrolls the score page vertically; keeps the playing note (or the newest system) in view."""
    noteClicked = Signal(int)
    noteDoubleClicked = Signal(int)

    def __init__(self, font: MusicFont, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.page = ScorePage(font)
        self.setWidget(self.page)
        self.setWidgetResizable(False)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.viewport().setAutoFillBackground(False)
        self.page.noteClicked.connect(self.noteClicked)
        self.page.noteDoubleClicked.connect(self.noteDoubleClicked)
        self._follow_end = False
        self._pending: list[Note] = []
        self._flush = QTimer(self)
        self._flush.setInterval(90)
        self._flush.timeout.connect(self._flush_pending)

    def sizeHint(self) -> QSize:
        return QSize(800, 420)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.page.resize(self.viewport().width(), self.page.height())
        self.page.relayout()

    def wheelEvent(self, event):
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.page.set_zoom(self.page.sp * (1.1 if event.angleDelta().y() > 0 else 1 / 1.1))
            event.accept()
            return
        super().wheelEvent(event)

    # ----- content

    def set_score(self, notes: list[Note], seed_length: int, title: str = '', subtitle: str = '', credit: str = '',
                  tempo: int = 96):
        self._pending.clear()
        self.page.resize(self.viewport().width(), self.page.height())
        self.page.set_score(notes, seed_length, title, subtitle, credit, tempo)

    def start_live(self):
        """New notes will arrive one by one (see add_live); the view follows the end of the music."""
        self._follow_end = True
        self.page.live = True
        self._flush.start()

    def add_live(self, note: Note):
        self._pending.append(note)

    def stop_live(self):
        self._flush.stop()
        self.page.live = False
        self._flush_pending()
        self.page.relayout()
        self._follow_end = False
        QTimer.singleShot(0, lambda: self.verticalScrollBar().setValue(0))   # back to the title

    def _flush_pending(self):
        if not self._pending:
            return
        bar = self.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 40
        self.page.append(self._pending)
        self._pending = []
        if self._follow_end and at_end:
            QTimer.singleShot(0, lambda: bar.setValue(bar.maximum()))

    def show_playing(self, token: Optional[int]):
        self.page.playing = token
        self.page.update()
        if token is not None:
            rect = self.page.token_rect(token)
            if rect is not None:
                self.ensureVisible(int(rect.center().x()), int(rect.center().y()), 40, int(rect.height() / 2 + 60))
