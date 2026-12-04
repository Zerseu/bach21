"""The seed phrase editor: a staff to write on, a palette of note values and a piano keyboard.

Only notes the model knows can be written. Every note is a token of the model's vocabulary, and the
editor refuses (with an explanation) a pitch and length the model never saw together.

How editing works. When no note is selected you are writing: a click on the staff adds a note where you
click, and the piano keys, the letters A to G and the rest button add one at the caret (the blinking
line). Click a note, or move to it with the arrow keys, to select it: then the keys, the up and down
arrows and the note values change that note, and Delete removes it. Esc goes back to writing.
"""
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QKeySequence, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QGridLayout, QHBoxLayout, QLabel, QMenu, QScrollArea, QSizePolicy, QToolButton,
                               QVBoxLayout, QWidget, QWidgetAction)

from gui import theme
from gui.engraving import BOXES, TREBLE, Clef, choose_clef, layout
from gui.render import MusicFont, paint_duration, paint_system
from gui.vocab import LETTERS, Vocabulary, decode, duration_name, natural_pitch

BASE_VALUES = [(32, 'Whole note', '7'), (16, 'Half note', '6'), (8, 'Quarter note', '5'),
               (4, 'Eighth note', '4'), (2, '16th note', '3'), (1, '32nd note', '2')]
DEFAULT_TICKS = 2   # a 16th, the most common value in Bach's violin music
WRITING_HINT = ('Click the staff or a key to add a note at the caret. Shift-click adds a sharp, Ctrl-click a flat. '
                'Click a note to change it.')
SELECTED_HINT = ('Change the selected note with the keys, ↑/↓ (Ctrl: an octave) or a note value; '
                 'Delete removes it, Esc returns to writing.')


class SeedState:
    """The seed phrase being edited: its tokens, the caret, the selected note, and undo history.

    Every change goes through this class, which checks it against the vocabulary. Changes return an
    error message (str) when refused, or None.
    """

    def __init__(self):
        self.vocabulary: Optional[Vocabulary] = None
        self.tokens: list[str] = []
        self.caret = 0                         # insertion point, 0..len(tokens)
        self.selected: Optional[int] = None    # selected note, None while writing
        self.ticks = DEFAULT_TICKS             # length of the next note written
        self.max_length = 128                  # the model's context; longer seeds would be cut
        self._undo: list[tuple[list[str], int, Optional[int]]] = []
        self._redo: list[tuple[list[str], int, Optional[int]]] = []

    # ----- queries

    def notes(self):
        return [decode(token) for token in self.tokens]

    def target(self) -> Optional[int]:
        """The note that pitch changes apply to: the selected one, else the one before the caret."""
        if self.selected is not None:
            return self.selected
        return self.caret - 1 if self.caret > 0 else None

    def reference_midi(self) -> int:
        """A pitch near where the user is writing, to choose octaves for letter input."""
        for index in range((self.target() if self.target() is not None else -1), -1, -1):
            midi = decode(self.tokens[index]).midi
            if midi is not None:
                return midi
        return 71   # B4, the middle of the treble staff

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    # ----- changes

    def _snapshot(self):
        self._undo.append((list(self.tokens), self.caret, self.selected))
        del self._undo[:-200]
        self._redo.clear()

    def set_vocabulary(self, vocabulary: Vocabulary, max_length: int) -> Optional[str]:
        """Switches to another model. Notes the new model does not know are removed, and a message
        saying so is returned (undo brings them back once a model that knows them is chosen again)."""
        self.vocabulary, self.max_length = vocabulary, max_length
        if not self.vocabulary.allows(None, self.ticks) and not self.vocabulary.midis_for(self.ticks):
            self.ticks = DEFAULT_TICKS
        unknown = [token for token in self.tokens if token not in vocabulary]
        if unknown:
            self._snapshot()
            self.tokens = [token for token in self.tokens if token in vocabulary][:max_length]
            self.caret, self.selected = len(self.tokens), None
            if len(unknown) == 1:
                return 'One note of the seed phrase is unknown to this model and was removed.'
            return f'{len(unknown)} notes of the seed phrase are unknown to this model and were removed.'
        self.tokens = self.tokens[:max_length]
        self.caret = min(self.caret, len(self.tokens))
        self.selected = None
        return None

    def set_tokens(self, tokens: list[str]) -> Optional[str]:
        """Replaces the whole phrase (Inspire me, Open, Clear). Unknown and surplus tokens are dropped."""
        known = [token for token in tokens if self.vocabulary is None or token in self.vocabulary]
        self._snapshot()
        self.tokens = known[:self.max_length]
        self.caret, self.selected = len(self.tokens), None
        dropped = len(tokens) - len(self.tokens)
        return f'{dropped} notes were left out: unknown to the model or beyond {self.max_length}.' if dropped else None

    def insert(self, midi: Optional[int], ticks: Optional[int] = None) -> Optional[str]:
        """Writes a note (midi None: a rest) at the caret, or after the selected note."""
        ticks = self.ticks if ticks is None else ticks
        if self.vocabulary is None:
            return 'No model is loaded yet.'
        if len(self.tokens) >= self.max_length:
            return f'The model looks back {self.max_length} notes, so the seed phrase stops there.'
        token = self.vocabulary.token(midi, ticks)
        if token is None:
            return self.vocabulary.suggestion(midi, ticks)
        self._snapshot()
        index = self.selected + 1 if self.selected is not None else self.caret
        self.tokens.insert(index, token)
        self.caret, self.selected = index + 1, None
        return None

    def insert_letter(self, letter: str, ticks: Optional[int] = None) -> Optional[str]:
        """Writes the natural note of a letter in the octave closest to the previous note."""
        reference = self.reference_midi()
        candidates = [natural_pitch(octave * 7 + LETTERS.index(letter))[1] for octave in range(1, 9)]
        midi = min(candidates, key=lambda m: abs(m - reference))
        return self.insert(midi, ticks)

    def delete(self, backwards: bool = True) -> Optional[str]:
        """Removes the selected note, or the note before (Backspace) or after (Delete) the caret."""
        if self.selected is not None:
            index = self.selected
        else:
            index = self.caret - 1 if backwards else self.caret
        if not 0 <= index < len(self.tokens):
            return None
        self._snapshot()
        del self.tokens[index]
        if self.selected is not None:
            # Keep a note selected, so Delete or Backspace can be pressed again: the note that moved into
            # place (Delete) or the one before (Backspace).
            following = index - 1 if backwards else index
            if 0 <= following < len(self.tokens):
                self.select(following)
            else:
                self.selected, self.caret = None, min(index, len(self.tokens))
        else:
            self.caret = index
        return None

    def transpose(self, semitones: int) -> Optional[str]:
        """Moves the target note (see target) up or down. One semitone skips pitches the model does not
        know with this length; an octave must land exactly."""
        index = self.target()
        if index is None or self.vocabulary is None:
            return None
        note = decode(self.tokens[index])
        if note.is_rest:
            return 'A rest has no pitch to change.'
        if abs(semitones) == 1:
            midi = self.vocabulary.nearest_midi(note.midi, note.ticks, semitones)
        else:
            midi = note.midi + semitones
        token = self.vocabulary.token(midi, note.ticks) if midi is not None else None
        if token is None:
            where = 'higher' if semitones > 0 else 'lower'
            if abs(semitones) == 1:
                return f'This model knows no {where} note of this length.'
            return f'This model does not know the note an octave {where} with this length.'
        self._snapshot()
        self.tokens[index] = token
        return None

    def set_pitch(self, index: int, midi: Optional[int], snapshot: bool = True) -> Optional[str]:
        """Gives note `index` another pitch (None: makes it a rest), keeping its length."""
        note = decode(self.tokens[index])
        token = self.vocabulary.token(midi, note.ticks)
        if token is None:
            return self.vocabulary.suggestion(midi, note.ticks)
        if token != self.tokens[index]:
            if snapshot:
                self._snapshot()
            self.tokens[index] = token
        return None

    def set_ticks(self, ticks: int) -> Optional[str]:
        """Sets the length of the next note, and of the selected note if there is one."""
        self.ticks = ticks
        if self.selected is None or self.vocabulary is None:
            return None
        note = decode(self.tokens[self.selected])
        token = self.vocabulary.token(note.midi, ticks)
        if token is None:
            return self.vocabulary.suggestion(note.midi, ticks)
        if token != self.tokens[self.selected]:
            self._snapshot()
            self.tokens[self.selected] = token
        return None

    def select(self, index: Optional[int]):
        if index is not None and not 0 <= index < len(self.tokens):
            index = None
        self.selected = index
        if index is not None:
            self.caret = index + 1
            self.ticks = decode(self.tokens[index]).ticks

    def move(self, delta: int, extend_to_end: bool = False):
        """Arrow keys: from writing, Left selects the note before the caret; with a selection, steps
        through the notes, and stepping past the last note returns to writing at the end."""
        if extend_to_end:
            self.selected, self.caret = None, (0 if delta < 0 else len(self.tokens))
            return
        if self.selected is None:
            if delta < 0 and self.caret > 0:
                self.select(self.caret - 1)
            elif delta > 0 and self.caret < len(self.tokens):
                self.select(self.caret)
            return
        index = self.selected + delta
        if index >= len(self.tokens):
            self.selected, self.caret = None, len(self.tokens)
        elif index >= 0:
            self.select(index)

    def undo(self):
        if self._undo:
            self._redo.append((list(self.tokens), self.caret, self.selected))
            self._restore(self._undo.pop())

    def redo(self):
        if self._redo:
            self._undo.append((list(self.tokens), self.caret, self.selected))
            self._restore(self._redo.pop())

    def _restore(self, snapshot: tuple[list[str], int, Optional[int]]):
        """Goes back to a remembered phrase. It may have been written with another model, so notes the
        current model does not know are left out of it: the phrase never holds a note that cannot be used."""
        tokens, caret, selected = snapshot
        if self.vocabulary is not None:
            known = [token for token in tokens if token in self.vocabulary][:self.max_length]
            if len(known) != len(tokens):
                tokens, caret, selected = known, len(known), None
        self.tokens, self.caret, self.selected = tokens, caret, selected


class StaffEditor(QWidget):
    """The staff the seed phrase is written on. Lives in a horizontal QScrollArea."""
    changed = Signal()                 # the phrase, the caret or the selection changed
    message = Signal(str, bool)        # text, is_error
    previewNote = Signal(object)       # a MIDI number to sound briefly
    playRequested = Signal()           # Space

    def __init__(self, state: SeedState, font: MusicFont, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.state = state
        self.font_ = font
        self.clef: Clef = TREBLE
        self.sp = 10.0                 # pixels per staff space
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, False)
        self._layout = None
        self._hover_token: Optional[int] = None
        self._ghost: Optional[tuple[int, int]] = None     # (insertion index, MIDI)
        self._last_step = TREBLE.middle_step              # staff position of the ghost note
        self.playing: Optional[int] = None                # note sounding during playback
        self._mouse: Optional[QPointF] = None
        self._dragging: Optional[int] = None
        self._drag_saved = False
        self._caret_on = True
        self._blink = QTimer(self)
        self._blink.setInterval(530)
        self._blink.timeout.connect(self._toggle_caret)
        self.relayout()

    # ----- geometry

    @property
    def margin(self) -> float:
        return 18.0

    @property
    def staff_top(self) -> float:
        """Pixel y of the top staff line."""
        return 6.0 * self.sp + 8

    def sizeHint(self) -> QSize:
        width = (self._layout.systems[0].width if self._layout else 30) * self.sp + 2 * self.margin
        return QSize(int(width), int(self.staff_top + 10.0 * self.sp))

    def minimumSizeHint(self) -> QSize:
        return QSize(200, self.sizeHint().height())

    def set_vocabulary(self, vocabulary: Vocabulary):
        self.clef = choose_clef(vocabulary.midis)
        self.relayout()

    def set_zoom(self, sp: float):
        self.sp = max(6.0, min(18.0, sp))
        self.relayout()
        self.changed.emit()   # the panel adapts its height

    def relayout(self):
        notes = self.state.notes()
        self._layout = layout(notes, width=None, clef=self.clef, final_barline=False, trailing_space=10.0)
        # Let the staff run to the right edge of the visible paper.
        scroll = self._scroll_area()
        if scroll is not None:
            visible = (scroll.viewport().width() - 2 * self.margin) / self.sp
            missing = visible - self._layout.systems[0].width
            if missing > 0:
                self._layout = layout(notes, width=None, clef=self.clef, final_barline=False,
                                      trailing_space=10.0 + missing)
        hint = self.sizeHint()
        self.setMinimumSize(hint.width(), hint.height())
        self.resize(max(hint.width(), self.parentWidget().width() if self.parentWidget() else 0), hint.height())
        self.update()

    def to_staff(self, point: QPointF) -> tuple[float, float]:
        """Pixel position -> (x, y) in staff spaces."""
        return (point.x() - self.margin) / self.sp, (point.y() - self.staff_top) / self.sp

    def step_at(self, y: float) -> int:
        return self.clef.top_step - round(y * 2)

    def caret_x(self, index: int) -> float:
        """x (sp) of the gap in front of note `index` (or after the last note)."""
        system = self._layout.systems[0]
        if index < len(self.state.tokens) and index in system.boxes:
            return system.boxes[index].left - 0.35
        if self.state.tokens and (len(self.state.tokens) - 1) in system.boxes:
            return system.boxes[len(self.state.tokens) - 1].right + 0.2
        return system.content_end + 0.2

    def note_at(self, x: float, y: float) -> Optional[int]:
        """The note whose head (or rest) is under (x, y) in staff spaces, if any."""
        for event in self._layout.events:
            head_y = (1.0 if event.base == 0 else 2.0) if event.rest else self.clef.y(event.step)
            reach = 1.6 if event.rest else 0.85
            if event.x - 0.35 <= x <= event.x + 1.55 and abs(y - head_y) <= reach:
                return event.token
        return None

    def gap_at(self, x: float) -> int:
        """The insertion index for a click at x (sp)."""
        system = self._layout.systems[0]
        return sum(1 for i in range(len(self.state.tokens)) if i in system.boxes and system.boxes[i].head_x + 0.6 < x)

    def ensure_caret_visible(self):
        scroll = self._scroll_area()
        if scroll is None:
            return
        index = self.state.caret if self.state.selected is None else self.state.selected
        x = self.margin + self.caret_x(index) * self.sp
        scroll.ensureVisible(int(x), int(self.staff_top), int(6 * self.sp), 10)

    def _scroll_area(self) -> Optional[QScrollArea]:
        widget = self.parentWidget()
        while widget is not None and not isinstance(widget, QScrollArea):
            widget = widget.parentWidget()
        return widget

    # ----- painting

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        system = self._layout.systems[0]
        selected = self.state.selected
        seed = QColor(theme.SEED_INK)
        staff = QColor(theme.STAFF)
        highlight = QColor(theme.GILT_DARK)

        def color_of(token: Optional[int]) -> QColor:
            if token is None:
                return staff
            return highlight if token == selected else seed

        backgrounds = {selected: theme.color(theme.GILT, 70)} if selected is not None else {}
        if self.playing is not None:
            backgrounds[self.playing] = theme.color(theme.GILT, 140)
        painter.save()
        painter.translate(self.margin, self.staff_top)
        painter.scale(self.sp, self.sp)
        paint_system(painter, system, self.font_, color_of, backgrounds)

        if self._hover_token is not None and self._hover_token != selected and self._hover_token in system.boxes:
            box = system.boxes[self._hover_token]
            pen = QPen(theme.color(theme.GILT, 200), 0.12)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRectF(box.left - 0.35, min(box.top, -0.6) - 0.4, box.right - box.left - 0.2,
                                           max(box.bottom, 4.6) - min(box.top, -0.6) + 0.8), 0.6, 0.6)
        if self._ghost is not None and self._dragging is None:
            self._paint_ghost(painter)
        if self.state.selected is None and (self._caret_on or not self.hasFocus()):
            x = self.caret_x(self.state.caret)
            pen = QPen(QColor(theme.GILT), 0.22 if self.hasFocus() else 0.14)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawLine(QPointF(x, -1.2), QPointF(x, 5.2))
        painter.restore()

        if not self.state.tokens and self.state.vocabulary is not None:
            painter.setPen(QColor(theme.PAPER_MUTED))
            painter.setFont(theme.heading_font(19, italic=True, weight=QFont.Weight.Normal))
            painter.drawText(QRectF(self.margin + (system.content_end + 3) * self.sp, self.staff_top - 3.2 * self.sp,
                                    600, 2.5 * self.sp), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                             'Write a few notes here: the model continues from them.')

    def _paint_ghost(self, painter: QPainter):
        """The note a click would add: gilt if the model knows it, red if not, with its name."""
        index, midi = self._ghost
        vocabulary = self.state.vocabulary
        allowed = vocabulary is not None and vocabulary.allows(midi, self.state.ticks)
        pitch = vocabulary.spelling.get(midi) if vocabulary else None
        color = theme.color(theme.GILT, 210) if allowed else theme.color(theme.ERROR, 200)
        x = self.caret_x(index) - 0.1
        if pitch is not None:
            step, alter = pitch.step, pitch.alter
        else:
            step, alter = self._last_step, 0
        y = self.clef.y(step)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        ticks = self.state.ticks
        name = 'noteheadBlack' if ticks < 16 else ('noteheadHalf' if ticks < 32 else 'noteheadWhole')
        painter.drawPath(self.font_.path(name).translated(x, y))
        if alter:
            accidental = 'accidentalSharp' if alter > 0 else 'accidentalFlat'
            painter.drawPath(self.font_.path(accidental).translated(x - 0.2 - BOXES[accidental][2], y))
        pen = QPen(color, 0.16)
        painter.setPen(pen)
        above = range(self.clef.top_step + 2, step + 1, 2)            # ledger lines above the staff
        below = range(self.clef.top_step - 10, step - 1, -2)          # and below it
        for ledger in list(above) + list(below):
            ly = self.clef.y(ledger)
            painter.drawLine(QPointF(x - 0.4, ly), QPointF(x + 1.58, ly))
        label = pitch.label if pitch else natural_pitch(step)[0]
        painter.save()
        painter.resetTransform()
        painter.setFont(theme.ui_font(14, italic=True))
        painter.setPen(QColor(theme.GILT_DARK) if allowed else QColor(theme.ERROR))
        text = f'{label}, {duration_name(self.state.ticks)}' + ('' if allowed else ': not known to the model')
        px = self.margin + (x + 1.6) * self.sp
        py = self.staff_top + (y - 1.1) * self.sp
        painter.drawText(QPointF(px, py), text)
        painter.restore()

    # ----- mouse

    def _update_hover(self, point: Optional[QPointF], modifiers=Qt.KeyboardModifier.NoModifier):
        if point is None or self.state.vocabulary is None:
            self._hover_token = self._ghost = None
            self.update()
            return
        x, y = self.to_staff(point)
        self._hover_token = self.note_at(x, y)
        if self._hover_token is not None or not (-6.5 <= y <= 10.5):
            self._ghost = None
        else:
            step = self.step_at(y)
            self._last_step = step
            name, midi = natural_pitch(step)
            if modifiers & Qt.KeyboardModifier.ShiftModifier:
                midi += 1
            elif modifiers & Qt.KeyboardModifier.ControlModifier:
                midi -= 1
            self._ghost = (self.gap_at(x), midi)
        self.update()

    def mouseMoveEvent(self, event):
        self._mouse = event.position()
        if self._dragging is not None and event.buttons() & Qt.MouseButton.LeftButton:
            note = decode(self.state.tokens[self._dragging])
            if not note.is_rest:
                _, y = self.to_staff(event.position())
                _, midi = natural_pitch(self.step_at(y))
                if self.state.vocabulary.allows(midi, note.ticks) and midi != note.midi:
                    self.state.set_pitch(self._dragging, midi, snapshot=not self._drag_saved)
                    self._drag_saved = True
                    self.previewNote.emit(midi)
                    self._changed()
            return
        self._update_hover(event.position(), event.modifiers())

    def leaveEvent(self, event):
        self._mouse = None
        self._update_hover(None)

    def mousePressEvent(self, event):
        self.setFocus()
        if self.state.vocabulary is None:
            return
        x, y = self.to_staff(event.position())
        token = self.note_at(x, y)
        if event.button() == Qt.MouseButton.RightButton:
            if token is not None:
                self.state.select(token)
                self._changed()
                self._context_menu(event.globalPosition().toPoint())
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if token is not None:
            self.state.select(token)
            self._dragging = token
            self._drag_saved = False      # one undo step for a whole drag, taken at its first move
            self.previewNote.emit(decode(self.state.tokens[token]).midi)
            self._changed()
            return
        self._update_hover(event.position(), event.modifiers())
        if self._ghost is None:
            return
        index, midi = self._ghost
        self.state.selected = None
        self.state.caret = index
        error = self.state.insert(midi)
        self._report(error)
        if error is None:
            self.previewNote.emit(midi)
        self._changed()
        self._update_hover(event.position(), event.modifiers())

    def mouseReleaseEvent(self, event):
        if self._dragging is not None:
            self._dragging = None
            self._changed()

    def wheelEvent(self, event):
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.set_zoom(self.sp * (1.1 if event.angleDelta().y() > 0 else 1 / 1.1))
            event.accept()
        else:
            event.ignore()

    def _context_menu(self, position):
        menu = QMenu(self)
        index = self.state.selected
        note = decode(self.state.tokens[index])
        delete = menu.addAction('Delete note' if not note.is_rest else 'Delete rest')
        make_rest = menu.addAction('Turn into a rest')
        make_rest.setEnabled(not note.is_rest and self.state.vocabulary.allows(None, note.ticks))
        chosen = menu.exec(position)
        if chosen is delete:
            self._report(self.state.delete())
        elif chosen is make_rest:
            self._report(self.state.set_pitch(index, None))
        self._changed()

    # ----- keyboard

    def keyPressEvent(self, event):
        state = self.state
        key, modifiers = event.key(), event.modifiers()
        control = bool(modifiers & Qt.KeyboardModifier.ControlModifier)
        text = event.text().upper()
        if event.matches(QKeySequence.StandardKey.Undo):
            state.undo()
        elif event.matches(QKeySequence.StandardKey.Redo):
            state.redo()
        elif key in (Qt.Key.Key_Shift, Qt.Key.Key_Control):
            if self._mouse is not None:
                self._update_hover(self._mouse, modifiers)
            return
        elif text and text in LETTERS and not control:
            self._report(state.insert_letter(text))
            target = state.target()
            if target is not None:
                self.previewNote.emit(decode(state.tokens[target]).midi)
        elif key in (Qt.Key.Key_0, Qt.Key.Key_R) and not control:
            if state.selected is not None:
                self._report(state.set_pitch(state.selected, None))
            else:
                self._report(state.insert(None))
        elif text in ('2', '3', '4', '5', '6', '7') and not control:
            ticks = {value[2]: value[0] for value in BASE_VALUES}[text]
            self._report(state.set_ticks(ticks))
        elif text == '.':
            self._report(state.set_ticks(_next_dotted(state.ticks, state.vocabulary)))
        elif key == Qt.Key.Key_Up:
            self._report(state.transpose(12 if control else 1))
            self._preview_target()
        elif key == Qt.Key.Key_Down:
            self._report(state.transpose(-12 if control else -1))
            self._preview_target()
        elif key == Qt.Key.Key_Left:
            state.move(-1)
        elif key == Qt.Key.Key_Right:
            state.move(1)
        elif key == Qt.Key.Key_Home:
            state.move(-1, extend_to_end=True)
        elif key == Qt.Key.Key_End:
            state.move(1, extend_to_end=True)
        elif key == Qt.Key.Key_Backspace:
            self._report(state.delete(backwards=True))
        elif key == Qt.Key.Key_Delete:
            self._report(state.delete(backwards=False))
        elif key == Qt.Key.Key_Escape:
            state.selected = None
        elif key == Qt.Key.Key_Space:
            self.playRequested.emit()
            return
        else:
            super().keyPressEvent(event)
            return
        self._changed()

    def keyReleaseEvent(self, event):
        if event.key() in (Qt.Key.Key_Shift, Qt.Key.Key_Control) and self._mouse is not None:
            self._update_hover(self._mouse, event.modifiers())
        super().keyReleaseEvent(event)

    def _preview_target(self):
        target = self.state.target()
        if target is not None:
            self.previewNote.emit(decode(self.state.tokens[target]).midi)

    # ----- helpers

    def focusInEvent(self, event):
        self._blink.start()
        self._caret_on = True
        self.update()
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        self._blink.stop()
        self.update()
        super().focusOutEvent(event)

    def _toggle_caret(self):
        self._caret_on = not self._caret_on
        self.update()

    def _report(self, error: Optional[str]):
        if error:
            self.message.emit(error, True)

    def _changed(self):
        self._caret_on = True
        self.relayout()
        self.ensure_caret_visible()
        self.changed.emit()


def _next_dotted(ticks: int, vocabulary: Optional[Vocabulary]) -> int:
    """The '.' key: plain -> dotted -> double-dotted -> plain, skipping lengths the model never uses."""
    base = next((value for value, _, _ in BASE_VALUES if ticks in (value, value * 3 // 2, value * 7 // 4)), ticks)
    cycle = [base, base * 3 // 2, base * 7 // 4] if base >= 4 else ([base, base * 3 // 2] if base >= 2 else [base])
    known = set(vocabulary.note_ticks) | set(vocabulary.rest_ticks) if vocabulary else set(cycle)
    cycle = [value for value in cycle if value in known] or [base]
    position = cycle.index(ticks) if ticks in cycle else -1
    return cycle[(position + 1) % len(cycle)]


def duration_pixmap(font: MusicFont, ticks: int, rest: bool, size: QSize, color: str, ratio: float = 2.0) -> QPixmap:
    """A note value drawn into a pixmap (for buttons and menus), sharp on high-resolution screens."""
    pixmap = QPixmap(int(size.width() * ratio), int(size.height() * ratio))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    paint_duration(painter, font, ticks, rest, QRectF(2, 2, size.width() - 4, size.height() - 4), QColor(color))
    painter.end()
    return pixmap


def duration_icon(font: MusicFont, ticks: int, rest: bool, size: QSize, color: str = theme.INK) -> QIcon:
    icon = QIcon()
    icon.addPixmap(duration_pixmap(font, ticks, rest, size, color), QIcon.Mode.Normal)
    icon.addPixmap(duration_pixmap(font, ticks, rest, size, theme.PAPER_MUTED), QIcon.Mode.Disabled)
    return icon


class DurationPalette(QWidget):
    """Note values: the six plain values, dots, other lengths the model knows, and a rest."""
    picked = Signal(int)              # a length in ticks
    restRequested = Signal()

    def __init__(self, font: MusicFont, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.font_ = font
        self.vocabulary: Optional[Vocabulary] = None
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.base_buttons: dict[int, QToolButton] = {}
        for ticks, name, key in BASE_VALUES:
            button = self._button(duration_icon(font, ticks, False, QSize(30, 38)), f'{name} ({key})')
            button.clicked.connect(lambda checked=False, t=ticks: self._pick_base(t))
            self.base_buttons[ticks] = button
            row.addWidget(button)
        row.addSpacing(6)
        self.dot_buttons = []
        for dots in (1, 2):
            button = self._button(self._dot_icon(dots), 'Dotted (.)' if dots == 1 else 'Double-dotted (. twice)')
            button.clicked.connect(lambda checked=False, d=dots: self._pick_dots(d))
            self.dot_buttons.append(button)
            row.addWidget(button)
        row.addSpacing(6)
        self.other = QToolButton(self)
        self.other.setObjectName('duration')
        self.other.setText('Other lengths')
        self.other.setToolTip('Lengths that are written as tied notes')
        self.other.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.other.setCheckable(True)
        self.other.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.other.setFixedHeight(46)
        self.other.setStyleSheet(f'QToolButton#duration {{ color: {theme.INK}; padding: 2px 10px; }}')
        self.other_menu = QMenu(self.other)
        self.other.setMenu(self.other_menu)
        row.addWidget(self.other)
        row.addSpacing(6)
        self.rest = self._button(duration_icon(font, 8, True, QSize(30, 38)), 'Add a rest of this length (0 or R)',
                                 checkable=False)
        self.rest.clicked.connect(self.restRequested)
        row.addWidget(self.rest)
        row.addStretch(1)
        self.ticks = DEFAULT_TICKS

    def _button(self, icon: QIcon, tip: str, checkable: bool = True) -> QToolButton:
        button = QToolButton(self)
        button.setObjectName('duration')
        button.setIcon(icon)
        button.setIconSize(QSize(30, 38))
        button.setFixedSize(40, 46)
        button.setCheckable(checkable)
        button.setToolTip(tip)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        return button

    def _dot_icon(self, dots: int) -> QIcon:
        pixmap = QPixmap(60, 76)
        pixmap.setDevicePixelRatio(2.0)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(theme.INK))
        for k in range(dots):
            painter.drawEllipse(QPointF(15 + (k - (dots - 1) / 2) * 9, 19), 2.6, 2.6)
        painter.end()
        return QIcon(pixmap)

    def set_vocabulary(self, vocabulary: Vocabulary):
        self.vocabulary = vocabulary
        self.other_menu.clear()
        standard = {t for t, _, _ in BASE_VALUES} | {t * 3 // 2 for t, _, _ in BASE_VALUES} | \
                   {t * 7 // 4 for t, _, _ in BASE_VALUES}
        others = sorted((set(vocabulary.note_ticks) | set(vocabulary.rest_ticks)) - standard)
        notes = [t for t in others if t in vocabulary.note_ticks]
        rests = [t for t in others if t not in vocabulary.note_ticks]
        # A grid of buttons inside the menu: lengths that are written as tied notes, then lengths the
        # model only knows for rests.
        grid_widget = QWidget()
        grid = QGridLayout(grid_widget)
        grid.setContentsMargins(10, 8, 10, 10)
        grid.setSpacing(4)
        row = 0
        for group, title in ((notes, 'Notes and rests'), (rests, 'Rests only')):
            if not group:
                continue
            label = QLabel(title)
            label.setObjectName('muted')
            grid.addWidget(label, row, 0, 1, 8)
            row += 1
            for k, ticks in enumerate(group):
                button = self._button(duration_icon(self.font_, ticks, group is rests, QSize(64, 34)),
                                      duration_name(ticks), checkable=False)
                button.setIconSize(QSize(64, 34))
                button.setFixedSize(74, 44)
                button.clicked.connect(lambda checked=False, t=ticks: (self.other_menu.close(), self.picked.emit(t)))
                grid.addWidget(button, row + k // 8, k % 8)
            row += (len(group) + 7) // 8
        action = QWidgetAction(self.other_menu)
        action.setDefaultWidget(grid_widget)
        self.other_menu.addAction(action)
        self.other.setEnabled(bool(others))
        self.sync(self.ticks)

    def sync(self, ticks: int, midi: Optional[int] = None, selected: bool = False):
        """Shows the current length; with a selected note, greys out lengths its pitch does not have."""
        self.ticks = ticks
        vocabulary = self.vocabulary
        if vocabulary is None:
            return
        if selected:
            known = set(vocabulary.ticks_for(midi))
        else:
            known = set(vocabulary.note_ticks) | set(vocabulary.rest_ticks)
        for value, button in self.base_buttons.items():
            button.setChecked(ticks in (value, value * 3 // 2, value * 7 // 4))
            button.setEnabled(bool({value, value * 3 // 2, value * 7 // 4} & known))
        base = next((v for v in self.base_buttons if ticks in (v, v * 3 // 2, v * 7 // 4)), None)
        for dots, button in enumerate(self.dot_buttons, start=1):
            value = None if base is None else (base * 3 // 2 if dots == 1 else base * 7 // 4)
            button.setChecked(base is not None and ticks == value and ticks != base)
            button.setEnabled(base is not None and value in known and (base >= 2 if dots == 1 else base >= 4))
        is_other = base is None
        self.other.setText(f'Other: {duration_name(ticks)}' if is_other else 'Other lengths')
        self.other.setChecked(is_other)
        self.rest.setEnabled(vocabulary.allows(None, ticks))
        self.rest.setIcon(duration_icon(self.font_, ticks if ticks <= 32 else 8, True, QSize(30, 38)))

    def _pick_base(self, ticks: int):
        self.picked.emit(ticks)

    def _pick_dots(self, dots: int):
        base = next((v for v in self.base_buttons if self.ticks in (v, v * 3 // 2, v * 7 // 4)), None)
        if base is None:
            return
        value = base * 3 // 2 if dots == 1 else base * 7 // 4
        self.picked.emit(base if self.ticks == value else value)


class PianoKeyboard(QWidget):
    """A piano keyboard over the model's range. Keys the model does not know with the current length
    are greyed out; the selected note's key is marked."""
    keyClicked = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumHeight(58)
        self.setMaximumHeight(64)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.low, self.high = 48, 93
        self.allowed: set[int] = set()
        self.marked: Optional[int] = None
        self.hover: Optional[int] = None
        self.vocabulary: Optional[Vocabulary] = None

    def set_range(self, vocabulary: Vocabulary):
        self.vocabulary = vocabulary
        low, high = vocabulary.midis[0], vocabulary.midis[-1]
        # Start and end on white keys.
        self.low = low - 1 if low % 12 in (1, 3, 6, 8, 10) else low
        self.high = high + 1 if high % 12 in (1, 3, 6, 8, 10) else high
        self.update()

    def set_state(self, allowed: set[int], marked: Optional[int]):
        self.allowed, self.marked = allowed, marked
        self.update()

    def _keys(self) -> list[tuple[int, QRectF, bool]]:
        """(MIDI, rectangle, is_black) for every key, white keys first."""
        whites = [m for m in range(self.low, self.high + 1) if m % 12 not in (1, 3, 6, 8, 10)]
        width = min(30.0, (self.width() - 2) / max(len(whites), 1))
        left = (self.width() - width * len(whites)) / 2
        height = self.height() - 2
        keys, positions = [], {}
        for k, midi in enumerate(whites):
            rect = QRectF(left + k * width, 1, width, height)
            positions[midi] = rect
            keys.append((midi, rect, False))
        for midi in range(self.low, self.high + 1):
            if midi % 12 in (1, 3, 6, 8, 10) and midi - 1 in positions:
                white = positions[midi - 1]
                keys.append((midi, QRectF(white.right() - width * 0.32, 1, width * 0.64, height * 0.6), True))
        return keys

    def key_at(self, point: QPointF) -> Optional[int]:
        keys = self._keys()
        for midi, rect, black in reversed(keys):    # black keys lie on top
            if rect.contains(point):
                return midi
        return None

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setFont(theme.ui_font(12, italic=True))
        for midi, rect, black in self._keys():
            known = midi in self.allowed
            if midi == self.marked:
                fill = QColor(theme.GILT)
            elif midi == self.hover and known:
                fill = QColor(theme.GILT_WASH) if not black else QColor(theme.GILT_DARK)
            elif black:
                fill = QColor(theme.KEY_BLACK) if known else QColor(theme.KEY_BLACK_DISABLED)
            else:
                fill = QColor(theme.KEY_WHITE) if known else QColor(theme.KEY_DISABLED)
            painter.setPen(QPen(QColor(theme.KEY_EDGE), 1.0))
            painter.setBrush(fill)
            painter.drawRoundedRect(rect.adjusted(0.5, 0, -0.5, 0), 1.5, 1.5)
            if not black and midi % 12 == 0 and self.vocabulary is not None:
                painter.setPen(QColor(theme.KEY_LABEL))
                painter.drawText(rect.adjusted(0, 0, 0, -4),
                                 Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, f'C{midi // 12 - 1}')

    def mouseMoveEvent(self, event):
        key = self.key_at(event.position())
        if key != self.hover:
            self.hover = key
            known = key is not None and self.vocabulary is not None and key in self.vocabulary.spelling
            self.setToolTip(self.vocabulary.spelling[key].label if known else '')
            self.update()

    def leaveEvent(self, event):
        self.hover = None
        self.update()

    def mousePressEvent(self, event):
        key = self.key_at(event.position())
        if key is not None and event.button() == Qt.MouseButton.LeftButton:
            self.keyClicked.emit(key)


class SeedPanel(QWidget):
    """The whole editor: tools, note values, the staff, the keyboard and a hint line."""
    changed = Signal()
    playRequested = Signal()
    previewNote = Signal(object)
    inspireRequested = Signal()
    openRequested = Signal()

    def __init__(self, font: MusicFont, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.state = SeedState()
        self.font_ = font
        # The right margin is where the composition below has its scroll bar, and the rows of buttons
        # start and end where the paper does (PaperFrame), so both papers and their headings line up.
        inset = theme.PAPER_INSET
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, theme.SCROLLBAR, 0)
        outer.setSpacing(8)

        top = QHBoxLayout()
        top.setContentsMargins(inset, 0, inset, 0)
        title = QLabel('Seed phrase')
        title.setFont(theme.heading_font(26))
        top.addWidget(title)
        self.count = QLabel('')
        self.count.setObjectName('muted')
        top.addWidget(self.count, 0, Qt.AlignmentFlag.AlignBottom)
        top.addStretch(1)
        self.inspire = QToolButton(text='Inspire me',
                                   toolTip='Start from a random phrase of real music the model learned from')
        self.open_button = QToolButton(text='Open…', toolTip='Use the seed phrase of an earlier composition (.json) '
                                                            'or a token file (.txt)')
        self.clear = QToolButton(text='Clear', toolTip='Remove every note')
        self.undo = QToolButton(text='Undo', toolTip='Undo (Ctrl+Z)')
        self.redo = QToolButton(text='Redo', toolTip='Redo (Ctrl+Y)')
        self.play = QToolButton(text='▶  Play', toolTip='Play the seed phrase (Space)')
        for button in (self.inspire, self.open_button, self.clear, self.undo, self.redo, self.play):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            top.addWidget(button)
        outer.addLayout(top)

        self.palette_ = DurationPalette(font)
        self.palette_.layout().setContentsMargins(inset, 0, inset, 0)
        outer.addWidget(self.palette_)

        self.paper = PaperFrame()
        paper_layout = QVBoxLayout(self.paper)
        paper_layout.setContentsMargins(*PaperFrame.MARGINS)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(False)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.viewport().setAutoFillBackground(False)
        self.scroll.setStyleSheet(
            'QScrollBar:horizontal { background: transparent; height: 9px; margin: 0 6px; }'
            f'QScrollBar::handle:horizontal {{ background: {theme.PAPER_LINE}; border-radius: 3px; min-width: 40px; }}'
            f'QScrollBar::handle:horizontal:hover {{ background: {theme.GILT}; }}')
        self.editor = StaffEditor(self.state, font)
        self.scroll.setWidget(self.editor)
        paper_layout.addWidget(self.scroll)
        paper_layout.addWidget(self._keyboard_row())
        outer.addWidget(self.paper)

        self.hint = QLabel(WRITING_HINT)
        self.hint.setObjectName('hint')
        self.hint.setWordWrap(True)
        self.hint.setContentsMargins(inset - 2, 0, inset, 0)     # the style sheet adds 2 px of padding
        outer.addWidget(self.hint)
        self._hint_timer = QTimer(self)
        self._hint_timer.setSingleShot(True)
        self._hint_timer.timeout.connect(self._restore_hint)

        self.editor.changed.connect(self._on_changed)
        self.editor.message.connect(self.show_message)
        self.editor.previewNote.connect(self.previewNote)
        self.editor.playRequested.connect(self.playRequested)
        self.palette_.picked.connect(self._on_ticks)
        self.palette_.restRequested.connect(self._on_rest)
        self.keyboard.keyClicked.connect(self._on_key)
        self.inspire.clicked.connect(self.inspireRequested)
        self.open_button.clicked.connect(self.openRequested)
        self.clear.clicked.connect(lambda: self.set_tokens([]))
        self.undo.clicked.connect(lambda: (self.state.undo(), self._refresh()))
        self.redo.clicked.connect(lambda: (self.state.redo(), self._refresh()))
        self.play.clicked.connect(self.playRequested)
        self._refresh()

    def _keyboard_row(self) -> QWidget:
        self.keyboard = PianoKeyboard()
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(10, 4, 10, 6)
        row.addWidget(self.keyboard)
        return holder

    # ----- API for the main window

    def set_vocabulary(self, vocabulary: Vocabulary, max_length: int):
        message = self.state.set_vocabulary(vocabulary, max_length)
        self.editor.set_vocabulary(vocabulary)
        self.palette_.set_vocabulary(vocabulary)
        self.keyboard.set_range(vocabulary)
        self._refresh()
        if message:
            self.show_message(message, True)

    def set_tokens(self, tokens: list[str]):
        message = self.state.set_tokens(tokens)
        self._refresh()
        if message:
            self.show_message(message, True)

    def tokens(self) -> list[str]:
        return list(self.state.tokens)

    def set_enabled_editing(self, enabled: bool):
        for widget in (self.editor, self.palette_, self.keyboard, self.inspire, self.open_button, self.clear,
                       self.undo, self.redo):
            widget.setEnabled(enabled)

    def show_message(self, text: str, error: bool = False):
        self.hint.setText(text)
        self.hint.setProperty('error', error)
        self.hint.style().unpolish(self.hint)
        self.hint.style().polish(self.hint)
        self._hint_timer.start(6000)

    # ----- reactions

    def _restore_hint(self):
        self.hint.setProperty('error', False)
        self.hint.style().unpolish(self.hint)
        self.hint.style().polish(self.hint)
        self.hint.setText(SELECTED_HINT if self.state.selected is not None else WRITING_HINT)

    def _on_ticks(self, ticks: int):
        error = self.state.set_ticks(ticks)
        if error:
            self.show_message(error, True)
        self.editor.setFocus()
        self._refresh()

    def _on_rest(self):
        state = self.state
        error = state.set_pitch(state.selected, None) if state.selected is not None else state.insert(None)
        if error:
            self.show_message(error, True)
        self.editor.setFocus()
        self._refresh()

    def _on_key(self, midi: int):
        state = self.state
        if state.selected is not None:
            error = state.set_pitch(state.selected, midi)
        else:
            error = state.insert(midi)
        if error:
            self.show_message(error, True)
        else:
            self.previewNote.emit(midi)
        self.editor.setFocus()
        self._refresh()

    def _on_changed(self):
        self._refresh(relayout=False)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        QTimer.singleShot(0, self.editor.relayout)

    def _refresh(self, relayout: bool = True):
        state = self.state
        if relayout:
            self.editor.relayout()
            self.editor.ensure_caret_visible()
        self.scroll.setFixedHeight(self.editor.sizeHint().height() + 12)
        vocabulary = state.vocabulary
        selected_note = decode(state.tokens[state.selected]) if state.selected is not None else None
        if vocabulary is not None:
            if selected_note is not None:
                self.palette_.sync(selected_note.ticks, selected_note.midi, selected=True)
                allowed = set(vocabulary.midis_for(selected_note.ticks))
                self.keyboard.set_state(allowed, selected_note.midi)
            else:
                self.palette_.sync(state.ticks)
                self.keyboard.set_state(set(vocabulary.midis_for(state.ticks)), None)
        count = len(state.tokens)
        self.count.setText(f'  {count} of {state.max_length} notes' if count else '')
        self.undo.setEnabled(state.can_undo)
        self.redo.setEnabled(state.can_redo)
        self.clear.setEnabled(bool(state.tokens))
        if not self._hint_timer.isActive():
            self.hint.setText(SELECTED_HINT if state.selected is not None else WRITING_HINT)
        self.changed.emit()


class PaperFrame(QWidget):
    """A sheet of laid paper on the desk (theme.paint_paper); its children sit on the paper."""
    MARGINS = (14, 12, 14, 14)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        inset = theme.PAPER_INSET
        theme.paint_paper(painter, QRectF(self.rect()).adjusted(inset, 2, -inset, -8))
