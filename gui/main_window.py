"""The main window: choose a model, write a seed phrase, compose, look at and listen to the result."""
import os
import random
import subprocess
import sys
import threading
from typing import Optional

from PySide6.QtCore import QSettings, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy,
                               QSlider, QSpinBox, QToolButton, QVBoxLayout, QWidget)

from gui import theme
from gui.models import (OUTPUT_DIR, Composition, LoadedModel, ModelFile, Settings, compose, find_models, load_model,
                        read_seed_file, write_files)
from gui.playback import BUILT_IN, DEFAULT_OUTPUT, MidiOut, Player, WaveOut
from gui.render import MusicFont
from gui.score_view import LIVE_INTERVAL, ScoreView
from gui.seed_editor import SeedPanel
from gui.vocab import decode

COLUMN_WIDTH = 1240 + theme.SCROLLBAR   # the music column at most: a page (and its scroll bar), not the whole screen
SMALL_SCREEN = 900            # screens lower than this (pixels) start with smaller staves, see _restore_settings
SECTION_PIXELS = 23           # headings in the sidebar
MUSIC_HEADING_PIXELS = 26     # "Seed phrase" and "Composition"
SETTINGS_VERSION = 2          # of what QSettings holds; see MainWindow._restore_settings
# The instrument line of a title page, in the Italian of Bach's own titles, by instrument folder.
ITALIAN_INSTRUMENTS = {'violin': 'Violino solo', 'viola': 'Viola sola', 'cello': 'Violoncello solo',
                       'violoncello': 'Violoncello solo', 'flute': 'Flauto traverso solo', 'oboe': 'Oboe solo'}


class LoadThread(QThread):
    """Loads a model in the background, so that the window stays responsive while the weights are read."""
    loaded = Signal(object)
    failed = Signal(str)

    def __init__(self, file: ModelFile, parent=None):
        super().__init__(parent)
        self.file = file

    def run(self):
        try:
            self.loaded.emit(load_model(self.file))
        except Exception as error:   # any failure is shown to the user instead of ending the program
            self.failed.emit(f'{type(error).__name__}: {error}')


class ComposeThread(QThread):
    """Composes in the background, then writes the files.

    The new tokens collect in `written`, where the window fetches them a few times a second. There is
    no signal per note on purpose: each one would wake the window's thread, which then takes Python's
    interpreter lock from this thread for a moment. Measured, those interruptions slowed the composing
    down more than everything the window does with the notes.
    """
    writing = Signal()             # every note is written; the files are being saved now
    done = Signal(object, str)     # the composition, and why its files could not be written ('' if they were)
    failed = Signal(str)

    def __init__(self, loaded: LoadedModel, seed: list[str], settings: Settings, folder: str, parent=None):
        super().__init__(parent)
        self.loaded, self.seed, self.settings, self.folder = loaded, seed, settings, folder
        self.written: list[str] = []       # the new tokens so far (appended by this thread, read by the window)
        self._stop = threading.Event()
        self._abandoned = False

    def stop(self):
        """Ends the composing early (the Stop button). What is written so far is kept and saved."""
        self._stop.set()

    def abandon(self):
        """Ends the composing and saves nothing (the window is closing). Once the files are being
        written this has no effect: they are finished."""
        self._abandoned = True
        self._stop.set()

    def run(self):
        try:
            composition = compose(self.loaded, self.seed, self.settings, self.written.append, self._stop.is_set)
        except Exception as error:   # any failure is shown to the user instead of ending the program
            self.failed.emit(f'{type(error).__name__}: {error}')
            return
        if self._abandoned:
            return
        self.writing.emit()
        problem = ''
        try:
            write_files(composition, self.folder)
        except Exception as error:   # a folder that is gone or write-protected must not cost the music
            problem = f'{type(error).__name__}: {error}'
        self.done.emit(composition, problem)


class OutputBox(QComboBox):
    """The list of sound outputs. It asks for the list again each time it opens, so that a synthesizer
    connected after the start shows up."""
    aboutToShow = Signal()

    def showPopup(self):
        self.aboutToShow.emit()
        super().showPopup()


class MainWindow(QMainWindow):
    def __init__(self, font: MusicFont):
        super().__init__()
        self.font_ = font
        self.settings = QSettings('bach21', 'gui')
        self.models: list[ModelFile] = find_models()
        self.loaded: Optional[LoadedModel] = None
        self.composition: Optional[Composition] = None
        self.load_thread: Optional[LoadThread] = None
        self.compose_thread: Optional[ComposeThread] = None
        self.player = Player(MidiOut(), WaveOut(), self)
        self.sound_problem = ''                           # why the chosen sound output is not playing
        self.audio_failed = False                         # the built-in synthesizer found no sound output
        self.playing_what: Optional[str] = None          # 'seed' or 'composition'
        self.output_dir = self.settings.value('output_dir', OUTPUT_DIR)
        self._written = 0                                 # new notes of the compose thread shown so far
        self._live_timer = QTimer(self)                   # fetches and shows its new notes while it composes
        self._live_timer.setInterval(LIVE_INTERVAL)
        self._live_timer.timeout.connect(self._show_new_notes)

        self.setWindowTitle('bach21')
        self.setMinimumSize(1060, 720)

        central = QWidget(objectName='central')
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_header())
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self._build_sidebar())
        body.addWidget(self._build_music(), 1)
        root.addLayout(body, 1)
        self.setCentralWidget(central)
        self.statusBar().showMessage('Looking for trained models…')

        self.player.position.connect(self._on_play_position)
        self.player.finished.connect(self._on_play_finished)
        self.player.failed.connect(self._on_play_failed)
        QShortcut(QKeySequence('Ctrl+Return'), self, activated=self._on_compose)
        QShortcut(QKeySequence('Ctrl+Enter'), self, activated=self._on_compose)

        self._restore_settings()
        self._open_output(self.settings.value('sound_output'))
        self._populate_models()

    # ----- building the window

    def _build_header(self) -> QWidget:
        header = QFrame(objectName='header')
        row = QHBoxLayout(header)
        row.setContentsMargins(22, 10, 22, 10)
        row.setSpacing(14)
        wordmark = QLabel('bach21')
        wordmark.setFont(theme.title_font(38))
        wordmark.setStyleSheet(f'color: {theme.GILT};')
        row.addWidget(wordmark)
        row.addSpacing(18)
        label = QLabel('Model')
        label.setObjectName('muted')
        row.addWidget(label)
        self.model_box = QComboBox()
        self.model_box.setMinimumWidth(230)
        self.model_box.currentIndexChanged.connect(self._on_model_chosen)
        row.addWidget(self.model_box)
        row.addSpacing(14)
        self.facts = QLabel('')
        self.facts.setObjectName('muted')
        self.facts.setTextFormat(Qt.TextFormat.RichText)
        row.addWidget(self.facts, 1)
        return header

    def _build_sidebar(self) -> QWidget:
        sidebar = QFrame(objectName='sidebar')
        sidebar.setFixedWidth(312)
        outer = QVBoxLayout(sidebar)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()                 # scrolls only when the window is too low for everything
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.viewport().setAutoFillBackground(False)
        inner = QWidget()
        inner.setAutoFillBackground(False)
        scroll.setWidget(inner)
        outer.addWidget(scroll)
        column = QVBoxLayout(inner)
        column.setContentsMargins(22, 22, 22, 18)
        column.setSpacing(6)

        title = QLabel('Compose')
        title.setFont(theme.heading_font(SECTION_PIXELS))
        column.addWidget(title)
        column.addSpacing(8)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)

        self.length_box = QSpinBox(minimum=8, maximum=4000, singleStep=50, value=Settings.length, suffix=' notes')
        self.length_box.setToolTip('How many notes (and rests) the model writes after your seed phrase')
        grid.addWidget(QLabel('Length'), 0, 0)
        grid.addWidget(self.length_box, 0, 1, 1, 2)

        self.variation_box = QSpinBox(minimum=1, maximum=999999, value=Settings.variation)
        self.variation_box.setToolTip('The same seed phrase, settings and variation number always give the same music')
        self.variation_box.setMinimumWidth(70)
        dice = QToolButton(text='Random', toolTip='Pick another variation number')
        dice.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        dice.clicked.connect(lambda: self.variation_box.setValue(random.randint(1, 999999)))
        grid.addWidget(QLabel('Variation'), 1, 0)
        grid.addWidget(self.variation_box, 1, 1)
        grid.addWidget(dice, 1, 2)

        self.tempo_box = QSpinBox(minimum=30, maximum=220, value=Settings.tempo, prefix='♩ = ')
        self.tempo_box.setToolTip('Quarter notes per minute, for playback and for the files')
        grid.addWidget(QLabel('Tempo'), 2, 0)
        grid.addWidget(self.tempo_box, 2, 1, 1, 2)
        column.addLayout(grid)
        column.addSpacing(12)

        self.melody = self._slider(column, 'Melody', 50, 130, 80,
                                   'Lower stays near the key, higher is bolder.')
        self.rhythm = self._slider(column, 'Rhythm', 50, 150, 100,
                                   'Lower repeats note values, higher varies them.')
        column.addSpacing(8)
        self.include_seed = QCheckBox('Put the seed phrase in the files')
        self.include_seed.setChecked(True)
        column.addWidget(self.include_seed)
        column.addSpacing(14)

        self.compose_button = QPushButton('Compose', objectName='primary')
        self.compose_button.setFont(theme.ui_font(19, weight=QFont.Weight.DemiBold))
        self.compose_button.setToolTip('Let the model continue your seed phrase (Ctrl+Enter)')
        self.compose_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.compose_button.clicked.connect(self._on_compose)
        self.compose_button.setEnabled(False)
        column.addWidget(self.compose_button)
        self.progress = QProgressBar(textVisible=False)
        self.progress.setFixedHeight(2)
        column.addWidget(self.progress)
        self.progress_label = QLabel('')
        self.progress_label.setObjectName('muted')
        column.addWidget(self.progress_label)

        column.addSpacing(14)
        column.addWidget(QFrame(objectName='rule'))
        column.addSpacing(10)

        files = QLabel('Files')
        files.setFont(theme.heading_font(SECTION_PIXELS))
        column.addWidget(files)
        self.folder_label = QLabel('')
        self.folder_label.setObjectName('muted')
        self.folder_label.setWordWrap(True)
        column.addWidget(self.folder_label)
        change = QPushButton('Change folder…', objectName='link')
        change.clicked.connect(self._choose_folder)
        column.addWidget(change)
        column.addSpacing(6)
        self.file_label = QLabel('Nothing composed yet.')
        column.addWidget(self.file_label)
        self.open_midi = QPushButton('Open the MIDI file', objectName='link')
        self.open_xml = QPushButton('Open the MusicXML file', objectName='link')
        self.show_file = QPushButton('Show in folder', objectName='link')
        for button in (self.open_midi, self.open_xml, self.show_file):
            button.setEnabled(False)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            column.addWidget(button)
        self.open_midi.clicked.connect(lambda: self._open_file('midi'))
        self.open_xml.clicked.connect(lambda: self._open_file('musicxml'))
        self.show_file.clicked.connect(self._show_in_folder)

        column.addSpacing(14)
        column.addWidget(QFrame(objectName='rule'))
        column.addSpacing(10)
        sound = QLabel('Sound')
        sound.setFont(theme.heading_font(SECTION_PIXELS))
        column.addWidget(sound)
        self.output_box = OutputBox()
        self.output_box.setToolTip('What plays the notes: the built-in violin sound, or a MIDI output '
                                   '(Windows default is the MIDI synthesizer of Windows)')
        self.output_box.aboutToShow.connect(self._list_outputs)
        self.output_box.activated.connect(self._on_output_chosen)
        column.addWidget(self.output_box)
        self.output_label = QLabel('')
        self.output_label.setObjectName('muted')
        self.output_label.setWordWrap(True)
        column.addWidget(self.output_label)
        column.addStretch(1)
        self._update_folder_label()
        return sidebar

    def _slider(self, column: QVBoxLayout, name: str, low: int, high: int, value: int, tip: str) -> QSlider:
        row = QHBoxLayout()
        label = QLabel(name)
        row.addWidget(label)
        row.addStretch(1)
        shown = QLabel(f'{value / 100:.2f}')
        shown.setObjectName('muted')
        row.addWidget(shown)
        column.addLayout(row)
        slider = QSlider(Qt.Orientation.Horizontal, minimum=low, maximum=high, value=value)
        slider.setToolTip(f'Temperature. {tip}')
        slider.valueChanged.connect(lambda v: shown.setText(f'{v / 100:.2f}'))
        column.addWidget(slider)
        caption = QLabel(tip)
        caption.setObjectName('caption')
        caption.setWordWrap(True)
        caption.setFont(theme.ui_font(14, italic=True))
        column.addWidget(caption)
        column.addSpacing(8)
        return slider

    def _build_music(self) -> QWidget:
        """The seed phrase editor above the composition, both in a column in the middle of the desk.
        The editor is as high as its staff and keyboard need; the composition gets all the rest."""
        music = QWidget()
        rows = QVBoxLayout(music)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(8)

        top = QWidget()
        top.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)   # never higher than needed
        top_layout = QHBoxLayout(top)
        top_layout.setContentsMargins(24, 18, 24, 6)
        self.seed_panel = SeedPanel(self.font_)
        self.seed_panel.setMaximumWidth(COLUMN_WIDTH)
        self.seed_panel.playRequested.connect(self._play_seed)
        self.seed_panel.previewNote.connect(self.player.preview)
        self.seed_panel.inspireRequested.connect(self._inspire)
        self.seed_panel.openRequested.connect(self._open_seed)
        self.seed_panel.changed.connect(self._update_compose_state)
        top_layout.addStretch(1)
        top_layout.addWidget(self.seed_panel, 100)
        top_layout.addStretch(1)
        rows.addWidget(top)

        bottom = QWidget()
        centre = QHBoxLayout(bottom)
        centre.setContentsMargins(24, 10, 24, 0)
        column = QWidget()
        column.setMaximumWidth(COLUMN_WIDTH)
        centre.addStretch(1)
        centre.addWidget(column, 100)
        centre.addStretch(1)
        bottom_layout = QVBoxLayout(column)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(6)
        row = QHBoxLayout()
        row.setContentsMargins(theme.PAPER_INSET, 0, theme.PAPER_INSET + theme.SCROLLBAR, 0)   # as wide as the paper
        heading = QLabel('Composition')
        heading.setFont(theme.heading_font(MUSIC_HEADING_PIXELS))
        row.addWidget(heading)
        self.summary = QLabel('')
        self.summary.setObjectName('muted')
        row.addWidget(self.summary, 0, Qt.AlignmentFlag.AlignBottom)
        row.addStretch(1)
        self.play_button = QToolButton(text='▶  Play')
        self.play_button.setToolTip('Play the composition, from the clicked note if you clicked one')
        self.play_button.clicked.connect(self._toggle_play_composition)
        self.reuse_button = QToolButton(text='Use the ending as seed phrase')
        self.reuse_button.setToolTip('Copy the last bars into the seed phrase, to compose what comes next')
        self.reuse_button.clicked.connect(self._reuse_ending)
        for button in (self.play_button, self.reuse_button):
            button.setEnabled(False)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            row.addWidget(button)
        bottom_layout.addLayout(row)
        self.score = ScoreView(self.font_)
        self.score.noteDoubleClicked.connect(self._play_from)
        bottom_layout.addWidget(self.score, 1)
        rows.addWidget(bottom, 1)
        return music

    # ----- models

    def _populate_models(self):
        self.model_box.blockSignals(True)
        self.model_box.clear()
        for model in self.models:
            self.model_box.addItem(model.label, model)
        self.model_box.blockSignals(False)
        if not self.models:
            self.statusBar().showMessage('No trained model found. Run "step 2 - train_bach_violin.bat" '
                                         '(or train.py) first.')
            self.facts.setText('No trained model in bach21data yet.')
            self.seed_panel.set_enabled_editing(False)
            return
        # The model chosen last time, remembered by its key (earlier versions remembered its path).
        remembered = self.settings.value('model', '')
        index = next((i for i, m in enumerate(self.models) if remembered in (m.key, m.path)), 0)
        self.model_box.setCurrentIndex(index)
        self._on_model_chosen(index)

    def _on_model_chosen(self, index: int):
        if index < 0 or index >= len(self.models):
            return
        if self.load_thread is not None and self.load_thread.isRunning():
            QTimer.singleShot(150, lambda: self._on_model_chosen(self.model_box.currentIndex()))
            return
        model = self.models[index]
        self.loaded = None
        self._update_compose_state()
        self.facts.setText('Loading the model…')
        self.statusBar().showMessage(f'Loading {model.label}…')
        self.model_box.setEnabled(False)
        self.load_thread = LoadThread(model, self)
        self.load_thread.loaded.connect(self._on_model_loaded)
        self.load_thread.failed.connect(self._on_model_failed)
        self.load_thread.start()

    def _on_model_loaded(self, loaded: LoadedModel):
        self.loaded = loaded
        self.model_box.setEnabled(True)
        vocabulary = loaded.vocabulary
        low, high = vocabulary.spelling[vocabulary.midis[0]].label, vocabulary.spelling[vocabulary.midis[-1]].label
        loss = f'held-out loss <b style="color:{theme.TEXT}">{loaded.held_out_loss:.3f}</b>' \
            if loaded.held_out_loss is not None else 'no training log'
        self.facts.setText(
            f'Knows <b style="color:{theme.TEXT}">{len(vocabulary)}</b> notes from {low} to {high}'
            f'&nbsp;&nbsp;&nbsp;&nbsp;{loss}&nbsp;&nbsp;&nbsp;&nbsp;'
            f'<b style="color:{theme.TEXT}">{loaded.weights:,}</b> weights'
            f'&nbsp;&nbsp;&nbsp;&nbsp;looks back <b style="color:{theme.TEXT}">{loaded.context}</b> notes')
        self.settings.setValue('model', loaded.file.key)
        self.seed_panel.set_enabled_editing(True)
        self.seed_panel.set_vocabulary(vocabulary, loaded.context)
        if not self.seed_panel.tokens():
            remembered = self.settings.value('seed', '')
            tokens = [t for t in str(remembered).split() if t in vocabulary]
            self.seed_panel.set_tokens(tokens or loaded.corpus_phrase(16, random.Random(21), flowing=True))
        self.statusBar().showMessage(f'{loaded.file.label} is ready.', 5000)
        self._update_compose_state()

    def _on_model_failed(self, message: str):
        self.model_box.setEnabled(True)
        self.facts.setText('This model could not be loaded.')
        self.statusBar().showMessage('Loading failed.')
        QMessageBox.warning(self, 'bach21', f'The model could not be loaded.\n\n{message}\n\n'
                            'If config.ini changed since the model was trained, train it again with --retrain.')

    # ----- composing

    def _current_settings(self) -> Settings:
        return Settings(length=self.length_box.value(), variation=self.variation_box.value(),
                        temperature=self.melody.value() / 100, rhythm_temperature=self.rhythm.value() / 100,
                        tempo=self.tempo_box.value(), include_seed=self.include_seed.isChecked())

    def _update_compose_state(self):
        composing = self.compose_thread is not None and self.compose_thread.isRunning()
        ready = self.loaded is not None and bool(self.seed_panel.tokens())
        self.compose_button.setEnabled(composing or ready)
        if not composing:
            if self.loaded is None:
                self.compose_button.setToolTip('Waiting for the model to load')
            elif not self.seed_panel.tokens():
                self.compose_button.setToolTip('Write at least one note in the seed phrase first')
            else:
                self.compose_button.setToolTip('Let the model continue your seed phrase (Ctrl+Enter)')

    def _on_compose(self):
        if self.compose_thread is not None and self.compose_thread.isRunning():
            self.compose_thread.stop()
            self.compose_button.setEnabled(False)
            self.progress_label.setText('Stopping…')
            return
        seed = self.seed_panel.tokens()
        if self.loaded is None or not seed:
            return
        self.player.stop()
        self.composition = None       # the paper shows the new piece from now on, not the previous one
        settings = self._current_settings()
        file = self.loaded.file
        self.score.set_score([decode(t) for t in seed], len(seed), f'Fantasia No. {settings.variation}',
                             self._subtitle(file), f'bach21, after {file.composer_name}', settings.tempo,
                             clef=self.seed_panel.editor.clef)      # the clef of the seed staff
        self.score.start_live()
        self._written = 0
        self.progress.setRange(0, settings.length)
        self.progress.setValue(0)
        self.progress_label.setText(f'Writing note 0 of {settings.length}')
        self.summary.setText('')
        self.file_label.setText('Saved when the music is written.')
        self.file_label.setToolTip('')
        for widget in (self.play_button, self.reuse_button, self.open_midi, self.open_xml, self.show_file,
                       self.model_box):
            widget.setEnabled(False)
        self.compose_button.setText('Stop')
        self.compose_button.setProperty('stopping', True)
        self.compose_button.style().unpolish(self.compose_button)
        self.compose_button.style().polish(self.compose_button)
        self.settings.setValue('seed', ' '.join(seed))
        self.compose_thread = ComposeThread(self.loaded, seed, settings, self.output_dir, self)
        self.compose_thread.writing.connect(self._on_writing_files)
        self.compose_thread.done.connect(self._on_composed)
        self.compose_thread.failed.connect(self._on_compose_failed)
        self.compose_thread.finished.connect(self._compose_finished)
        self.compose_thread.start()
        self._live_timer.start()
        self.statusBar().showMessage('Composing…')

    @staticmethod
    def _subtitle(file: ModelFile) -> str:
        """The instrument line of the title, worded like Bach's own titles ("Sei Solo à Violino senza
        Basso accompagnato", "Suites à Violoncello Solo senza Basso") where the instrument allows."""
        italian = ITALIAN_INSTRUMENTS.get(file.folder)
        if italian:
            return f'à {italian}, senza Basso'
        if file.folder == 'all':
            return 'for any instrument'
        return f'for solo {file.folder}'

    def _show_new_notes(self):
        """Puts the notes the model has written since the last call on the paper, and counts them."""
        if self.compose_thread is None:
            return
        new = self.compose_thread.written[self._written:]
        if not new:
            return
        self._written += len(new)
        self.score.add_live([decode(token) for token in new])
        self.progress.setValue(self._written)
        self.progress_label.setText(f'Writing note {self._written} of {self.progress.maximum()}')

    def _on_writing_files(self):
        """Every note is written; saving a long piece takes a few more seconds."""
        self._live_timer.stop()
        self._show_new_notes()
        self.compose_button.setEnabled(False)      # nothing is left to stop
        self.progress_label.setText('Saving the files…')
        self.statusBar().showMessage('Saving the files…')

    def _on_composed(self, composition: Composition, problem: str):
        """The piece is finished (or was stopped). problem says why its files could not be written, if so."""
        self.composition = composition
        self._show_new_notes()
        self.score.stop_live()
        bars = sum(decode(t).ticks for t in composition.tokens) / 32
        stopped = ' (stopped early)' if composition.stopped else ''
        self.summary.setText(f'  {len(composition.seed)} notes of yours and {len(composition.generated)} new{stopped}, '
                             f'about {bars:.0f} bars')
        self.progress.setValue(self.progress.maximum() if not composition.stopped else self._written)
        self.progress_label.setText(f'Done: {len(composition.generated)} new notes.')
        if problem:
            # The music is there to look at and to play; only the files are missing.
            self.file_label.setText('Not saved.')
            self.file_label.setToolTip(problem)
            self.statusBar().showMessage('The files could not be saved.', 8000)
            QMessageBox.warning(self, 'bach21', 'The music is written, but its files could not be saved in\n'
                                f'{os.path.normpath(self.output_dir)}\n\n{problem}\n\n'
                                'Choose another folder under Files and press Compose again: the same seed phrase, '
                                'settings and variation give the same piece.')
            return
        name = os.path.splitext(os.path.basename(composition.files['midi']))[0]
        self.file_label.setText(self.file_label.fontMetrics().elidedText(name, Qt.TextElideMode.ElideMiddle, 240))
        self.file_label.setToolTip('\n'.join(composition.files.values()))
        folder = os.path.dirname(composition.files['midi'])
        self.statusBar().showMessage(f'Saved the MIDI, MusicXML and JSON files in {folder}', 8000)

    def _on_compose_failed(self, message: str):
        self._show_new_notes()
        self.score.stop_live()
        self.progress_label.setText('Composing failed.')
        self.file_label.setText('Nothing composed yet.')
        self.statusBar().clearMessage()
        QMessageBox.warning(self, 'bach21', f'Composing failed.\n\n{message}')

    def _compose_finished(self):
        """The compose thread has ended, whichever way: the window is back to its resting state."""
        self._live_timer.stop()
        self.compose_button.setText('Compose')
        self.compose_button.setProperty('stopping', False)
        self.compose_button.style().unpolish(self.compose_button)
        self.compose_button.style().polish(self.compose_button)
        self.model_box.setEnabled(True)
        composed = self.composition is not None
        saved = composed and bool(self.composition.files)
        for widget in (self.open_midi, self.open_xml, self.show_file):
            widget.setEnabled(saved)
        self.reuse_button.setEnabled(composed)
        self._update_play_buttons()
        self._update_compose_state()

    # ----- playback

    def _play_seed(self):
        """Play button of the seed phrase (and Space in the editor): plays it, or stops what is playing."""
        if self.player.playing:
            was = self.playing_what
            self.player.stop()
            if was == 'seed':
                return
        notes = self.seed_panel.state.notes()
        if not notes:
            return
        if not self.player.available:
            self.statusBar().showMessage(self._no_output_text(), 8000)
            return
        self.playing_what = 'seed'
        self.seed_panel.play.setText('■  Stop')
        self.player.play(notes, 0, self.tempo_box.value())
        self._after_play_started()

    def _toggle_play_composition(self):
        """Play button of the composition: plays from the clicked note (or the start), or stops."""
        if self.player.playing and self.playing_what == 'composition':
            self.player.stop()
            return
        self._play_from(self.score.page.selected or 0)

    def _play_from(self, start: int):
        """Plays the composition from note `start` (a double-click on the paper, or the Play button).
        Not while it is still being written: there is no composition to play until it is finished."""
        if self.composition is None or not self.player.available:
            return
        self.player.stop()
        self.playing_what = 'composition'
        self.play_button.setText('■  Stop')
        self.player.play([decode(t) for t in self.composition.tokens], start, self.composition.settings.tempo)
        self._after_play_started()

    def _after_play_started(self):
        """Once the sound output works again, the earlier complaint about it goes."""
        if self.player.playing and self.audio_failed:
            self.audio_failed, self.sound_problem = False, ''
            self._show_output_state()

    def _on_play_position(self, index: int):
        if self.playing_what == 'composition':
            self.score.show_playing(index)
        elif self.playing_what == 'seed':
            self.seed_panel.editor.playing = index
            self.seed_panel.editor.update()

    def _on_play_finished(self):
        self.score.show_playing(None)
        self.seed_panel.editor.playing = None
        self.seed_panel.editor.update()
        self.play_button.setText('▶  Play')
        self.seed_panel.play.setText('▶  Play')
        self.playing_what = None

    def _on_play_failed(self, error: str):
        """The output refused to play. A MIDI output (for example an unplugged USB synthesizer) gives way
        to the built-in synthesizer; if that fails too (no sound output), the line under Sound says why."""
        self._on_play_finished()
        if not self.player.builtin:
            self.player.midi.close()
            self.player.builtin = True
            self.sound_problem = f'{error} Switched to the built-in synthesizer.'
        else:
            self.sound_problem = f'{error} Check the sound output of Windows, then press Play again.'
            self.audio_failed = True
        self._show_output_state()
        self.statusBar().showMessage(error, 10000)

    # ----- sound output

    def _list_outputs(self):
        """Fills the Sound list: the built-in synthesizer, then the MIDI outputs Windows lists now."""
        midi = self.player.midi
        if self.player.audio.supported:
            names = [BUILT_IN] + [name for name, _, _ in midi.outputs()]
        else:
            names = ['Not available here']
        current = BUILT_IN if self.player.builtin else midi.name
        self.output_box.blockSignals(True)
        self.output_box.clear()
        self.output_box.addItems(names)
        if current in names:
            self.output_box.setCurrentText(current)
        self.output_box.blockSignals(False)

    def _open_output(self, name: Optional[str]):
        """Plays from now on through the output called name: BUILT_IN (also for None) or a MIDI output.
        A MIDI output that cannot be opened gives way to the built-in synthesizer, and the reason shows."""
        self.player.stop()
        self.player.midi.close()
        self.sound_problem, self.audio_failed = '', False
        self.player.builtin = not name or name == BUILT_IN
        if not self.player.builtin and not self.player.midi.open(name):
            self.player.builtin = True
            self.sound_problem = f'{self.player.midi.error} Playing through the built-in synthesizer instead.'
        self._show_output_state()

    def _on_output_chosen(self, index: int):
        name = self.output_box.itemText(index)
        self.settings.setValue('sound_output', name)
        self._open_output(name)
        self.player.preview(67)              # a G, so the choice can be heard at once

    def _show_output_state(self):
        self._list_outputs()
        self.output_box.setEnabled(self.player.audio.supported)
        if not self.player.audio.supported:
            text = 'Live playback needs Windows. Here, open the MIDI file instead.'
        elif self.sound_problem:
            text = self.sound_problem
        elif self.player.builtin:
            text = 'Plays a violin sound through your speakers.'
        elif self.player.midi.name == DEFAULT_OUTPUT:
            text = 'Sends the notes to the MIDI synthesizer of Windows.'
        else:
            text = f'Sends the notes to {self.player.midi.name}.'
        self.output_label.setText(text)
        self.output_label.setToolTip(text)
        self._update_play_buttons()

    def _no_output_text(self) -> str:
        return 'Live playback needs Windows. Open the MIDI file instead.'

    def _update_play_buttons(self):
        """Enables the two Play buttons when they can work: with a sound output (which needs Windows; the
        tooltips say so where there is none), and for the composition once there is a finished one."""
        available = self.player.available
        has = self.composition is not None
        running = self.compose_thread is not None and self.compose_thread.isRunning()
        self.seed_panel.play.setEnabled(available)
        self.seed_panel.play.setToolTip('Play the seed phrase (Space)' if available else self._no_output_text())
        self.play_button.setEnabled(has and available and not running)
        self.play_button.setToolTip('Play the composition, from the clicked note if you clicked one'
                                    if available else self._no_output_text())

    # ----- seed phrase helpers

    def _inspire(self):
        if self.loaded is None:
            return
        phrase = self.loaded.corpus_phrase(16)
        if phrase:
            self.seed_panel.set_tokens(phrase)
            self.seed_panel.show_message('A phrase of real music from the training data. Edit it, or press Compose.')

    def _open_seed(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Open a seed phrase', self.output_dir,
                                              'Compositions and token files (*.json *.txt);;All files (*)')
        if not path:
            return
        try:
            tokens = read_seed_file(path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, 'bach21', f'Could not read {path}.\n\n{error}')
            return
        if self.loaded is not None and not any(token in self.loaded.vocabulary for token in tokens):
            # Not a file of notes, or notes of another model: keep the phrase that is there.
            QMessageBox.warning(self, 'bach21', f'{os.path.basename(path)} holds no notes that '
                                f'{self.loaded.file.label} knows, so the seed phrase stays as it is.')
            return
        self.seed_panel.set_tokens(tokens)

    def _reuse_ending(self):
        if self.composition is None:
            return
        tokens = self.composition.tokens
        # About the last two bars, and never more than the model looks back.
        ending, ticks = [], 0
        for token in reversed(tokens):
            if ticks >= 64 or len(ending) >= (self.loaded.context if self.loaded else 128):
                break
            ending.insert(0, token)
            ticks += decode(token).ticks
        self.seed_panel.set_tokens(ending)
        self.seed_panel.show_message('The ending of the composition is now the seed phrase. '
                                     'Press Compose to write what comes next.')

    # ----- files

    def _update_folder_label(self):
        folder = os.path.normpath(self.output_dir)
        shown = folder if len(folder) < 60 else '…' + folder[-57:]
        self.folder_label.setText(shown)
        self.folder_label.setToolTip(folder)

    def _choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, 'Folder for the composed files', self.output_dir)
        if folder:
            self.output_dir = folder
            self.settings.setValue('output_dir', folder)
            self._update_folder_label()

    def _open_file(self, kind: str):
        if self.composition and kind in self.composition.files:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.composition.files[kind]))

    def _show_in_folder(self):
        if not self.composition or 'midi' not in self.composition.files:
            return
        path = self.composition.files['midi']
        if sys.platform == 'win32':
            subprocess.Popen(f'explorer /select,"{os.path.normpath(path)}"')   # opens the folder, file selected
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(path)))

    # ----- window state

    def _restore_settings(self):
        # The window opens maximized (app.main); this is the size and place it gets when restored.
        geometry = self.settings.value('geometry')
        if geometry is not None:
            self.restoreGeometry(geometry)
        else:
            self.resize(1440, 920)
        # Settings saved before the default length became 1000 hold the old default, 500, whether it was
        # chosen or not. Forget it once; from then on 500 is remembered like any other length.
        if (self._remembered('settings_version') or 1) < SETTINGS_VERSION:
            if self._remembered('length') == 500:
                self.settings.remove('length')
            self.settings.setValue('settings_version', SETTINGS_VERSION)
        for control, key in ((self.length_box, 'length'), (self.tempo_box, 'tempo'), (self.variation_box, 'variation'),
                             (self.melody, 'melody'), (self.rhythm, 'rhythm')):
            value = self._remembered(key)
            if value is not None:
                control.setValue(value)       # spin boxes and sliders keep it within their range
        include = self.settings.value('include_seed')
        if include is not None:
            self.include_seed.setChecked(str(include).lower() in ('true', '1'))
        # The size of the staves (Ctrl + mouse wheel) is remembered too. Without a remembered size, a low
        # screen starts with a smaller seed staff, which leaves more of the window to the composition.
        screen = self.screen().availableGeometry().height() if self.screen() else SMALL_SCREEN
        seed_zoom = self._remembered('seed_zoom', float) or (8.0 if screen < SMALL_SCREEN else None)
        if seed_zoom:
            self.seed_panel.editor.set_zoom(seed_zoom)
        score_zoom = self._remembered('score_zoom', float)
        if score_zoom:
            self.score.page.set_zoom(score_zoom)

    def _remembered(self, key: str, kind: type = int):
        """A number from the saved settings (a whole number unless kind is float), or None if it is not
        there or is not a number."""
        try:
            return kind(self.settings.value(key))
        except (TypeError, ValueError):
            return None

    def closeEvent(self, event):
        self.player.stop()
        self.player.midi.close()
        self.settings.setValue('geometry', self.saveGeometry())
        self.settings.setValue('length', self.length_box.value())
        self.settings.setValue('tempo', self.tempo_box.value())
        self.settings.setValue('variation', self.variation_box.value())
        self.settings.setValue('melody', self.melody.value())
        self.settings.setValue('rhythm', self.rhythm.value())
        self.settings.setValue('include_seed', self.include_seed.isChecked())
        self.settings.setValue('seed_zoom', self.seed_panel.editor.sp)
        self.settings.setValue('score_zoom', self.score.page.sp)
        if self.seed_panel.tokens():
            self.settings.setValue('seed', ' '.join(self.seed_panel.tokens()))
        # Background work must have ended before the window, which owns the threads, is destroyed. The
        # window is hidden first, so closing feels immediate: composing stops within a note and nothing
        # is saved, but files that are already being written (a few seconds for a long piece) are finished.
        self.hide()
        if self.compose_thread is not None and self.compose_thread.isRunning():
            self.compose_thread.abandon()
            self.compose_thread.wait()
        if self.load_thread is not None and self.load_thread.isRunning():
            self.load_thread.wait()
        super().closeEvent(event)

    def sizeHint(self) -> QSize:
        return QSize(1440, 920)
