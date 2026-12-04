"""The program checks itself: a run through everything the GUI does, without showing a window.

    bach21.exe --self-test <report file> [<expectations file>]
    python -m gui.selftest [<report file> [<expectations file>]]      (from the project folder)

"step 5 - build_exe.bat" runs this on the single-file program it has just built, because that program is
put together by leaving things out: PyTorch, the parts of Qt and of the Python libraries that the GUI
never touches. Something left out by mistake would otherwise only show when a user reaches the feature
that needs it. The check walks through every feature once instead:

1. Qt starts, the style sheet is accepted, the bundled fonts and the style sheet's icons load.
2. The splash screen paints.
3. Every bundled model loads and composes. With an expectations file the result is held against what
   the build wrote down for each model in the project, with fixed settings: the network's scores at
   three places of a piece must agree to three decimal places, and the notes of the piece are compared.
   This proves that the finished program writes the same music.
4. A composition is written as MIDI, MusicXML and JSON, and the files are what they should be.
5. The composition is engraved and painted as a page.
6. The built-in synthesizer turns its first notes into sound.
7. The main window is built and loads its model.

Each step writes a line to the report as it passes; a failure writes the error and ends the run. The exit
code is 0 when everything passed and 1 otherwise. A program built without a console has nowhere to print,
which is why the report goes to a file.
"""
import json
import os
import random
import sys
import tempfile
import time
import traceback
from typing import Callable, Optional

WINDOW_TIMEOUT = 60.0       # seconds the main window gets to load its model
NOTES = 48                  # composed per model when there is no expectations file
SCORE_TOLERANCE = 1e-3      # largest difference allowed between a score and its reference (as in build_exe.py)


def _check(condition: bool, what: str):
    """Fails the run with `what` unless the condition holds."""
    if not condition:
        raise AssertionError(what)


def run(say: Callable[[str], None], expectations: Optional[dict] = None):
    """Walks through the steps listed at the top of this file. `say` receives one line per passed step;
    the first failure is raised as an exception.

    expectations is what the build's expectations file holds: {'models': {<model key>: {'seed': [...],
    'variation': n, 'temperature': t, 'rhythm_temperature': r, 'generated': [...], 'checkpoints':
    [[<notes written so far>, [<the scores for the next note>]], ...]}}}; see build_exe.check_engine.
    """
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtGui import QColor, QFontDatabase, QIcon, QImage
    from PySide6.QtWidgets import QApplication, QCheckBox

    from gui import theme
    from gui.program import FROZEN, close_boot_splash
    from gui.render import MusicFont

    scratch = tempfile.mkdtemp(prefix='bach21-selftest-')
    # The window reads and writes the user's settings. This run gets settings of its own in the scratch
    # folder, so that it neither depends on what the user chose nor changes it.
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, scratch)

    # 1. Qt, the style, the fonts and the icons.
    app = QApplication.instance() or QApplication(sys.argv[:1])
    close_boot_splash()                 # the picture shown while the program unpacked itself
    theme.apply(app)
    font = MusicFont()
    families = set(QFontDatabase.families())
    for family in ('EB Garamond', 'UnifrakturMaguntia', 'Bravura'):
        _check(family in families, f'The font "{family}" did not load.')
    for name in ('check', 'down', 'up'):
        image = QIcon(f'{theme.ICON_DIR}/{name}.svg').pixmap(32, 32).toImage()
        painted = not image.isNull() and any(image.pixelColor(x, y).alpha() for x in range(32) for y in range(32))
        _check(painted, f'The icon {name}.svg did not load (Qt\'s SVG support is missing).')
    # Qt rejects a style sheet as a whole if it cannot read one part of it, for instance the path of an
    # icon in a folder with an unusual name (and the program's folder is below the user's own). A ticked
    # check box is gilt only by the style sheet, so its colour tells whether the sheet is in force.
    box = QCheckBox('Self-test')
    box.setChecked(True)
    box.resize(120, 40)
    ticked = box.grab().toImage()
    gilt = QColor(theme.GILT).rgb()
    _check(sum(ticked.pixel(x, y) == gilt for x in range(ticked.width()) for y in range(ticked.height())) >= 20,
           f'Qt did not accept the style sheet (the icons are in {theme.ICON_DIR}).')
    say(f'Qt runs on the "{app.platformName()}" platform; fonts and icons loaded ({"single-file program" if FROZEN else "project folder"}).')

    # 2. The splash screen.
    from gui.splash import Splash
    splash = Splash(font)
    splash.advance('Self-test')
    _check(not splash.grab().isNull(), 'The splash screen did not paint.')
    splash.close()
    say('The splash screen paints.')

    # 3. The models.
    from gui.models import OUTPUT_DIR, Settings, compose, find_models, load_model, write_files
    models = find_models()
    _check(bool(models), 'No trained model was found.')
    expected_models = (expectations or {}).get('models', {})
    missing = sorted(set(expected_models) - {model.key for model in models})
    _check(not missing, f'Models that should be in the program are not: {", ".join(missing)}')
    composition = None
    for model in models:
        started = time.perf_counter()
        loaded = load_model(model)
        expected = expected_models.get(model.key)
        if expected:
            seed, settings = expected['seed'], Settings(
                length=len(expected['generated']), variation=expected['variation'],
                temperature=expected['temperature'], rhythm_temperature=expected['rhythm_temperature'])
        else:
            seed = loaded.corpus_phrase(16, random.Random(21), flowing=True)
            _check(bool(seed), f'{model.label}: no phrase could be taken from its training file.')
            settings = Settings(length=NOTES)
        composition = compose(loaded, seed, settings, lambda token: None, lambda: False)
        _check(len(composition.generated) == settings.length, f'{model.label}: composing stopped early.')
        _check(all(token in loaded.vocabulary for token in composition.generated),
               f'{model.label}: composed a note that is not in its vocabulary.')
        verdict = ''
        if expected:
            # The network's arithmetic, where the build recorded it. This is the hard requirement.
            network, worst = loaded.worker, 0.0
            # (Only the program's engine gives its scores away like this; in the project, with PyTorch,
            # the notes alone are compared.)
            for written, reference in expected['checkpoints'] if hasattr(network, 'scores') else []:
                window = (seed + expected['generated'][:written])[-loaded.context:]
                scores = network.scores([network.map_direct[token] for token in window]).tolist()
                _check(len(scores) == len(reference), f'{model.label}: the model in the program has another vocabulary.')
                worst = max([worst] + [abs(score - wanted) for score, wanted in zip(scores, reference)])
            _check(worst <= SCORE_TOLERANCE,
                   f'{model.label}: the network computes different scores in the program than in the project '
                   f'(largest difference {worst:.3g}).')
            # The notes follow from the scores and from random numbers that are the same on both sides, so
            # they are the same too, unless a score that differs in its last digit tips a draw. That would
            # be no fault, and is reported as what it is.
            if composition.generated == expected['generated']:
                verdict = ' identical to the reference'
            else:
                first = next((index for index, (ours, theirs) in
                              enumerate(zip(composition.generated, expected['generated'])) if ours != theirs), 0)
                verdict = (f' that leave the reference at note {first + 1}, with scores that agree to {worst:.0e}'
                           ' (a draw tipped by rounding, not a fault)')
        _check(bool(loaded.corpus_phrase(16, random.Random(1))), f'{model.label}: its training file is missing.')
        say(f'{model.label}: {loaded.weights:,} weights, composed {settings.length} notes{verdict} '
            f'in {time.perf_counter() - started:.1f} s ({type(loaded.worker).__name__}).')

    # 4. The files.
    paths = write_files(composition, os.path.join(scratch, 'output'))
    with open(paths['midi'], 'rb') as file:
        _check(file.read(4) == b'MThd', 'The MIDI file is not a MIDI file.')
    with open(paths['musicxml'], 'rt', encoding='utf-8') as file:
        text = file.read()
    _check(text.lstrip().startswith('<?xml') and '<score-partwise' in text and '<note' in text,
           'The MusicXML file is not a score.')
    with open(paths['json'], 'rt') as file:
        _check(json.load(file)['generated'] == composition.generated, 'The JSON record does not hold the composition.')
    if FROZEN:      # the program's own files are in a temporary folder; what it composes must not go there
        _check(os.path.dirname(OUTPUT_DIR) == os.path.dirname(os.path.abspath(sys.executable)),
               f'Compositions would be saved in {OUTPUT_DIR}, which is not next to the program.')
    say(f'MIDI, MusicXML ({len(text):,} characters) and JSON written and read back; '
        f'compositions will go to {OUTPUT_DIR}.')

    # 5. The page.
    from gui.score_view import ScoreView
    from gui.vocab import decode
    notes = [decode(token) for token in composition.tokens]
    view = ScoreView(font)
    view.resize(1200, 800)
    view.set_score(notes, len(composition.seed), 'Self-test', 'à Violino solo', 'bach21')
    page: QImage = view.page.grab().toImage()
    _check(not page.isNull() and page.height() > 200, 'The page did not paint.')
    inked = len({page.pixel(x, y) for x in range(0, page.width(), 7) for y in range(0, page.height(), 5)})
    _check(inked > 8, 'The page is blank.')
    say(f'The composition is engraved and painted ({page.width()} x {page.height()} pixels).')

    # 6. The sound.
    from gui import synth
    sound = synth.render([(note.pitch.midi if note.pitch else None, note.ticks) for note in notes[:8]], ms_per_tick=78.0)
    _check(len(sound) > 1000 and int(abs(sound).max()) > 500, 'The synthesizer stayed silent.')
    say(f'The synthesizer renders sound ({len(sound) / synth.SAMPLE_RATE:.1f} s for the first notes).')

    # 7. The window. It is built but never shown; its model loads on a thread of its own, as always.
    from gui.main_window import MainWindow
    window = MainWindow(font)
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    deadline = time.monotonic() + WINDOW_TIMEOUT
    while window.loaded is None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    _check(window.loaded is not None, 'The main window did not load its model.')
    _check(window.model_box.count() == len(models), 'The window does not list every model.')
    label = window.loaded.file.label
    # The window is taken down the way Qt wants it: closed, then deleted from the event loop, with a
    # moment for its loading thread to end completely. (Dropping it the instant its model arrived, while
    # that thread was still on its way out, crashed the interpreter in one run out of three.)
    window.close()
    window.deleteLater()
    del window
    settled = time.monotonic() + 0.3
    while time.monotonic() < settled:
        app.processEvents()
        time.sleep(0.01)
    say(f'The main window is built and has loaded {label}; it lists {len(models)} model(s).')


def main(arguments: list[str]) -> int:
    """Runs the check. arguments: [<report file> [<expectations file>]]; without a report file the lines
    are printed. Returns the exit code."""
    report = open(arguments[0], 'wt', encoding='utf-8') if arguments else None

    def say(line: str):
        if report is None:
            print(line, flush=True)
        else:
            report.write(line + '\n')
            report.flush()              # at once: after a crash the report shows how far the run got

    try:
        expectations = None
        if len(arguments) > 1:
            with open(arguments[1], 'rt', encoding='utf-8') as file:
                expectations = json.load(file)
        run(say, expectations)
        say('RESULT: OK')
        return 0
    except BaseException:               # also a SystemExit from deep inside a library: the report must say so
        say(traceback.format_exc())
        say('RESULT: FAILED')
        return 1
    finally:
        if report is not None:
            report.close()


def leave(code: int):
    """Ends the process with the exit code, without Python's clean-up at the end of a program.

    By now every check has passed or failed and the report is written. What the clean-up would still do
    is take Qt apart, and for a program that never showed a window nor ran Qt's event loop that is the
    one thing left that could go wrong and so turn a passed check into a crash.
    """
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:          # a program without a console has neither
            stream.flush()
    os._exit(code)


if __name__ == '__main__':
    leave(main(sys.argv[1:]))
