"""Builds the single-file program gui/dist/bach21.exe. "step 5 - build_exe.bat" runs this.

    python gui/build_exe.py                 (in the project's environment, with PyInstaller installed)

The program is the GUI with everything it needs: Python, the libraries, the fonts and every trained
model that the GUI lists. It runs on a Windows PC that has neither Python nor this project.

What happens, in order:

1. The models. Every trained model in bach21data is written once more as an engine file (gui/engine.py),
   because the program carries no PyTorch. Each engine file is then held against PyTorch: the scores of
   the two for a few dozen passages must agree to three decimal places (they agree to five), and they
   must write the same pieces from the same seed phrase. A model that fails stops the build.
2. The pictures: the program's icon, and the page shown while the program unpacks itself.
3. PyInstaller packs the program as gui/bach21.spec describes. That takes a few minutes.
4. The finished program runs its self-test (gui/selftest.py), without showing a window. Among other
   things it has to compose, note for note, what step 1 wrote down for every model.
5. If the self-test fails, the program is built once more without trimming Qt's files (the part of the
   recipe that depends on this computer's Qt), and tested again.

Everything this script writes besides the program itself goes to gui/build, which can be deleted at any
time. Nothing in the project is changed.
"""
import argparse
import importlib.util
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import time

GUI = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(GUI)
# The project's modules (config.py, data.py, ...) and the package "gui" are imported from the project
# folder; this folder itself must not be on the import path, where its modules would shadow others.
sys.path[:] = [path for path in sys.path if os.path.abspath(path or os.curdir) != GUI]
sys.path.insert(0, PROJECT)

NAME = 'bach21'
BUILD = os.path.join(GUI, 'build')                   # everything temporary
BUNDLE = os.path.join(BUILD, 'bundle')               # the data files that go into the program
DIST = os.path.join(GUI, 'dist')                     # the program
SPEC = os.path.join(GUI, 'bach21.spec')
SPLASH_PICTURE = os.path.join(BUILD, 'splash.png')
ICON = os.path.join(BUILD, 'bach21.ico')
EXPECTATIONS = os.path.join(BUILD, 'selftest-expectations.json')
REPORT = os.path.join(BUILD, 'selftest-report.txt')
PYINSTALLER_LOG = os.path.join(BUILD, 'pyinstaller.log')

# Files next to a model that the program needs as well: its vocabulary (the GUI lists a model only if it
# is there), its training music (for "a phrase by the composer" as seed) and its training log (for the
# held-out loss shown under the model's name).
SIDE_FILES = ('note_vocabulary.json', 'note_input.txt', 'note_log.csv')

# How an engine file is held against PyTorch.
SCORE_TOLERANCE = 1e-3       # largest difference allowed between two scores (they span about 12)
PASSAGES = 60                # windows of tokens that are scored by both
# Pieces both compose: (variation, melody temperature, rhythm temperature). The last one draws whole
# tokens with one temperature, the other way of sampling (see sampling.py).
PIECES = ((1, 0.8, 1.0), (2, 1.1, 0.7), (3, 0.6, 0.0))
PIECE_LENGTH = 200           # notes per piece
SELF_TEST_TIMEOUT = 180      # seconds the finished program gets for its self-test (it needs about ten)


class BuildError(Exception):
    """The build cannot go on; the message says why, in words meant for the person at the keyboard."""


def say(text: str = ''):
    print(text, flush=True)


# ----- 1. the models

def score_differences(reference, candidate, passages: int = PASSAGES) -> float:
    """The largest difference between the scores PyTorch (reference) and the engine (candidate) give to
    any token, over `passages` windows. Both arguments are gui.models.LoadedModel.

    Three windows in four are real music from the model's training file, the fourth is random tokens,
    which no music would ever produce and which therefore reach corners that real music does not. The
    lengths run from a single token to the model's whole context.
    """
    import numpy as np
    import torch
    worker, network = reference.worker, candidate.worker
    rng = random.Random(0)
    context, vocabulary_size = reference.context, len(worker.map_direct)
    stream: list[int] = []
    path = os.path.join(reference.file.directory, 'note_input.txt')
    if os.path.isfile(path):
        with open(path, 'rt') as file:
            stream = [worker.map_direct[word] for word in file.read().split() if word in worker.map_direct]
    lengths = [1, 2, 3, 5, context // 8, context // 2, context - 1, context, context, context]
    worst = 0.0
    for passage in range(passages):
        length = max(1, rng.choice(lengths))
        if passage % 4 and len(stream) > context:
            start = rng.randrange(0, len(stream) - context)
            ids = stream[start:start + length]
        else:
            ids = [rng.randrange(vocabulary_size) for _ in range(length)]
        with torch.no_grad():
            expected = worker.model(torch.tensor([ids], dtype=torch.long))[0, -1].numpy()
        worst = max(worst, float(np.abs(expected - network.scores(ids)).max()))
    return worst


def check_engine(reference, candidate) -> dict:
    """Holds a model's engine file (candidate) against the PyTorch model it was made from (reference);
    both are gui.models.LoadedModel. Raises BuildError when they do not agree.

    Returns what the finished program has to reproduce in its self-test: a seed phrase, the settings,
    the notes the engine wrote from them and, at three places in that piece ('checkpoints': how many
    notes were written, and the scores for the next one), what the network computed.
    """
    from gui.models import Settings, compose
    label = reference.file.label
    if candidate.worker.words != [reference.worker.map_reverse[index] for index in range(len(candidate.worker.words))]:
        raise BuildError(f'{label}: the engine file has a different vocabulary than the model.')
    if candidate.weights != reference.weights or candidate.context != reference.context:
        raise BuildError(f'{label}: the engine file describes a different network than the model.')

    worst = score_differences(reference, candidate)
    if not worst <= SCORE_TOLERANCE:                 # written this way round so that "not a number" fails too
        raise BuildError(f'{label}: the scores of gui/engine.py differ from PyTorch\'s by up to {worst:.3g} '
                         f'(allowed: {SCORE_TOLERANCE:g}). The engine no longer computes what network.py does.')

    # Whole pieces. With scores this close the two draw the same notes; a rare exception is possible
    # (a random number that falls exactly between two notes), so one piece of the three may differ.
    seed = reference.corpus_phrase(16, random.Random(21), flowing=True)
    if not seed:                                     # no training file next to the model: its commonest notes
        seed = [word for word in candidate.worker.words if not word.startswith('RST')][:8]
    written, identical = [], 0
    for variation, temperature, rhythm_temperature in PIECES:
        settings = Settings(length=PIECE_LENGTH, variation=variation, temperature=temperature,
                            rhythm_temperature=rhythm_temperature)
        ours = compose(candidate, seed, settings, lambda token: None, lambda: False).generated
        theirs = compose(reference, seed, settings, lambda token: None, lambda: False).generated
        written.append(ours)
        identical += ours == theirs
    if identical < len(PIECES) - 1:
        raise BuildError(f'{label}: gui/engine.py and PyTorch wrote different pieces from the same seed phrase '
                         f'({identical} of {len(PIECES)} alike), although their scores agree. The engine no '
                         'longer samples the way model.py does.')
    say(f'  {label}: scores agree with PyTorch to {worst:.1e}, {identical} of {len(PIECES)} test pieces identical.')
    variation, temperature, rhythm_temperature = PIECES[0]
    network, checkpoints = candidate.worker, []
    for written_so_far in (0, PIECE_LENGTH // 2, PIECE_LENGTH - 1):      # the last two with a full, sliding context
        window = (seed + written[0][:written_so_far])[-candidate.context:]
        scores = network.scores([network.map_direct[token] for token in window])
        checkpoints.append([written_so_far, [round(float(score), 5) for score in scores]])
    return {'label': label, 'seed': seed, 'variation': variation, 'temperature': temperature,
            'rhythm_temperature': rhythm_temperature, 'generated': written[0], 'checkpoints': checkpoints}


def stage_models(data_root: str = '', bundle: str = BUNDLE) -> dict:
    """Writes every trained model the GUI lists (under data_root; by default the project's bach21data) as
    an engine file below `bundle`, with the files that belong next to it, and checks each against PyTorch.

    Returns the expectations for the program's self-test: {'models': {<model key>: <see check_engine>}}.
    """
    from gui import engine
    from gui.models import ModelFile, find_models, load_model
    models = find_models(data_root) if data_root else find_models()
    if not models:
        raise BuildError('There is no trained model to put into the program. Train one first: '
                         '"step 2 - train_bach_violin.bat" in the project folder.')
    shutil.rmtree(bundle, ignore_errors=True)
    expectations: dict = {'models': {}}
    for model in models:
        if model.path.endswith(engine.EXTENSION):
            raise BuildError(f'{model.path} is an engine file without the PyTorch model it was made from, so it '
                             'cannot be checked. The build writes the engine files itself: move this one out of '
                             'bach21data.')
        try:
            loaded = load_model(model)                       # with PyTorch
        except Exception as error:
            raise BuildError(f'{model.label}: the model could not be loaded ({type(error).__name__}: {error}). '
                             f'If it is of no use any more, move {model.path} out of bach21data.') from error
        folder = os.path.join(bundle, 'bach21data', model.composer, model.folder)
        os.makedirs(folder, exist_ok=True)
        for name in SIDE_FILES:
            source = os.path.join(model.directory, name)
            if os.path.isfile(source):
                shutil.copyfile(source, os.path.join(folder, name))
        stem = os.path.splitext(os.path.basename(model.path))[0]
        staged = ModelFile(model.composer, model.folder, model.variant, os.path.join(folder, stem + engine.EXTENSION))
        try:
            engine.export_engine(loaded.worker, staged.path)
        except ValueError as error:
            raise BuildError(f'{model.label}: {error}') from error
        # The engine file is loaded the way the program will load it, and compared.
        expectations['models'][model.key] = check_engine(loaded, load_model(staged))
    return expectations


# ----- 2. the pictures

def write_icon(icon, path: str):
    """Writes a QIcon as a Windows .ico file with the usual sizes.

    An .ico file is a small directory followed by one picture per size. The sizes up to 128 pixels are
    stored the classic way (an uncompressed bitmap, bottom row first, followed by a one-bit mask that
    modern Windows ignores in favour of the picture's own transparency); the 256-pixel one as a PNG,
    which is how Windows expects it.
    """
    from PySide6.QtCore import QBuffer, QIODevice, QSize
    from PySide6.QtGui import QImage
    pictures = []
    for size in (16, 24, 32, 48, 64, 128, 256):
        image = icon.pixmap(QSize(size, size), 1.0).toImage().convertToFormat(QImage.Format.Format_ARGB32)
        if size == 256:
            buffer = QBuffer()
            buffer.open(QIODevice.OpenModeFlag.WriteOnly)
            image.save(buffer, 'PNG')
            data = bytes(buffer.data())
        else:
            rows = bytes(image.constBits())                  # blue, green, red, alpha per pixel, top row first
            stride = image.bytesPerLine()
            pixels = b''.join(rows[row * stride:row * stride + size * 4] for row in reversed(range(size)))
            mask_row = ((size + 31) // 32) * 4               # one bit per pixel, rows padded to 32 bits
            # BITMAPINFOHEADER; the height counts picture and mask, hence twice the size.
            header = struct.pack('<IiiHHIIiiII', 40, size, 2 * size, 1, 32, 0, len(pixels), 0, 0, 0, 0)
            data = header + pixels + bytes(mask_row * size)
        pictures.append((size, data))
    offset = 6 + 16 * len(pictures)
    with open(path, 'wb') as file:
        file.write(struct.pack('<HHH', 0, 1, len(pictures)))             # reserved, 1 = icon, number of pictures
        for size, data in pictures:
            # width and height (0 stands for 256), colours, reserved, planes, bits per pixel, size, offset
            file.write(struct.pack('<BBBBHHII', size % 256, size % 256, 0, 0, 1, 32, len(data), offset))
            offset += len(data)
        for _, data in pictures:
            file.write(data)


def draw_pictures():
    """Draws the program's icon and the page it shows while unpacking, with the GUI's own drawing code."""
    from PySide6.QtWidgets import QApplication
    from gui import theme
    from gui.render import MusicFont
    from gui.splash import still
    app = QApplication.instance() or QApplication(sys.argv[:1])
    theme.load_fonts()
    font = MusicFont()
    if not still(font, 'Unpacking…').save(SPLASH_PICTURE, 'PNG'):
        raise BuildError(f'The picture {SPLASH_PICTURE} could not be written.')
    write_icon(theme.app_icon(font), ICON)
    del app


# ----- 3. packing

def program_path() -> str:
    return os.path.join(DIST, NAME + ('.exe' if sys.platform == 'win32' else ''))


def run_pyinstaller(trim: bool, picture: bool = True) -> str:
    """Packs the program as bach21.spec describes; returns its path. PyInstaller's own messages go to
    gui/build/pyinstaller.log, and their end is shown if it fails.

    trim and picture are handed to the recipe as environment variables; see TRIM and BOOT_PICTURE there.
    """
    program = program_path()
    if os.path.exists(program):
        try:
            os.remove(program)
        except OSError as error:
            raise BuildError(f'{program} cannot be replaced ({error}). Is the program still running? '
                             'Close it and build again.') from error
    environment = dict(os.environ, BACH21_EXE_TRIM='1' if trim else '0', BACH21_EXE_PICTURE='1' if picture else '0')
    command = [sys.executable, '-m', 'PyInstaller', SPEC, '--noconfirm', '--distpath', DIST,
               '--workpath', os.path.join(BUILD, 'pyinstaller')]
    started = time.monotonic()
    with open(PYINSTALLER_LOG, 'wt', encoding='utf-8', errors='replace') as log:
        process = subprocess.Popen(command, cwd=GUI, env=environment, stdout=log, stderr=subprocess.STDOUT)
        while process.poll() is None:                # a dot every few seconds: this step is the long one
            time.sleep(3)
            print('.', end='', flush=True)
    say(f' {time.monotonic() - started:.0f} s')
    if process.returncode != 0 or not os.path.isfile(program):
        with open(PYINSTALLER_LOG, 'rt', encoding='utf-8', errors='replace') as log:
            tail = ''.join(log.readlines()[-25:])
        raise BuildError(f'PyInstaller failed. The end of its messages (all of them are in {PYINSTALLER_LOG}):\n\n{tail}')
    return program


# ----- 4. the self-test

def stop(process: subprocess.Popen):
    """Ends a program that hangs, together with the copy of itself that a single-file program starts."""
    if sys.platform == 'win32':
        subprocess.run(['taskkill', '/F', '/T', '/PID', str(process.pid)], capture_output=True)
    else:
        import signal
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            pass
    process.wait()


def self_test(program: str) -> tuple[bool, str]:
    """Runs the program's self-test (gui/selftest.py); returns whether it passed, and its report."""
    if os.path.exists(REPORT):
        os.remove(REPORT)
    # A session of its own on Linux and macOS, so that stop() can end the program and its copy together.
    process = subprocess.Popen([program, '--self-test', REPORT, EXPECTATIONS], start_new_session=sys.platform != 'win32')
    try:
        process.wait(timeout=SELF_TEST_TIMEOUT)
        ended = f'The program ended with exit code {process.returncode}.'
    except subprocess.TimeoutExpired:
        stop(process)
        ended = f'The program did not finish within {SELF_TEST_TIMEOUT} seconds and was stopped.'
    report = ''
    if os.path.isfile(REPORT):
        with open(REPORT, 'rt', encoding='utf-8', errors='replace') as file:
            report = file.read()
    passed = report.rstrip().endswith('RESULT: OK')
    return passed, report if passed else f'{report}\n{ended}'


def indented(text: str) -> str:
    return '\n'.join('    ' + line for line in text.rstrip().splitlines())


# ----- all of it

def build(trim: bool = True, test: bool = True, picture: bool = True) -> str:
    """Builds the program and returns its path. Raises BuildError when it cannot.

    trim=False keeps everything the recipe would otherwise leave out of Qt and Python, test=False skips
    the finished program's self-test, picture=False leaves out the page shown while the program unpacks.
    """
    if importlib.util.find_spec('PyInstaller') is None:
        raise BuildError('PyInstaller is not installed in this environment. Start the build with '
                         '"step 5 - build_exe.bat", which installs it.')
    os.makedirs(BUILD, exist_ok=True)

    say('1. Writing the trained models for the program and checking them against PyTorch')
    expectations = stage_models()
    with open(EXPECTATIONS, 'wt', encoding='utf-8') as file:
        json.dump(expectations, file)

    say('2. Drawing the icon and the page shown while the program unpacks')
    draw_pictures()

    say('3. Packing the program with PyInstaller (a few minutes)')
    program = run_pyinstaller(trim, picture)

    fell_back = False
    if test:
        say('4. The finished program checks itself (no window opens; its unpacking page may show for a moment)')
        passed, report = self_test(program)
        if not passed and trim:
            say(indented(report))
            say('   The self-test failed. Packing once more, this time without trimming Qt and Python')
            program = run_pyinstaller(False, picture)
            passed, report = self_test(program)
            fell_back = passed
        say(indented(report))
        if not passed:
            raise BuildError(f'The program was built but fails its self-test, so it should not be used: {program}')

    megabytes = os.path.getsize(program) / 1e6
    labels = [entry['label'] for entry in expectations['models'].values()]
    say()
    say(f'Done: {program}')
    say(f'      {megabytes:.1f} MB, with {len(labels)} trained model{"" if len(labels) == 1 else "s"}: {"; ".join(labels)}')
    say('      It needs nothing else: copy it anywhere and double-click it. What it composes goes to the')
    say('      folder "bach21 output" next to it.')
    if fell_back:
        say('      Note: the trimmed program failed its self-test (first report above), so this is the untrimmed')
        say('      one, which is larger. Something that gui/bach21.spec leaves out is needed on this computer.')
    return program


def main() -> int:
    parser = argparse.ArgumentParser(description='Builds the single-file program gui/dist/bach21.exe.')
    parser.add_argument('--untrimmed', action='store_true',
                        help='keep everything of Qt and Python that the recipe would leave out (a larger program)')
    parser.add_argument('--no-picture', action='store_true',
                        help='leave out the page shown while the program unpacks itself (about 1.7 MB smaller)')
    parser.add_argument('--no-self-test', action='store_true', help='do not run the finished program\'s self-test')
    arguments = parser.parse_args()
    # The messages name folders, which can hold letters that a console's or a log file's character set
    # lacks. Such a letter is then shown as a question mark instead of stopping the build with an error.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(errors='replace')
    try:
        build(trim=not arguments.untrimmed, test=not arguments.no_self_test, picture=not arguments.no_picture)
    except BuildError as error:
        say()
        say(f'The build stopped: {error}')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
