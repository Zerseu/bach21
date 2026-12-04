"""Starts the bach21 GUI: python gui/bach21_gui.py, or python -m gui from the project folder.

The start has four steps, and the splash screen (splash.py) marks each one that finishes with a note:
Qt and the fonts come up; PyTorch is loaded; music21 and the project's own code are loaded; the window
is built. PyTorch and music21 take seconds, so the splash is shown before they are imported, and this
module must not import anything that pulls them in (main_window does, through models and data).

The single-file program (see program.py) has no PyTorch to load. Its four steps are: Qt and the fonts;
music21; the GUI's own code; the window.
"""
import sys
import traceback
from importlib import import_module
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QMessageBox

from gui import theme
from gui.program import FROZEN, close_boot_splash
from gui.render import MusicFont
from gui.splash import Splash

_splash: Optional[Splash] = None     # the splash while the start is under way, so that an error can close it


def _show_error(kind, error, trace):
    """Unexpected errors go to a dialog as well as to the console: "step 4 - run_gui.bat" starts the
    GUI without a console window, where a printed traceback would be lost."""
    text = ''.join(traceback.format_exception(kind, error, trace))
    sys.__excepthook__(kind, error, trace)
    close_boot_splash()              # an error during the start: the dialog must not hide behind the
    if _splash is not None:          # picture shown while unpacking, nor behind the splash
        _splash.close()
    if QApplication.instance() is not None:
        box = QMessageBox(QMessageBox.Icon.Critical, 'bach21', f'Something went wrong: {error}')
        box.setDetailedText(text)
        box.exec()


def main() -> int:
    global _splash
    if sys.platform == 'win32':
        # Own taskbar entry and icon, instead of Python's.
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('bach21.gui')
        except (AttributeError, OSError):
            pass
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    sys.excepthook = _show_error
    app.setApplicationName('bach21')
    app.setOrganizationName('bach21')
    theme.apply(app)
    font = MusicFont()
    app.setWindowIcon(theme.app_icon(font))

    # From here on the splash shows; each advance() inks one more note of B-A-C-H on it. The slow
    # modules are imported here, not at the top of this file, where they would load before the splash.
    _splash = splash = Splash(font)
    splash.show()
    app.processEvents()
    if FROZEN:
        splash.advance('Loading the music library…')            # B: Qt and the page are up
        close_boot_splash()          # the picture of this page that was shown while the program unpacked
        import_module('music21')
        import_module('sampling')    # the project's own code (data.py comes with it)
        splash.advance('Preparing the page…')                   # A
        import_module('gui.main_window')
    else:
        splash.advance('Loading the neural network library…')   # B: Qt and the page are up
        import_module('torch')       # PyTorch, the slowest part of the start
        splash.advance('Loading the music library…')            # A
        import_module('music21')
        import_module('model')       # the project's own code: loaded now, the first model opens at once
    splash.advance('Setting up the window…')                    # C
    from gui.main_window import MainWindow
    window = MainWindow(font)
    splash.advance('')                                          # H
    window.showMaximized()
    splash.finish(window)            # the splash goes once the window is on the screen
    _splash = None
    return app.exec()
