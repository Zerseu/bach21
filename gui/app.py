"""Starts the bach21 GUI: python gui/bach21_gui.py, or python -m gui from the project folder."""
import sys
import traceback

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QMessageBox

from gui import theme


def _show_error(kind, error, trace):
    """Unexpected errors go to a dialog as well as to the console: "step 4 - run_gui.bat" starts the
    GUI without a console window, where a printed traceback would be lost."""
    text = ''.join(traceback.format_exception(kind, error, trace))
    sys.__excepthook__(kind, error, trace)
    if QApplication.instance() is not None:
        box = QMessageBox(QMessageBox.Icon.Critical, 'bach21', f'Something went wrong: {error}')
        box.setDetailedText(text)
        box.exec()


def main() -> int:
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

    from gui.main_window import MainWindow
    from gui.render import MusicFont
    window = MainWindow(MusicFont())
    window.showMaximized()
    return app.exec()
