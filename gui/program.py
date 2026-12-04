"""What is different when the GUI runs as the single-file program that "step 5 - build_exe.bat" builds.

PyInstaller packs Python, the libraries, this project's code, the fonts and the trained models into one
file, bach21.exe. When that file is started, its bootloader unpacks everything into a temporary folder
(sys._MEIPASS), runs the code from there, and removes the folder when the program closes. For the code
this has three consequences, and this module is where they are dealt with:

- The files that belong to the program are found as always, next to the modules that use them: the build
  puts them at the same places below the temporary folder as they have in the project (gui/fonts,
  bach21data/<composer>/<instrument>, ...). Nothing has to be done for that.
- Nothing that should last may be written there. Compositions go next to the program instead
  (default_output_folder).
- Unpacking takes a moment, during which none of the program's own code runs. The bootloader shows a
  picture of the splash screen meanwhile, and the real splash screen takes over from it
  (close_boot_splash).

The program also has no PyTorch; that is the subject of engine.py.
"""
import os
import sys

# True in the single-file program, False when the GUI runs from the project folder.
FROZEN: bool = bool(getattr(sys, 'frozen', False))

OUTPUT_FOLDER_NAME = 'bach21 output'     # next to the program


def default_output_folder(project_root: str) -> str:
    """Where compositions are written unless the user chose a folder: gui/output in the project, or the
    folder 'bach21 output' next to the single-file program."""
    if FROZEN:
        # sys.executable is the exe that was started, not something in the temporary folder.
        return os.path.join(os.path.dirname(os.path.abspath(sys.executable)), OUTPUT_FOLDER_NAME)
    return os.path.join(project_root, 'gui', 'output')


def close_boot_splash():
    """Takes down the picture that the bootloader shows while the program unpacks itself.

    Call it once the real splash screen is on the screen. Outside the single-file program, or in one
    that was built without the picture, there is nothing to close and nothing happens.
    """
    if not FROZEN:
        return
    try:
        import pyi_splash           # provided by PyInstaller, only in a program built with a splash picture
        pyi_splash.close()
    except Exception:               # no picture, or it could not be shown: either way nothing is left to close
        pass
