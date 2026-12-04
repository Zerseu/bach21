# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller's recipe for the single-file program, gui/dist/bach21.exe.

Do not run it by hand: build_exe.py does ("step 5 - build_exe.bat" starts that). It first writes what this
recipe expects in gui/build: the trained models as engine files (build/bundle), the picture shown while
the program unpacks itself (build/splash.png) and the program's icon (build/bach21.ico).

PyInstaller follows the imports from bach21_exe.py and packs every module it reaches, with the libraries'
binary files, Python itself and the data files listed here, into one file that unpacks itself when it is
started. The recipe's whole job is to keep that file small without taking anything away that the GUI
uses. It does so in five ways, from the largest saving to the smallest:

1. No PyTorch. The program composes with gui/engine.py (NumPy) instead; build_exe.py has checked that
   it writes the same music. PyTorch alone would be about 110 MB of the file.
2. Only the parts of Qt that a window with painted widgets needs: no software OpenGL, no network, no
   QML, and of Qt's plug-ins only the ones this GUI loads (QT_PLUGINS_KEPT, BINARIES_DROPPED).
3. None of the libraries that music21 and NumPy can use but the GUI never calls: matplotlib, SciPy,
   pandas, Pillow, and the project's own training code (EXCLUDES).
4. No encryption and no network code: the GUI never goes on line, and OpenSSL, which Python would bring
   along for it, is the largest part of Python itself (EXCLUDES_WHEN_TRIMMING).
5. Python code without its documentation strings and assert statements (OPTIMIZE).

Everything that is left out is left out here, in one place, and every item was tried: the program's
self-test (selftest.py), which goes through all the GUI does, passes without it. build_exe.py runs that
self-test again on every program it builds. Should it fail there, it builds once more with TRIM switched
off (the environment variable BACH21_EXE_TRIM=0): that keeps points 1 and 3, which do not depend on the
computer, and gives up 2, 4 and 5, which touch files of Qt and Python as that computer has them.

The names SPECPATH, Analysis, PYZ, EXE and Splash are provided by PyInstaller when it runs this file.
"""
import fnmatch
import os

from PyInstaller.utils.hooks.tcl_tk import tcltk_info

GUI = SPECPATH                                   # the folder of this file
PROJECT = os.path.dirname(GUI)
BUILD = os.path.join(GUI, 'build')
BUNDLE = os.path.join(BUILD, 'bundle')           # written by build_exe.py: bach21data/<composer>/<instrument>/...
SPLASH_PICTURE = os.path.join(BUILD, 'splash.png')
ICON = os.path.join(BUILD, 'bach21.ico')
NAME = 'bach21'

TRIM = os.environ.get('BACH21_EXE_TRIM', '1') != '0'
# The picture shown while the program unpacks (see the end of this file). The bootloader shows it with
# Tcl/Tk, so it takes a Python that has Tcl/Tk as separate library files, as Python for Windows does.
# BACH21_EXE_PICTURE=0 builds without it (about 1.7 MB smaller).
BOOT_PICTURE = bool(os.environ.get('BACH21_EXE_PICTURE', '1') != '0' and os.path.isfile(SPLASH_PICTURE)
                    and tcltk_info.available and tcltk_info.tcl_shared_library and tcltk_info.tk_shared_library)
# 2 compiles the Python code as "python -OO" does: without documentation strings (music21 and NumPy
# carry megabytes of them) and without assert statements. 0 keeps both.
OPTIMIZE = 2 if TRIM else 0


# ----- what goes in besides the code

def folder(source: str, destination: str) -> list[tuple[str, str]]:
    """Every file below `source`, as (file, folder inside the program) pairs with the same sub-folders."""
    pairs = []
    for directory, _, names in os.walk(source):
        inside = os.path.normpath(os.path.join(destination, os.path.relpath(directory, source)))
        pairs.extend((os.path.join(directory, name), inside) for name in sorted(names))
    return pairs


# The modules look for these next to themselves (gui/fonts, gui/icons) and in the project's data folder
# (bach21data), so they keep those places inside the program. The fonts come with their licence texts.
datas = (folder(os.path.join(GUI, 'fonts'), os.path.join('gui', 'fonts'))
         + folder(os.path.join(GUI, 'icons'), os.path.join('gui', 'icons'))
         + folder(os.path.join(BUNDLE, 'bach21data'), 'bach21data'))


# ----- what stays out

EXCLUDES = [
    # PyTorch, the libraries that only it needs, and the project's code that is written with it. The
    # GUI reaches model.py only for a PyTorch model file, and the program has engine files instead.
    'torch', 'torchgen', 'functorch', 'sympy', 'mpmath', 'networkx', 'jinja2', 'markupsafe', 'filelock', 'fsspec',
    'model', 'network', 'sequences', 'lora', 'motifs', 'evaluate', 'entropy', 'train', 'generate',
    # Libraries that music21 and NumPy use when they are there, for things the GUI never asks of them:
    # plotting, statistics, images, parallel work, saving objects as JSON.
    'matplotlib', 'mpl_toolkits', 'scipy', 'pandas', 'PIL', 'joblib', 'jsonpickle',
    # Tools for developing, not for running.
    'tkinter', '_tkinter', 'IPython', 'pytest', 'setuptools', 'pkg_resources', 'distutils', 'pip', 'wheel',
    'pydoc_data', 'lib2to3', 'idlelib', 'turtle', 'turtledemo', 'ensurepip', 'venv',
    # Python's access to parts of Qt that the GUI does not use. PyInstaller would add them because some
    # file of Qt mentions the library behind them.
    'PySide6.QtNetwork', 'PySide6.QtDBus', 'PySide6.QtOpenGL',
    # This folder's own tests and build script.
    'gui.tests', 'gui.build_exe', 'PyInstaller',
]

# Left out as well unless TRIM is off. The GUI never opens a network connection, so nothing in it can
# use these, but they are parts of Python and of libraries that are otherwise packed, not optional extras:
# - _ssl and _hashlib are Python's doors to OpenSSL (two DLLs, 2.5 MB packed). Without them "import ssl"
#   fails, which the libraries that music21 imports for downloading scores (requests, urllib3) expect and
#   handle; hashlib uses Python's built-in MD5 and SHA instead.
# - chardet guesses the encoding of text files of unknown origin, with a megabyte of language models;
#   music21 only calls it when reading such files.
# - asyncio is imported by nothing the GUI runs.
EXCLUDES_WHEN_TRIMMING = ['_ssl', '_hashlib', 'chardet', 'asyncio', '_asyncio', '_overlapped']

# Qt's plug-ins are loaded by name at run time, so PyInstaller packs every one that belongs to the Qt
# modules in use. The GUI needs these: the platform plug-in that talks to the system's windows, the
# widget styles, and SVG for the small icons in the style sheet. (PNG support is built into Qt.)
QT_PLUGINS_KEPT = [
    'platforms/qwindows.*',                                              # Windows
    'platforms/libqxcb.*', 'platforms/libqoffscreen.*', 'platforms/libqwayland*', 'xcbglintegrations/*',
    'wayland-*/*', 'platformthemes/*',                                   # Linux, where the recipe is tried out
    'styles/*',
    'imageformats/qsvg.*', 'imageformats/libqsvg.*',
    'iconengines/*',
]

# Files that only the plug-ins dropped above need, or that Qt keeps for cases a painted window never meets.
# The names are Windows' (on other systems these patterns simply match nothing).
BINARIES_DROPPED = [
    'opengl32sw.dll',          # OpenGL drawn by the processor, for 3D content on a PC without a graphics driver (20 MB)
    'd3dcompiler_*.dll',       # compiles shaders for Qt Quick
    'Qt6Network.dll',          # used by the touch-table and TLS plug-ins only
    'Qt6OpenGL.dll', 'Qt6Pdf.dll', 'Qt6Qml*.dll', 'Qt6Quick*.dll', 'Qt6VirtualKeyboard*.dll',
]

# Data files: the translations of Qt's own dialogs into other languages (the GUI is in English
# throughout), and the list of certificate authorities for encrypted connections, which without OpenSSL
# nothing can read.
DATAS_DROPPED = ['*/translations/*.qm', '*/translations/*/*.qm', 'certifi/cacert.pem']


def matches(name: str, patterns: list[str]) -> bool:
    """Whether a file's place inside the program fits one of the patterns (case and slashes do not matter)."""
    name = name.replace('\\', '/').lower()
    return any(fnmatch.fnmatch(name, pattern.lower()) for pattern in patterns)


def wanted_binary(destination: str) -> bool:
    """Whether a binary file, named by its place inside the program, is packed."""
    name = destination.replace('\\', '/')
    if '/plugins/' in name:
        return matches(name.split('/plugins/', 1)[1], QT_PLUGINS_KEPT)
    return not matches(os.path.basename(name), BINARIES_DROPPED)


analysis = Analysis(
    [os.path.join(GUI, 'bach21_exe.py')],
    pathex=[PROJECT],                # where 'gui', 'config', 'data', 'sampling' and 'cache' are found
    binaries=[],
    datas=datas,
    hiddenimports=[],
    excludes=EXCLUDES + (EXCLUDES_WHEN_TRIMMING if TRIM else []) + ([] if BOOT_PICTURE else ['pyi_splash']),
    noarchive=False,
    optimize=OPTIMIZE,
)
if TRIM:
    analysis.binaries = [entry for entry in analysis.binaries if wanted_binary(entry[0])]
    analysis.datas = [entry for entry in analysis.datas if not matches(entry[0], DATAS_DROPPED)]

archive = PYZ(analysis.pure)

# While the program unpacks itself none of its own code runs, so its bootloader shows a picture: the
# splash screen's page before any note is inked (build_exe.py drew it). The real splash screen then opens
# in the same place, and gui/program.close_boot_splash takes the picture down. The picture is not kept
# on top of other windows: an error message that comes up while it shows must not end up underneath it.
extra = []
if BOOT_PICTURE:
    try:
        picture = Splash(
            SPLASH_PICTURE,
            binaries=analysis.binaries,
            datas=analysis.datas,
            center='primary',        # the middle of the main screen, where Qt puts the real splash screen
            always_on_top=False,
        )
        extra = [picture, picture.binaries]
    except (Exception, SystemExit) as error:     # PyInstaller ends with SystemExit when Tcl/Tk does not suit it
        print(f'bach21.spec: building without the picture shown while the program unpacks ({error}).')
else:
    print('bach21.spec: building without the picture shown while the program unpacks.')

program = EXE(
    archive,
    analysis.scripts,
    analysis.binaries,
    analysis.datas,
    *extra,
    name=NAME,
    console=False,                   # a window program: no black console window behind the GUI
    icon=ICON if os.path.isfile(ICON) else None,
    # UPX would squeeze the binary files further, but programs packed with it are regularly taken for
    # malware by virus scanners, start more slowly, and Qt's files do not always survive it.
    upx=False,
    strip=False,
    bootloader_ignore_signals=False,
    disable_windowed_traceback=False,
)
