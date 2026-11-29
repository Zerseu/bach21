"""Starts the bach21 GUI. Run it from anywhere: python gui/bach21_gui.py (or double-click "step 4 - run_gui.bat")."""
import os
import sys

# The GUI imports the project's modules (model.py, data.py, ...) and its own as the package "gui", so the
# project folder must be on the import path, and this folder must not shadow other modules.
PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != os.path.dirname(os.path.abspath(__file__))]
sys.path.insert(0, PROJECT)

from gui.app import main  # noqa: E402  (needs the path set above)

if __name__ == '__main__':
    sys.exit(main())
