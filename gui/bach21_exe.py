"""The single-file program's entry point: what bach21.exe runs. "step 5 - build_exe.bat" builds it.

In the project the GUI is started by bach21_gui.py, which first puts the project folder on Python's
import path. Inside the program there is no project folder: PyInstaller has packed the modules, and they
are found without any help.

    bach21.exe                                              starts the GUI
    bach21.exe --self-test <report file> [<expectations>]   checks the program (see selftest.py); the
                                                            build runs this once on every program it makes
"""
import multiprocessing
import os
import sys
import traceback

# A window program has no console, and Python then has None where its two output streams should be.
# Libraries that write a remark there fail on that: music21 writes one to sys.stderr while it is being
# imported when it finds no matplotlib, and this program has none, so without these lines it would stop
# before its window appears. What is written to the streams now goes nowhere, as it did before.
for _stream in ('stdout', 'stderr'):
    if getattr(sys, _stream) is None:
        setattr(sys, _stream, open(os.devnull, 'w', encoding='utf-8'))


def self_test(arguments: list[str]) -> int:
    """Runs selftest.main and returns its exit code. If even loading the self-test fails, the report
    file (the first argument) says why: a window program has no other place to say it."""
    try:
        from gui import selftest
    except BaseException:
        if arguments:
            with open(arguments[0], 'wt', encoding='utf-8') as report:
                report.write(traceback.format_exc() + '\nRESULT: FAILED\n')
        return 1
    return selftest.main(arguments)


if __name__ == '__main__':
    # A frozen program that starts a helper process (through Python's multiprocessing) starts itself a
    # second time, and this call is what makes that second copy do the helper's work instead of opening
    # another window. Nothing in the GUI starts helpers today; the libraries it bundles could.
    multiprocessing.freeze_support()
    if len(sys.argv) > 1 and sys.argv[1] == '--self-test':
        # Ended at once, without Python's clean-up: see selftest.leave for why.
        code = self_test(sys.argv[2:])
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    try:
        from gui.app import main
        code = main()
    except BaseException:
        # The start failed before the GUI could show the error itself. The program's bootloader will
        # show it; the picture it put up while unpacking is taken down first, so as not to be in the way.
        try:
            import pyi_splash
            pyi_splash.close()
        except Exception:
            pass
        raise
    sys.exit(code)
