@echo off
rem ---------------------------------------------------------------------------------------------
rem Step 1: makes sure the project's own virtual environment exists and has every package that
rem requirements.txt lists. The environment lives in your user folder, in
rem %USERPROFILE%\.venvs\bach21 (for example C:\Users\<you>\.venvs\bach21), not in the project
rem folder, and nothing is installed into your system Python.
rem Double-click it to set up the environment by itself. Steps 2 to 6 ("step 2 - train_bach_violin.bat",
rem "step 3 - generate_bach_violin.bat", "gui\step 4 - run_gui.bat", "gui\step 5 - build_exe.bat" and
rem "web\step 6 - build_web.bat") run it first as well, so they also work without it. On success it
rem sets VENV_PYTHON to the environment's python.exe and VENV_DIR to its folder, for the step that
rem called it.
rem
rem Optional: set BACH21_TORCH_INDEX_URL to install a GPU build of PyTorch, for example
rem   set BACH21_TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
rem (the default from PyPI is the CPU build).
rem Optional: set BACH21_VENV_DIR to put the environment somewhere else.
rem Delete the environment's folder to start over.
rem ---------------------------------------------------------------------------------------------

rem This script lives in the project folder itself.
for %%I in ("%~dp0.") do set "PROJECT_DIR=%%~fI"
if defined BACH21_VENV_DIR (
    set "VENV_DIR=%BACH21_VENV_DIR%"
) else (
    set "VENV_DIR=%USERPROFILE%\.venvs\bach21"
)
set "VENV_PYTHON=%VENV_DIR%\Scripts\python.exe"
set "REQUIREMENTS=%PROJECT_DIR%\requirements.txt"
set "STAMP=%VENV_DIR%\requirements.installed"

if exist "%VENV_PYTHON%" goto :check

call :find_python
if errorlevel 1 goto :failed
echo Creating the virtual environment in %VENV_DIR% ...
%BASE_PYTHON% -m venv "%VENV_DIR%"
if errorlevel 1 goto :venv_failed

:check
rem Up to date when requirements.txt is unchanged since the last install and every package is there.
rem The packages are only looked up, not imported: importing PyTorch and music21 takes seconds, and
rem the step that called this one imports them anyway.
if not exist "%STAMP%" goto :install
fc /b "%REQUIREMENTS%" "%STAMP%" >nul 2>nul
if errorlevel 1 goto :install
"%VENV_PYTHON%" -c "import importlib.util as u, sys; sys.exit(any(u.find_spec(m) is None for m in ('music21', 'torch', 'numpy', 'tqdm', 'matplotlib', 'pandas', 'scipy')))" >nul 2>nul
if errorlevel 1 goto :install
goto :ready

:install
echo Installing the dependencies from requirements.txt into %VENV_DIR% ...
echo (the first time this downloads several hundred MB, mostly PyTorch)
if not defined BACH21_TORCH_INDEX_URL goto :install_requirements
set "TORCH_REQUIREMENT="
for /f "usebackq delims=" %%L in (`findstr /b /i /c:"torch" "%REQUIREMENTS%"`) do set "TORCH_REQUIREMENT=%%L"
if not defined TORCH_REQUIREMENT set "TORCH_REQUIREMENT=torch"
"%VENV_PYTHON%" -m pip install "%TORCH_REQUIREMENT%" --index-url "%BACH21_TORCH_INDEX_URL%"
if errorlevel 1 goto :install_failed

:install_requirements
"%VENV_PYTHON%" -m pip install -r "%REQUIREMENTS%"
if errorlevel 1 goto :install_failed
copy /y "%REQUIREMENTS%" "%STAMP%" >nul
goto :ready

:venv_failed
echo Could not create the virtual environment in %VENV_DIR%.
goto :failed

:install_failed
echo Installing the dependencies failed. Check the messages above and your internet connection,
echo then run the script again. Deleting the folder %VENV_DIR% starts from scratch.
goto :failed

:ready
echo The environment in %VENV_DIR% is ready.
set "SETUP_RESULT=0"
goto :finish

:failed
set "SETUP_RESULT=1"

:finish
rem When this file itself was double-clicked (not called by another step, and not run in an open
rem terminal), keep the window open so that the messages can be read.
echo %CMDCMDLINE% | findstr /i /l /c:"%~nx0" >nul && pause
exit /b %SETUP_RESULT%

:find_python
rem Python 3.11 or newer is needed. Tries the "py" launcher with known-good versions first,
rem then any Python 3 it knows, then "python" on PATH.
set "BASE_PYTHON="
for %%V in (3.13 3.12 3.11 3.14 3) do (
    py -%%V -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
    if not errorlevel 1 (
        set "BASE_PYTHON=py -%%V"
        goto :found_python
    )
)
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if not errorlevel 1 (
    set "BASE_PYTHON=python"
    goto :found_python
)
echo Python 3.11 or newer was not found.
echo Install it from https://www.python.org/downloads/ and run this script again.
exit /b 1

:found_python
echo Using %BASE_PYTHON% to create the virtual environment.
exit /b 0
