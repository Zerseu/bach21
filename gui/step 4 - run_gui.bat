@echo off
rem ---------------------------------------------------------------------------------------------
rem Step 4: starts the bach21 GUI: choose a trained model, write a seed phrase on a staff, and let
rem the model continue it. Train a model first ("step 2 - train_bach_violin.bat" in the project folder).
rem
rem It uses the project's virtual environment (see "step 1 - setup_venv.bat"), and on first use also
rem installs the GUI's own package into it: PySide6, about 80 MB, listed in gui\requirements.txt.
rem The GUI then starts without a console window, and this window closes.
rem ---------------------------------------------------------------------------------------------
setlocal
cd /d "%~dp0.."

call "%~dp0..\step 1 - setup_venv.bat"
if errorlevel 1 goto :failed

rem Up to date when gui\requirements.txt is unchanged since the last install and PySide6 is there
rem (looked up, not imported, so the GUI's splash screen is on the screen as soon as possible).
set "GUI_REQUIREMENTS=%~dp0requirements.txt"
set "GUI_STAMP=%VENV_DIR%\gui-requirements.installed"
if not exist "%GUI_STAMP%" goto :install
fc /b "%GUI_REQUIREMENTS%" "%GUI_STAMP%" >nul 2>nul
if errorlevel 1 goto :install
"%VENV_PYTHON%" -c "import importlib.util as u, sys; sys.exit(u.find_spec('PySide6') is None)" >nul 2>nul
if errorlevel 1 goto :install
goto :start

:install
echo Installing the GUI's dependencies from gui\requirements.txt into %VENV_DIR% ...
"%VENV_PYTHON%" -m pip install -r "%GUI_REQUIREMENTS%"
if errorlevel 1 goto :failed
copy /y "%GUI_REQUIREMENTS%" "%GUI_STAMP%" >nul

:start
rem pythonw.exe is the windowless Python; errors are shown in a dialog by the GUI itself.
start "" "%VENV_DIR%\Scripts\pythonw.exe" "%~dp0bach21_gui.py"
set "EXIT_CODE=0"
goto :end

:failed
echo.
echo Starting the GUI failed, see the messages above.
set "EXIT_CODE=1"
rem Keep the window open when the script was started by double-clicking it.
echo %CMDCMDLINE% | findstr /i /c:" /c " >nul && pause

:end
endlocal & exit /b %EXIT_CODE%
