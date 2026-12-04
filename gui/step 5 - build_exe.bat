@echo off
rem ---------------------------------------------------------------------------------------------
rem Step 5: builds the GUI as a single program file, gui\dist\bach21.exe. That file runs on any
rem 64-bit Windows 10 or 11 PC without Python and without this project: copy it anywhere and
rem double-click it. Every trained model that the GUI lists is built into it, so train first
rem ("step 2 - train_bach_violin.bat" in the project folder).
rem
rem It uses the project's virtual environment (see "step 1 - setup_venv.bat") and on first use
rem installs into it what is still missing: the GUI's package (gui\requirements.txt, as step 4 does)
rem and PyInstaller, which packs the program (gui\build_requirements.txt, about 5 MB).
rem Building takes a few minutes. The steps are described at the top of gui\build_exe.py; what goes
rem into the program, and what is left out to keep it small, is in gui\bach21.spec.
rem
rem Options are passed on to build_exe.py, for example a program without the picture that is shown
rem while it unpacks itself:   "step 5 - build_exe.bat" --no-picture
rem ---------------------------------------------------------------------------------------------
setlocal
cd /d "%~dp0.."

call "%~dp0..\step 1 - setup_venv.bat"
if errorlevel 1 goto :failed

rem Each call installs a requirements file unless that was done before: see :ensure at the end.
call :ensure "%~dp0requirements.txt" "%VENV_DIR%\gui-requirements.installed" PySide6
if errorlevel 1 goto :failed
call :ensure "%~dp0build_requirements.txt" "%VENV_DIR%\gui-build-requirements.installed" PyInstaller
if errorlevel 1 goto :failed

"%VENV_PYTHON%" "%~dp0build_exe.py" %*
if errorlevel 1 goto :failed
set "EXIT_CODE=0"
goto :end

:failed
echo.
echo Building the program failed, see the messages above.
set "EXIT_CODE=1"

:end
rem Keep the window open when the script was started by double-clicking it.
echo %CMDCMDLINE% | findstr /i /c:" /c " >nul && pause
endlocal & exit /b %EXIT_CODE%

rem ---------------------------------------------------------------------------------------------
rem :ensure <requirements file> <stamp file> <module>
rem Installs the packages of a requirements file into the environment, unless they are up to date:
rem the stamp file is a copy of the requirements file as it was installed last, and the module is
rem one that the file provides (looked up, not imported, which would take seconds).
rem ---------------------------------------------------------------------------------------------
:ensure
if not exist "%~2" goto :ensure_install
fc /b "%~1" "%~2" >nul 2>nul
if errorlevel 1 goto :ensure_install
"%VENV_PYTHON%" -c "import importlib.util as u, sys; sys.exit(u.find_spec('%~3') is None)" >nul 2>nul
if errorlevel 1 goto :ensure_install
exit /b 0

:ensure_install
echo Installing the packages listed in gui\%~nx1 into %VENV_DIR% ...
"%VENV_PYTHON%" -m pip install -r "%~1"
if errorlevel 1 exit /b 1
copy /y "%~1" "%~2" >nul
exit /b 0
