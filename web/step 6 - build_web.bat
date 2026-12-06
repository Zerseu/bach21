@echo off
rem ---------------------------------------------------------------------------------------------
rem Step 6: builds the GUI as a web page, web\dist\bach, ready to upload to the web space at
rem https://amarinescu.ro/bach/ (the address and the texts for search engines are in web\site.ini).
rem The page needs no server of its own: the network composes, the music is engraved and the violin
rem plays in the visitor's browser, so the folder simply goes next to WordPress's files. How to
rem upload it, and how to tell search engines about it, is in web\README.md.
rem Every trained model that the GUI lists goes onto the page, so train first
rem ("step 2 - train_bach_violin.bat" in the project folder).
rem
rem It uses the project's virtual environment (see "step 1 - setup_venv.bat") and on first use
rem installs into it what is still missing: the GUI's package, whose code draws the icons and the
rem picture shown when the page is shared (gui\requirements.txt, as step 4 does), and fontTools with
rem Brotli, which make the page's small fonts (web\build_requirements.txt, about 5 MB).
rem If Node.js is installed (https://nodejs.org), the build also runs the page's own code once and
rem checks that it composes exactly what Python composes; without it, open check.html instead.
rem Building takes a minute or two. The steps are described at the top of web\build_web.py.
rem
rem When the script is double-clicked, it offers afterwards to show the page in the browser, from
rem this computer, at http://localhost:8021/bach/. Options are passed on to build_web.py:
rem    "step 6 - build_web.bat" --serve          build, then show the page
rem    "step 6 - build_web.bat" --serve-only     only show the last build again
rem    "step 6 - build_web.bat" --no-check       skip the check under Node.js
rem ---------------------------------------------------------------------------------------------
setlocal
cd /d "%~dp0.."

rem Started by double-clicking (Explorer runs it as cmd /c "...")? Then the window must stay open.
set "DOUBLE_CLICKED="
echo %CMDCMDLINE% | findstr /i /c:" /c " >nul && set "DOUBLE_CLICKED=1"

call "%~dp0..\step 1 - setup_venv.bat"
if errorlevel 1 goto :failed

rem Each call installs a requirements file unless that was done before: see :ensure at the end.
rem The GUI's stamp file is the one steps 4 and 5 use, so its package is installed only once.
call :ensure "%~dp0..\gui\requirements.txt" "%VENV_DIR%\gui-requirements.installed" PySide6
if errorlevel 1 goto :failed
call :ensure "%~dp0build_requirements.txt" "%VENV_DIR%\web-build-requirements.installed" fontTools
if errorlevel 1 goto :failed

"%VENV_PYTHON%" "%~dp0build_web.py" %*
if errorlevel 1 goto :failed
set "EXIT_CODE=0"

rem Double-clicked, without options: offer the preview (with options, --serve asks for it).
if not defined DOUBLE_CLICKED goto :end
if not "%~1"=="" goto :end
echo.
choice /c PN /n /m "Press P to look at the page in your browser now, or N to finish: "
if errorlevel 2 goto :end
"%VENV_PYTHON%" "%~dp0build_web.py" --serve-only
goto :end

:failed
echo.
echo Building the web page failed, see the messages above.
set "EXIT_CODE=1"

:end
rem Keep the window open when the script was started by double-clicking it.
if defined DOUBLE_CLICKED pause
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
echo Installing the packages listed in %~1 into %VENV_DIR% ...
"%VENV_PYTHON%" -m pip install -r "%~1"
if errorlevel 1 exit /b 1
copy /y "%~1" "%~2" >nul
exit /b 0
