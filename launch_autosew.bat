@echo off
setlocal EnableExtensions

set "REPO_ROOT=%~dp0"
if "%REPO_ROOT:~-1%"=="\" set "REPO_ROOT=%REPO_ROOT:~0,-1%"

if defined PYTHONPATH (
    set "PYTHONPATH=%REPO_ROOT%;%PYTHONPATH%"
) else (
    set "PYTHONPATH=%REPO_ROOT%"
)

set "VENV_PY=%REPO_ROOT%\.venv\Scripts\python.exe"

if "%~1"=="" goto :default_ui
if /I "%~1"=="--help" goto :show_help
if /I "%~1"=="-h" goto :show_help

if exist "%VENV_PY%" goto :cli_venv
where uv >nul 2>nul
if %ERRORLEVEL%==0 goto :cli_uv
goto :cli_sys

:cli_venv
"%VENV_PY%" -m core_engine.cli %*
exit /b %ERRORLEVEL%

:cli_uv
uv run --project "%REPO_ROOT%" python -m core_engine.cli %*
exit /b %ERRORLEVEL%

:cli_sys
python -m core_engine.cli %*
exit /b %ERRORLEVEL%

:default_ui
if exist "%VENV_PY%" goto :ui_venv
where uv >nul 2>nul
if %ERRORLEVEL%==0 goto :ui_uv
goto :ui_sys

:ui_venv
"%VENV_PY%" -m core_engine.cli ui
exit /b %ERRORLEVEL%

:ui_uv
uv run --project "%REPO_ROOT%" python -m core_engine.cli ui
exit /b %ERRORLEVEL%

:ui_sys
python -m core_engine.cli ui
exit /b %ERRORLEVEL%

:show_help
echo CLO_AutoSewing_Lab Windows Launcher
echo Usage: launch_autosew.bat [ui^|doctor^|run^|batch^|config^|retrain] [options...]
echo   No arguments launches `autosew ui` (pass `--open-browser` to open browser).
echo.
if exist "%VENV_PY%" goto :help_venv
where uv >nul 2>nul
if %ERRORLEVEL%==0 goto :help_uv
goto :help_sys

:help_venv
"%VENV_PY%" -m core_engine.cli --help
exit /b %ERRORLEVEL%

:help_uv
uv run --project "%REPO_ROOT%" python -m core_engine.cli --help
exit /b %ERRORLEVEL%

:help_sys
python -m core_engine.cli --help
exit /b %ERRORLEVEL%
