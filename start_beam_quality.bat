@echo off
setlocal
rem ============================================================
rem  AO-Shaping Beam Quality desktop console - one-click launcher
rem  Rebuilt 2026-12-01.
rem  Launch: python -m ao_shaping.gui.ccd.beam_quality  (PySide6)
rem
rem  Why this env matters:
rem   * The project venv python MUST be used. System python (3.15)
rem     has an incompatible numpy (cp314) and will fail to import.
rem   * PYTHONPATH must carry src;libs;libs\OOPAO (vendor SDKs in
rem     libs/ are not on pip's path).
rem   * Daheng gxipy + GigE UDP driver DLLs must be findable for
rem     the camera backends; SLM DLL dir is auto-discovered but
rem     kept on PATH as a fallback.
rem ============================================================

rem --- repo root = this script's folder (double-click safe) ---
set "ROOT=%~dp0"
cd /d "%ROOT%"

rem --- project venv python (NOT system python) ---
set "PY=%ROOT%.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [ERROR] venv python not found: %PY%
    echo         Run:  uv sync --extra torch-cu132
    pause
    exit /b 1
)

rem --- package / vendor SDK search paths ---
set "PYTHONPATH=%ROOT%src;%ROOT%libs;%ROOT%libs\OOPAO"

rem --- native DLL search (Daheng GigE UDP + gxipy, SLM fallback) ---
set "PATH=%ROOT%libs\Drv_UDPST\x64\Release;%ROOT%libs\gxipy;%ROOT%libs\santec_slm;%PATH%"

title AO-Shaping Beam Quality Console
echo Starting AO-Shaping Beam Quality console...
echo   python: %PY%
echo   PYTHONPATH: %PYTHONPATH%
echo.
echo   (pick "仿真源 (离线)" in the left source selector for an offline demo)
echo.

"%PY%" -m ao_shaping.gui.ccd.beam_quality
set "EXITCODE=%ERRORLEVEL%"

if not "%EXITCODE%"=="0" (
    echo.
    echo [ERROR] Beam Quality exited with code %EXITCODE%
    pause
)

endlocal
exit /b %EXITCODE%
