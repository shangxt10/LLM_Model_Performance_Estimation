@echo off
chcp 65001 >nul
REM ---------------------------------------------------------------------
REM restart_dashboard.bat -- one-click (re)start the llmperf streamlit dashboard
REM (单一 dashboard, v2 DAG simulator; v1 hide-ratio 模型已移除)
REM
REM Usage:
REM   - Double-click to run (port 8600, localhost)
REM   - Command line: restart_dashboard.bat [port] [all]
REM       restart_dashboard.bat                (default port 8600, localhost)
REM       restart_dashboard.bat 8600           (explicit port, localhost)
REM       restart_dashboard.bat 8600 all       (LAN access, bound to 0.0.0.0)
REM       restart_dashboard.bat all            (default port, LAN access)
REM
REM Behavior:
REM   1. Kill all running streamlit.exe processes
REM   2. Wait for the TCP socket to release
REM   3. Launch llmperf/dashboards/app.py in foreground (Ctrl+C to stop)
REM ---------------------------------------------------------------------

setlocal EnableDelayedExpansion

REM ---------------------------------------------------------------------
REM User-configurable env vars (passed to the streamlit process)
REM
REM Common toggles:
REM   LLMPERF_PROFILE=1  → dashboard 启动 + 每 candidate 仿真 stderr 输出 timing
REM                        log, 帮诊断"卡很久 / 哪个 candidate 慢"
REM   PYTHONUNBUFFERED=1 → Python stdout/stderr 强制不缓冲(辅助看实时日志)
REM ---------------------------------------------------------------------
set LLMPERF_PROFILE=1
set PYTHONUNBUFFERED=1

REM Parse args: [port] [all]
set PORT=8600
set BIND_ADDR=127.0.0.1
if not "%~1"=="" if /i not "%~1"=="all" set PORT=%~1
if /i "%~1"=="all" set BIND_ADDR=0.0.0.0
if /i "%~2"=="all" set BIND_ADDR=0.0.0.0

echo.
echo ==========================================
echo  llmperf dashboard restart
echo ==========================================

REM PROFILE info: 提示用户当前激活的诊断 env vars
if defined LLMPERF_PROFILE if "!LLMPERF_PROFILE!"=="1" (
    echo [*] LLMPERF_PROFILE=1 -- timing log will print to this terminal
    echo     ^(app.py startup + overview per-candidate sim timings^)
)
echo.

REM 1) Kill any running streamlit.exe
taskkill /F /IM streamlit.exe /T >nul 2>&1
if !errorlevel! equ 0 (
    echo [-] killed running streamlit.exe
) else (
    echo [-] no running streamlit found
)

REM 2) Wait for TCP socket to release (poll up to 2s)
set _RETRY=0
:wait_port
set _BUSY=0
netstat -ano | findstr /R /C:":%PORT% .*LISTENING" >nul 2>&1
if !errorlevel! equ 0 set _BUSY=1
if !_BUSY! equ 0 goto ports_ready
set /a _RETRY+=1
if !_RETRY! geq 20 goto ports_ready
ping -n 1 -w 100 127.255.255.254 >nul 2>&1
goto wait_port
:ports_ready
echo [-] port ready

REM 3) Switch to script directory (project root)
cd /d "%~dp0"

REM 4) Launch (foreground; Ctrl+C to stop)
echo.
echo [+] launching dashboard on port %PORT%
echo [+] URL:  http://localhost:%PORT%/  ^(v2 DAG simulator^)
if /i "%BIND_ADDR%"=="0.0.0.0" (
    echo [!] LAN access enabled ^(bound to 0.0.0.0^). Anyone on your network can connect.
) else (
    echo [+] localhost only ^(no Network URL^). Pass "all" as an arg to enable LAN access.
)
echo [+] Ctrl+C to stop.
echo.
uv run streamlit run llmperf/dashboards/app.py --server.address %BIND_ADDR% --server.port %PORT% --browser.gatherUsageStats false

endlocal
