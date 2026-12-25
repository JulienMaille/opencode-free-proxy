@echo off
setlocal
cd /d "%~dp0"

rem Same port-free step as start.bat: without it this variant dies on "bind 10048"
rem whenever a server already runs.
call "%~dp0stop.bat"
if errorlevel 1 echo WARNING: port 6446 was not released; the new server may fail to bind.

rem Same setup as start.bat (zen-proxy sidecar under Bun, direct egress).
set "ZEN_SIDECAR_URL=http://127.0.0.1:6456"
python server.py --no-proxy-pool
