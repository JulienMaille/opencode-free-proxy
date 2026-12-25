@echo off
setlocal
title opencode-free-proxy
cd /d "%~dp0"

rem Free the port first. A surviving server makes this one die with "bind 10048"
rem while the old code keeps serving, so the restart would silently do nothing.
call "%~dp0stop.bat"
if errorlevel 1 echo WARNING: port 6446 was not released; the new server may fail to bind.

rem Zen: sidecar = vendored zen-proxy (12errh/zen-proxy, see sidecar/NOTICE.md)
rem under Bun on 127.0.0.1:6456 (OpenCode v2.6.x wire shape). Its upstream
rem traffic rides the local WARP-backed SOCKS5 exit (HTTPS_PROXY -> bridge ->
rem wireproxy on 127.0.0.1:25344, data\warp\wgcf.exe + wireproxy.exe); a 429
rem rotates to a fresh WARP identity. Needs bun (PATH or %%USERPROFILE%%\.bun\bin\bun.exe).
rem Without bun, Zen requests return 502 until Bun is installed.
set "ZEN_SIDECAR_URL=http://127.0.0.1:6456"
set OPENCODE_ENABLE_EXA=1
echo Starting opencode-free-proxy on http://127.0.0.1:6446 ...
echo Keep this window open while using it. Stop with Ctrl+C or stop.bat.
python server.py
if errorlevel 1 pause
