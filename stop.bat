@echo off
rem Stop whatever is listening on ports 6446 (proxy), 6456 (Zen sidecar) and 25344 (WARP SOCKS5),
rem then wait until each port is really free.
rem
rem The old netstat/token parse was unreliable: it could resolve the PID as 0 (and
rem sometimes matched no line at all), so taskkill did nothing, the running server
rem stayed alive, and the next start died with "bind 10048" while the OLD code kept
rem serving - you would think you had restarted. Get-NetTCPConnection is
rem authoritative here, and "RemotePort -eq 0" isolates the listening socket so a
rem client connection is never killed.
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -Command "$err = 0; foreach ($port in 6446,6456,25344) { $p = Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue | Where-Object RemotePort -eq 0 | Select-Object -ExpandProperty OwningProcess -Unique; if (-not $p) { Write-Host ('No process is listening on port ' + $port + '.'); continue }; foreach ($x in $p) { Write-Host ('Stopping process ' + $x + ' on port ' + $port + '...'); Stop-Process -Id $x -Force -ErrorAction SilentlyContinue }; $free = $false; for ($i=0; $i -lt 40; $i++) { if (-not (Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue | Where-Object RemotePort -eq 0)) { $free = $true; break }; Start-Sleep -Milliseconds 250 }; if ($free) { Write-Host ('Port ' + $port + ' is free.') } else { Write-Host ('WARNING: port ' + $port + ' is still held after 10s.'); $err = 1 } }; exit $err"
exit /b %ERRORLEVEL%
