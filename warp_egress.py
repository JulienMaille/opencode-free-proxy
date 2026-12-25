"""Local Cloudflare WARP egress exposed as a SOCKS5 proxy (wgcf + wireproxy).

Public SOCKS5 exits are all quota-spent (429 FreeUsageLimitError) even with the
correct OpenCode v2.6.x wire shape, while a fresh egress IP answers 200. wgcf
registers a free WARP WireGuard identity; wireproxy exposes it as a local
SOCKS5 endpoint (127.0.0.1:25344 by default). The proxy pool registers that
address as a static SOCKS5 exit, so Zen traffic still rides the SOCKS5 pool;
rotate() re-registers a new WARP identity when that exit answers 429.

Binaries are not committed; place them in data/warp/ (or set OPENCODE_WARP_DIR):
  wgcf.exe       https://github.com/ViRb3/wgcf/releases (v2.3.1)
  wireproxy.exe  https://github.com/windtf/wireproxy/releases (v1.1.3)
Disable with OPENCODE_WARP_SOCKS5=0.
"""
import os
import socket
import subprocess
import time
from pathlib import Path

_BASE_DIR = Path(__file__).resolve().parent
WARP_DIR = Path(os.environ.get("OPENCODE_WARP_DIR") or (_BASE_DIR / "data" / "warp"))
WARP_PORT = int(os.environ.get("OPENCODE_WARP_SOCKS_PORT", "25344"))
WARP_SOCKS_ADDR = f"127.0.0.1:{WARP_PORT}"
ENABLED = os.environ.get("OPENCODE_WARP_SOCKS5", "1").lower() not in ("0", "false", "no", "off")

_WGCF = Path(os.environ.get("OPENCODE_WARP_WGCF") or (WARP_DIR / "wgcf.exe"))
_WIREPROXY = Path(os.environ.get("OPENCODE_WARP_WIREPROXY") or (WARP_DIR / "wireproxy.exe"))
_ACCOUNT = WARP_DIR / "wgcf-account.toml"
_PROFILE = WARP_DIR / "wgcf-profile.conf"
_CONF = WARP_DIR / "wireproxy.conf"
_LOG = WARP_DIR / "wireproxy.log"
_proc: subprocess.Popen | None = None
_warned = False


def _log(msg: str) -> None:
    print(f"[warp] {msg}", flush=True)


def socks_alive(port: int = WARP_PORT, timeout: float = 0.8) -> bool:
    """True when a SOCKS5 server answers on 127.0.0.1:port."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout) as s:
            s.sendall(b"\x05\x01\x00")
            return s.recv(2) == b"\x05\x00"
    except OSError:
        return False


def _write_wireproxy_conf() -> None:
    profile = _PROFILE.read_text(encoding="utf-8")
    lines = [
        ln for ln in profile.splitlines()
        if ln.strip().lower() != "[socks5]" and not ln.strip().lower().startswith("bindaddress")
    ]
    text = "\n".join(lines).rstrip() + f"\n\n[Socks5]\nBindAddress = 127.0.0.1:{WARP_PORT}\n"
    _CONF.write_text(text, encoding="ascii", errors="ignore")


def _run_wgcf(args: list[str], timeout: float = 40.0) -> None:
    proc = subprocess.run(
        [str(_WGCF), *args], cwd=str(WARP_DIR), capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"wgcf {' '.join(args)} failed: {(proc.stderr or proc.stdout).strip()[:200]}")


def _kill_port(port: int) -> None:
    """Best-effort: kill a stale listener on the WARP SOCKS port (Windows)."""
    if os.name != "nt":
        return
    try:
        out = subprocess.run(
            ["netstat", "-ano"], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=10,
        ).stdout or ""
        for line in out.splitlines():
            parts = line.split()
            if (
                len(parts) >= 5
                and parts[0].upper().startswith("TCP")
                and parts[1].endswith(f":{port}")
                and parts[3].upper() == "LISTENING"
            ):
                subprocess.run(["taskkill", "/F", "/PID", parts[4]], capture_output=True, timeout=10)
    except Exception:
        pass


def _stop_proc(force_kill_port: bool = False) -> None:
    global _proc
    if _proc is not None:
        try:
            _proc.terminate()
            _proc.wait(timeout=5)
        except Exception:
            pass
        _proc = None
    if force_kill_port and socks_alive():
        _kill_port(WARP_PORT)
        time.sleep(0.5)


def _start_wireproxy() -> None:
    global _proc
    log = open(_LOG, "a", encoding="utf-8")
    _proc = subprocess.Popen(
        [str(_WIREPROXY), "-c", str(_CONF)], cwd=str(WARP_DIR), stdout=log, stderr=subprocess.STDOUT
    )
    try:
        deadline = time.time() + 25
        while time.time() < deadline:
            if _proc.poll() is not None:
                raise RuntimeError(f"wireproxy exited ({_proc.returncode}); see {_LOG}")
            if socks_alive():
                return
            time.sleep(0.4)
        raise RuntimeError("wireproxy SOCKS5 port did not come up")
    except Exception:
        _stop_proc(force_kill_port=True)
        raise


def ensure(force_new: bool = False) -> str | None:
    """Make the WARP-backed SOCKS5 exit available; return its address or None."""
    global _warned
    if not ENABLED:
        return None
    if socks_alive() and not force_new:
        return WARP_SOCKS_ADDR
    if not _WGCF.exists() or not _WIREPROXY.exists():
        if not _warned:
            _warned = True
            _log(f"wgcf.exe / wireproxy.exe not found in {WARP_DIR}; WARP SOCKS5 exit disabled")
        return None
    WARP_DIR.mkdir(parents=True, exist_ok=True)
    prev: dict[Path, bytes] = {}
    if force_new:
        _stop_proc(force_kill_port=True)
        for f in (_ACCOUNT, _PROFILE):
            try:
                prev[f] = f.read_bytes()
                f.unlink()
            except OSError:
                pass
    try:
        if not _ACCOUNT.exists():
            _run_wgcf(["register", "--accept-tos"])
        if not _PROFILE.exists():
            _run_wgcf(["generate"])
        _write_wireproxy_conf()
        _stop_proc(force_kill_port=True)
        _start_wireproxy()
    except Exception:
        if prev:
            # Cloudflare rate-limits registration (429); restore the previous
            # identity so the WARP exit keeps working instead of vanishing.
            for f, data in prev.items():
                try:
                    f.write_bytes(data)
                except OSError:
                    pass
            try:
                _stop_proc(force_kill_port=True)
                _write_wireproxy_conf()
                _start_wireproxy()
            except Exception:
                pass
        raise
    return WARP_SOCKS_ADDR


def rotate() -> str | None:
    """Re-register a fresh WARP identity (new egress IP) and restart wireproxy."""
    return ensure(force_new=True)


def shutdown() -> None:
    """Stop the local WARP SOCKS5 exit (server shutdown)."""
    _stop_proc(force_kill_port=True)
