"""Official-shape exit quota probe for proxy_pool verification.

A candidate SOCKS5 exit first passes the transport check (models GET through
the exit). The Zen chat gate is separate: this module asks a Bun helper
(sidecar/quota_probe.mjs) to send the official OpenCode v2.2.3 request shape
through that exit, via a one-shot HTTP CONNECT bridge pinned to the exit
(Bun fetch cannot dial SOCKS5 itself; Bun still terminates TLS, so its
handshake fingerprint stays intact). Only kind == "ok" (HTTP 200 SSE) admits
the exit; quota / gate403 / error verdicts reject it.
"""
import asyncio
import os
import shutil
from pathlib import Path

import httpx

_BASE_DIR = Path(__file__).resolve().parent
_SIDECAR_DIR = _BASE_DIR / "sidecar"
_PROBE_SCRIPT = _SIDECAR_DIR / "quota_probe.mjs"
_BUN_FALLBACK = Path.home() / ".bun" / "bin" / ("bun.exe" if os.name == "nt" else "bun")


def find_bun() -> str | None:
    found = shutil.which("bun")
    if found:
        return found
    return str(_BUN_FALLBACK) if _BUN_FALLBACK.exists() else None


async def socks5_connect(addr: str, host: str, port: int, timeout: float = 8.0):
    exit_host, _, exit_port = addr.rpartition(":")
    reader, writer = await asyncio.wait_for(
        asyncio.open_connection(exit_host, int(exit_port)), timeout
    )
    try:
        writer.write(b"\x05\x01\x00")
        await writer.drain()
        if await asyncio.wait_for(reader.readexactly(2), timeout) != b"\x05\x00":
            raise OSError("SOCKS5 greeting refused")
        hb = host.encode("idna")
        writer.write(b"\x05\x01\x00\x03" + bytes([len(hb)]) + hb + port.to_bytes(2, "big"))
        await writer.drain()
        head = await asyncio.wait_for(reader.readexactly(4), timeout)
        if head[0] != 5 or head[1] != 0:
            raise OSError(f"SOCKS5 CONNECT failed (reply {head[1]})")
        atyp = head[3]
        if atyp == 1:
            await asyncio.wait_for(reader.readexactly(6), timeout)
        elif atyp == 3:
            ln = (await asyncio.wait_for(reader.readexactly(1), timeout))[0]
            await asyncio.wait_for(reader.readexactly(ln + 2), timeout)
        elif atyp == 4:
            await asyncio.wait_for(reader.readexactly(18), timeout)
        else:
            raise OSError("SOCKS5 bad address type")
        return reader, writer
    except BaseException:
        try:
            writer.close()
        except Exception:
            pass
        raise


async def pipe_tunnel(a_reader, a_writer, b_reader, b_writer) -> None:
    """Pipe bytes both ways until either side closes; then close the other."""
    async def pipe(src, dst):
        try:
            while True:
                data = await src.read(65536)
                if not data:
                    break
                dst.write(data)
                await dst.drain()
        except Exception:
            pass
        finally:
            try:
                dst.close()
            except Exception:
                pass

    tasks = [asyncio.ensure_future(pipe(a_reader, b_writer)),
             asyncio.ensure_future(pipe(b_reader, a_writer))]
    _done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)


class PinnedBridge:
    """One-shot HTTP CONNECT listener that dials every tunnel through one exit."""

    def __init__(self, exit_addr: str):
        self.exit_addr = exit_addr
        self.port: int | None = None
        self._server: asyncio.AbstractServer | None = None
        self._writers: list[asyncio.StreamWriter] = []

    async def start(self) -> int:
        async def handle(reader, writer):
            up_writer = None
            self._writers.append(writer)
            try:
                head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10)
                parts = head.split(b"\r\n", 1)[0].decode("latin1").split()
                if len(parts) < 2 or parts[0].upper() != "CONNECT":
                    writer.write(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")
                    await writer.drain()
                    return
                host, _, port_text = parts[1].rpartition(":")
                up_reader, up_writer = await socks5_connect(self.exit_addr, host, int(port_text))
                self._writers.append(up_writer)
                writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                await writer.drain()

                await pipe_tunnel(reader, writer, up_reader, up_writer)
            except Exception:
                try:
                    writer.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
                    await writer.drain()
                except Exception:
                    pass
            finally:
                for w in (up_writer, writer):
                    if w is not None:
                        try:
                            w.close()
                        except Exception:
                            pass

        self._server = await asyncio.start_server(handle, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self.port

    async def close(self):
        if self._server is not None:
            self._server.close()
            self._server = None
        for w in self._writers:
            try:
                w.close()
            except Exception:
                pass
        self._writers.clear()


class QuotaProber:
    """Lazily starts sidecar/quota_probe.mjs under Bun and probes single exits."""

    def __init__(self):
        self._proc = None
        self._port: int | None = None
        self._client: httpx.AsyncClient | None = None
        self._lock: asyncio.Lock | None = None
        self._unavailable_logged = False

    async def _ensure(self) -> bool:
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            if self._port is not None:
                return True
            bun = find_bun()
            if not bun or not _PROBE_SCRIPT.exists():
                if not self._unavailable_logged:
                    self._unavailable_logged = True
                    print("[quota-probe] bun or sidecar/quota_probe.mjs unavailable; transport-only verification", flush=True)
                return False
            if self._client is None:
                self._client = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(30.0))
            proc = await asyncio.create_subprocess_exec(
                bun, str(_PROBE_SCRIPT),
                cwd=str(_SIDECAR_DIR),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            port = None

            async def _read_ready():
                nonlocal port
                while True:
                    line = await proc.stdout.readline()
                    if not line:
                        return
                    text = line.decode("utf-8", errors="replace").strip()
                    if text.startswith("READY "):
                        port = int(text.split()[1])
                        return

            try:
                await asyncio.wait_for(_read_ready(), timeout=10)
            except Exception:
                port = None
            if port is None:
                try:
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=3)
                except Exception:
                    pass
                if not self._unavailable_logged:
                    self._unavailable_logged = True
                    print("[quota-probe] helper did not start; transport-only verification", flush=True)
                return False
            self._proc = proc
            self._port = port
            return True

    async def _stop_proc(self):
        proc, self._proc = self._proc, None
        self._port = None
        if proc is not None:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=3)
            except Exception:
                pass

    async def probe(self, exit_addr: str) -> dict | None:
        """Official-shape probe verdict for one exit, or None if the helper is unavailable."""
        if not await self._ensure():
            return None
        bridge = PinnedBridge(exit_addr)
        try:
            port = await bridge.start()
            resp = await self._client.post(
                f"http://127.0.0.1:{self._port}/probe",
                json={"proxy": f"http://127.0.0.1:{port}"},
            )
            data = resp.json()
            return data if isinstance(data, dict) else None
        except Exception:
            # Helper died mid-probe: reset so the next probe restarts it.
            await self._stop_proc()
            return None
        finally:
            await bridge.close()

    async def close(self):
        await self._stop_proc()
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:
                pass
            self._client = None


quota_prober = QuotaProber()
