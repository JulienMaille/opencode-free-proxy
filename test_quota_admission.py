"""Quota-probe transport tests: SOCKS5 helper + PinnedBridge tunnel (offline)."""
import asyncio

import quota_probe as qp


async def _start_echo_server():
    async def handle(reader, writer):
        try:
            while True:
                data = await reader.read(4096)
                if not data:
                    break
                writer.write(data)
                await writer.drain()
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


async def _start_fake_socks5(seen):
    """Minimal no-auth SOCKS5 server that dials the requested target."""

    async def handle(reader, writer):
        try:
            ver_n = await reader.readexactly(2)
            await reader.readexactly(ver_n[1])
            writer.write(b"\x05\x00")
            await writer.drain()
            head = await reader.readexactly(4)
            atyp = head[3]
            if atyp == 3:
                ln = (await reader.readexactly(1))[0]
                host = (await reader.readexactly(ln)).decode()
            elif atyp == 1:
                host = ".".join(str(b) for b in await reader.readexactly(4))
            else:
                raise OSError("unsupported atyp")
            port = int.from_bytes(await reader.readexactly(2), "big")
            seen.append((host, port))
            up_r, up_w = await asyncio.open_connection(host, port)
            writer.write(b"\x05\x00\x00\x01\x7f\x00\x00\x01\x00\x00")
            await writer.drain()

            async def pipe(a, b):
                try:
                    while True:
                        d = await a.read(4096)
                        if not d:
                            break
                        b.write(d)
                        await b.drain()
                except Exception:
                    pass
                finally:
                    try:
                        b.close()
                    except Exception:
                        pass

            await asyncio.gather(pipe(reader, up_w), pipe(up_r, writer), return_exceptions=True)
        except Exception:
            try:
                writer.close()
            except Exception:
                pass

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


async def _echo_and_socks():
    echo, echo_port = await _start_echo_server()
    seen = []
    socks, socks_port = await _start_fake_socks5(seen)
    return echo, echo_port, seen, socks, socks_port


def test_socks5_connect_and_pipe_tunnel_roundtrip():
    async def run():
        echo, echo_port, seen, socks, socks_port = await _echo_and_socks()
        try:
            r, w = await qp.socks5_connect(f"127.0.0.1:{socks_port}", "127.0.0.1", echo_port)
            w.write(b"ping")
            await w.drain()
            assert await asyncio.wait_for(r.readexactly(4), 5) == b"ping"
            assert seen == [("127.0.0.1", echo_port)]
            w.close()
        finally:
            echo.close()
            socks.close()

    asyncio.run(run())


def test_pinned_bridge_tunnels_through_its_exit():
    async def run():
        echo, echo_port, seen, socks, socks_port = await _echo_and_socks()
        bridge = qp.PinnedBridge(f"127.0.0.1:{socks_port}")
        port = await bridge.start()
        try:
            r, w = await asyncio.open_connection("127.0.0.1", port)
            w.write(f"CONNECT 127.0.0.1:{echo_port} HTTP/1.1\r\n\r\n".encode())
            await w.drain()
            head = await r.readuntil(b"\r\n\r\n")
            assert b"200 Connection Established" in head
            w.write(b"ping")
            await w.drain()
            assert await asyncio.wait_for(r.readexactly(4), 5) == b"ping"
            assert seen == [("127.0.0.1", echo_port)]
            w.close()
            await asyncio.sleep(0.05)
        finally:
            await bridge.close()
            echo.close()
            socks.close()

    asyncio.run(run())
