"""Sidecar pool-egress tests: PoolEgressBridge CONNECT via a pool exit,
_sidecar_forward 429/200 pool reporting, static WARP exit registration."""
import asyncio
import json
import sys
import time

_argv = sys.argv
sys.argv = [sys.argv[0]]
import server as srv  # noqa: E402
import proxy_pool as pp  # noqa: E402
sys.argv = _argv


def test_pool_egress_bridge_tunnels_via_selected_exit(monkeypatch):
    from test_quota_admission import _start_echo_server, _start_fake_socks5

    async def run():
        echo, echo_port = await _start_echo_server()
        seen = []
        socks, socks_port = await _start_fake_socks5(seen)
        events = []

        async def fake_select(wait=0.0):
            events.append("select")
            return {"address": f"127.0.0.1:{socks_port}"}

        monkeypatch.setattr(srv.proxy_pool, "select", fake_select)

        bridge = srv.PoolEgressBridge(port=0)
        await bridge.start()
        port = bridge._server.sockets[0].getsockname()[1]
        try:
            r, w = await asyncio.open_connection("127.0.0.1", port)
            target = f"127.0.0.1:{echo_port}"
            w.write(f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode())
            await w.drain()
            head = await r.readuntil(b"\r\n\r\n")
            assert b"200 Connection Established" in head
            w.write(b"ping")
            await w.drain()
            assert await asyncio.wait_for(r.readexactly(4), 5) == b"ping"
            assert seen == [("127.0.0.1", echo_port)]
            assert f"127.0.0.1:{socks_port}" in bridge._tunnel_exit.values()
            w.close()
            await asyncio.wait_for(bridge._server.wait_closed(), 5) if False else None
            await asyncio.sleep(0.05)
        finally:
            await bridge.close()
            echo.close()
            socks.close()
        assert "select" in events

    asyncio.run(run())


def test_sidecar_forward_reports_pool_outcome_and_closes_tunnel(monkeypatch, tmp_path):
    from test_sidecar_delegate import _FakeSidecarResp, _make_request, _read_streaming, _wire_sidecar

    calls = []
    closed = []

    class _Bridge:
        def close_tunnels(self, target, exit_addr=None):
            closed.append((target, exit_addr))

    srv.proxy_pool.add_static_exit("127.0.0.1:25344", "warp", verified=True)

    def _ratelimit(addr=None, **kw):
        calls.append(("ratelimit", addr))
        srv.proxy_pool.current = None

    monkeypatch.setattr(srv.proxy_pool, "report_ratelimit", _ratelimit)
    monkeypatch.setattr(srv, "_zen_bridge", _Bridge())

    async def fake_rotate(addr, retry=True):
        calls.append(("rotate", addr))
        return False

    monkeypatch.setattr(srv, "_maybe_rotate_warp_exit", fake_rotate)

    _wire_sidecar(monkeypatch, tmp_path, _FakeSidecarResp(status=429, chunks=[b'{"error":{"type":"FreeUsageLimitError"}}']))

    async def run_429():
        out = await srv._sidecar_forward(_make_request("/v1/chat/completions", {}), {"model": "m"})
        await asyncio.sleep(0.05)
        return out

    out = asyncio.run(run_429())
    assert out.status_code == 429
    assert ("ratelimit", "127.0.0.1:25344") in calls
    assert ("rotate", "127.0.0.1:25344") in calls
    assert closed == [("opencode.ai:443", "127.0.0.1:25344")]
    assert _read_streaming(out) == b'{"error":{"type":"FreeUsageLimitError"}}'

    _wire_sidecar(monkeypatch, tmp_path, _FakeSidecarResp(status=200, chunks=[b'{"choices":[]}']))
    out = asyncio.run(srv._sidecar_forward(_make_request("/v1/chat/completions", {}), {"model": "m"}))
    assert out.status_code == 200
    assert _read_streaming(out) == b'{"choices":[]}'


def test_sidecar_forward_closes_dropped_stream(monkeypatch):
    from test_sidecar_delegate import _FakeSidecarResp, _make_request, _wire_sidecar

    class _DroppingResp(_FakeSidecarResp):
        async def aiter_bytes(self):
            yield b"partial"
            raise RuntimeError("stream dropped")

    resp = _DroppingResp(status=200, chunks=[b""])
    _wire_sidecar(monkeypatch, None, resp)
    out = asyncio.run(srv._sidecar_forward(_make_request("/v1/chat/completions", {}), {"model": "m"}))

    async def consume():
        try:
            async for _ in out.body_iterator:
                pass
        except RuntimeError:
            pass

    asyncio.run(consume())
    assert resp.closed is True


def test_sidecar_forward_retries_after_warp_rotation(monkeypatch):
    from test_sidecar_delegate import _FakeSidecarResp, _make_request, _read_streaming

    calls = []
    closed = []
    first = _FakeSidecarResp(status=429, chunks=[b'{"error":{"type":"FreeUsageLimitError"}}'])
    second = _FakeSidecarResp(status=200, chunks=[b'{"choices":[{"message":{"content":"OK"}}]}'])

    class _MultiSidecar:
        def __init__(self):
            self.calls = []

        def build_request(self, method, url, json=None, headers=None):
            return {"method": method, "url": url, "json": json, "headers": headers or {}}

        async def send(self, req, stream=False):
            self.calls.append(req)
            return first if len(self.calls) == 1 else second

    class _Bridge:
        def close_tunnels(self, target, exit_addr=None):
            closed.append((target, exit_addr))

    srv.proxy_pool.add_static_exit("127.0.0.1:25344", "warp", verified=True)

    async def fake_rotate(addr, retry=True):
        calls.append(("rotate", addr))
        srv.proxy_pool.add_static_exit(addr, "warp", verified=True)
        return True

    def _ratelimit(addr=None, **kw):
        calls.append(("ratelimit", addr))
        srv.proxy_pool.current = None

    monkeypatch.setattr(srv, "ZEN_SIDECAR_URL", "http://127.0.0.1:6456")
    monkeypatch.setattr(srv, "_sidecar_http", _MultiSidecar())
    monkeypatch.setattr(srv, "_zen_bridge", _Bridge())
    monkeypatch.setattr(srv, "_maybe_rotate_warp_exit", fake_rotate)
    monkeypatch.setattr(srv.proxy_pool, "report_ratelimit", _ratelimit)

    body = {"model": "big-pickle", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    out = asyncio.run(srv._sidecar_forward(_make_request("/v1/chat/completions", body), body))
    assert out.status_code == 200
    fake = srv._sidecar_http
    assert len(fake.calls) == 2, "the same request must be retried after rotation"
    assert fake.calls[0]["json"] == body == fake.calls[1]["json"]
    assert first.closed is True, "the 429 response is released before retrying"
    assert ("ratelimit", "127.0.0.1:25344") in calls
    assert ("rotate", "127.0.0.1:25344") in calls
    assert closed == [("opencode.ai:443", "127.0.0.1:25344")]
    assert _read_streaming(out) == b'{"choices":[{"message":{"content":"OK"}}]}'


def test_sidecar_open_retries_429_even_when_pool_current_was_cleared(monkeypatch):
    """A concurrent 429 must retry using the known WARP exit, not return 429."""
    from test_sidecar_delegate import _FakeSidecarResp

    first = _FakeSidecarResp(status=429, chunks=[b'{"error":{"type":"FreeUsageLimitError"}}'])
    second = _FakeSidecarResp(status=200, chunks=[b'{"choices":[{"message":{"content":"OK"}}]}'])

    class _MultiSidecar:
        def __init__(self):
            self.calls = 0

        def build_request(self, method, url, json=None, headers=None):
            return {"method": method, "url": url, "json": json, "headers": headers or {}}

        async def send(self, req, stream=False):
            self.calls += 1
            return first if self.calls == 1 else second

    class _Bridge:
        def close_tunnels(self, target, exit_addr=None):
            pass

    srv.proxy_pool.add_static_exit("127.0.0.1:25344", "warp", verified=True)
    srv.proxy_pool.report_ratelimit("127.0.0.1:25344")  # another request started rotation
    calls = []

    async def fake_rotate(addr, retry=True):
        calls.append(("rotate", addr))
        srv.proxy_pool.add_static_exit(addr, "warp", verified=True)
        return True

    monkeypatch.setattr(srv, "ZEN_SIDECAR_URL", "http://127.0.0.1:6456")
    monkeypatch.setattr(srv, "_sidecar_http", _MultiSidecar())
    monkeypatch.setattr(srv, "_zen_bridge", _Bridge())
    monkeypatch.setattr(srv, "_maybe_rotate_warp_exit", fake_rotate)

    async def run():
        resp = await srv._sidecar_open("/v1/chat/completions", {"model": "m"})
        raw = await resp.aread()
        await resp.aclose()
        return resp.status_code, raw

    status, raw = asyncio.run(run())
    assert status == 200, "cleared pool.current must not skip the retry"
    assert raw == b'{"choices":[{"message":{"content":"OK"}}]}'
    assert srv._sidecar_http.calls == 2
    assert calls == [("rotate", "127.0.0.1:25344")]


def test_pool_select_waits_briefly_for_exit_during_rotation():
    import time as _time

    pool = pp.ProxyPool()
    pool.report_ratelimit("127.0.0.1:25344")  # simulate cleared during rotation

    async def run():
        async def register_later():
            await asyncio.sleep(0.15)
            pool.add_static_exit("127.0.0.1:25344", "warp", verified=True)

        task = asyncio.ensure_future(register_later())
        started = _time.monotonic()
        entry = await pool.select(wait=2.0)
        elapsed = _time.monotonic() - started
        await task
        return entry, elapsed

    entry, elapsed = asyncio.run(run())
    assert entry and entry["address"] == "127.0.0.1:25344"
    assert elapsed >= 0.1


def test_pool_select_wait_times_out_without_exit():
    pool = pp.ProxyPool()

    async def run():
        return await pool.select(wait=0.1)

    assert asyncio.run(run()) is None


def test_rotate_waiters_share_one_failed_rotation(monkeypatch):
    import warp_egress

    srv._warp_generation = 0
    srv._warp_last_ok = False
    srv._warp_rotate_lock = None
    calls = []

    async def fake_rotate(addr, retry=True):
        calls.append(addr)
        await asyncio.sleep(0.05)
        return False

    monkeypatch.setattr(srv, "_maybe_rotate_warp_exit", fake_rotate)

    async def run():
        return await asyncio.gather(
            srv._rotate_warp_for_retry(warp_egress.WARP_SOCKS_ADDR, retry=True),
            srv._rotate_warp_for_retry(warp_egress.WARP_SOCKS_ADDR, retry=True),
        )

    results = asyncio.run(run())
    assert results == [False, False]
    assert calls == [warp_egress.WARP_SOCKS_ADDR], "waiters must not start a second rotation"


def test_sidecar_open_ignores_non_quota_429(monkeypatch):
    from test_sidecar_delegate import _FakeSidecarResp

    resp = _FakeSidecarResp(
        status=429,
        chunks=[b'{"error":{"type":"RateLimitError","message":"Too many requests"}}'],
    )

    class _Sidecar:
        calls = 0

        def build_request(self, method, url, json=None, headers=None):
            return {"url": url}

        async def send(self, req, stream=False):
            self.calls += 1
            return resp

    bridge_calls = []

    class _Bridge:
        def close_tunnels(self, target, exit_addr=None):
            bridge_calls.append((target, exit_addr))

    srv.proxy_pool.add_static_exit("127.0.0.1:25344", "warp", verified=True)
    monkeypatch.setattr(srv, "ZEN_SIDECAR_URL", "http://127.0.0.1:6456")
    monkeypatch.setattr(srv, "_sidecar_http", _Sidecar())
    monkeypatch.setattr(srv, "_zen_bridge", _Bridge())

    async def fake_rotate(addr, retry=True):
        raise AssertionError("non-quota 429 must not rotate")

    monkeypatch.setattr(srv, "_maybe_rotate_warp_exit", fake_rotate)

    async def run():
        r = await srv._sidecar_open("/v1/chat/completions", {"model": "m"})
        body = await r.aread()
        await r.aclose()
        return r.status_code, body

    status, body = asyncio.run(run())
    assert status == 429
    assert b"Too many requests" in body
    assert srv._sidecar_http.calls == 1
    assert bridge_calls == []


def test_sidecar_open_retries_anthropic_shaped_quota_429(monkeypatch):
    from test_sidecar_delegate import _FakeSidecarResp

    first = _FakeSidecarResp(
        status=429,
        chunks=[b'{"type":"error","error":{"type":"rate_limit_error","message":"Free usage limit reached."}}'],
    )
    second = _FakeSidecarResp(status=200, chunks=[b'{"choices":[]}'])

    class _Sidecar:
        def __init__(self):
            self.calls = 0

        def build_request(self, method, url, json=None, headers=None):
            return {"url": url}

        async def send(self, req, stream=False):
            self.calls += 1
            return first if self.calls == 1 else second

    class _Bridge:
        def close_tunnels(self, target, exit_addr=None):
            pass

    srv.proxy_pool.add_static_exit("127.0.0.1:25344", "warp", verified=True)
    srv._warp_generation = 0
    srv._warp_last_ok = False
    srv._warp_rotate_lock = None
    rotated = []

    async def fake_rotate(addr, retry=True):
        rotated.append(addr)
        srv.proxy_pool.add_static_exit(addr, "warp", verified=True)
        return True

    monkeypatch.setattr(srv, "ZEN_SIDECAR_URL", "http://127.0.0.1:6456")
    monkeypatch.setattr(srv, "_sidecar_http", _Sidecar())
    monkeypatch.setattr(srv, "_zen_bridge", _Bridge())
    monkeypatch.setattr(srv, "_maybe_rotate_warp_exit", fake_rotate)

    async def run():
        r = await srv._sidecar_open("/v1/messages", {"model": "m"})
        body = await r.aread()
        await r.aclose()
        return r.status_code, body

    status, body = asyncio.run(run())
    assert status == 200 and body == b'{"choices":[]}'
    assert rotated == ["127.0.0.1:25344"]


def test_ollama_upstream_forwards_stop(monkeypatch):
    captured = {}

    async def fake_result(payload, stream):
        captured["payload"] = payload
        return ("data", {"choices": []})

    monkeypatch.setattr(srv, "_sidecar_ollama_result", fake_result)
    kind, _ = asyncio.run(
        srv._ollama_upstream(
            None, None, "big-pickle", [], None, False, 20,
            {"temperature": 0.2, "stop": ["END"]},
            {"temperature": 0.2, "top_p": 0.9},
        )
    )
    assert kind == "data"
    assert captured["payload"]["stop"] == ["END"]
    assert captured["payload"]["temperature"] == 0.2


def test_ollama_details_tolerates_non_string_name():
    d = srv._ollama_details(123)
    assert d["digest"].startswith("sha256:")


def test_sidecar_open_retries_stale_429_without_rotating_fresh_identity(monkeypatch):
    from test_sidecar_delegate import _FakeSidecarResp

    first = _FakeSidecarResp(status=429, chunks=[b'{"error":{"type":"FreeUsageLimitError"}}'])
    second = _FakeSidecarResp(status=200, chunks=[b'{"choices":[]}'])

    class _Sidecar:
        def __init__(self):
            self.calls = 0

        def build_request(self, method, url, json=None, headers=None):
            return {"url": url}

        async def send(self, req, stream=False):
            self.calls += 1
            if self.calls == 1:
                # Another request rotated the identity while this one was in flight.
                srv._warp_generation += 1
                srv._warp_last_ok = True
                return first
            return second

    class _Bridge:
        def close_tunnels(self, target, exit_addr=None):
            raise AssertionError("stale 429 must not close the fresh exit tunnel")

    srv.proxy_pool.add_static_exit("127.0.0.1:25344", "warp", verified=True)
    srv._warp_generation = 10
    srv._warp_last_ok = False
    monkeypatch.setattr(srv, "ZEN_SIDECAR_URL", "http://127.0.0.1:6456")
    monkeypatch.setattr(srv, "_sidecar_http", _Sidecar())
    monkeypatch.setattr(srv, "_zen_bridge", _Bridge())
    monkeypatch.setattr(
        srv.proxy_pool, "report_ratelimit",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("stale 429 must not clear the fresh exit")),
    )

    async def fake_rotate(addr, retry=True):
        raise AssertionError("stale 429 must not rotate again")

    monkeypatch.setattr(srv, "_maybe_rotate_warp_exit", fake_rotate)

    async def run():
        r = await srv._sidecar_open("/v1/chat/completions", {"model": "m"})
        body = await r.aread()
        await r.aclose()
        return r.status_code, body

    status, body = asyncio.run(run())
    assert status == 200 and body == b'{"choices":[]}'
    assert srv._sidecar_http.calls == 2


def test_warp_start_failure_cleans_up_process(monkeypatch, tmp_path):
    import warp_egress

    calls = []

    class _Proc:
        returncode = 1

        def poll(self):
            return 1

        def terminate(self):
            calls.append("terminate")

        def wait(self, timeout=None):
            calls.append("wait")

    monkeypatch.setattr(warp_egress, "_LOG", tmp_path / "wireproxy.log")
    monkeypatch.setattr(warp_egress, "subprocess", type("S", (), {"Popen": staticmethod(lambda *a, **k: _Proc()), "STDOUT": -2}))
    monkeypatch.setattr(warp_egress, "socks_alive", lambda *a, **k: False)
    monkeypatch.setattr(warp_egress, "_kill_port", lambda port: calls.append("kill"))
    warp_egress._proc = None
    try:
        warp_egress._start_wireproxy()
    except RuntimeError as exc:
        assert "wireproxy exited" in str(exc)
    else:
        raise AssertionError("expected start failure")
    assert "terminate" in calls and "wait" in calls
    assert warp_egress._proc is None


def test_static_exit_register_rate_limit_and_reactivate():
    pool = pp.ProxyPool()
    assert asyncio.run(pool.select()) is None
    pool.add_static_exit("127.0.0.1:25344", "warp")
    assert asyncio.run(pool.select())["address"] == "127.0.0.1:25344"
    assert pool.get_pool_state() == "ready"
    pool.report_ratelimit("127.0.0.1:25344")
    assert asyncio.run(pool.select()) is None
    assert pool.hot == []
    assert pool.get_pool_state() == "waiting for exit"
    pool.add_static_exit("127.0.0.1:25344", "warp", verified=True)
    assert asyncio.run(pool.select())["address"] == "127.0.0.1:25344"
    assert len(pool.hot) == 1


def test_ensure_warp_exit_quota_rotates_until_ok(monkeypatch):
    import quota_probe
    import warp_egress

    seq = iter([{"kind": "quota", "status": 429}, {"kind": "ok", "status": 200}])
    calls = []

    monkeypatch.setattr(warp_egress, "ensure", lambda: calls.append("ensure") or "127.0.0.1:25344")
    monkeypatch.setattr(warp_egress, "rotate", lambda: calls.append("rotate") or "127.0.0.1:25344")

    async def fake_probe(addr):
        calls.append("probe")
        return next(seq)

    monkeypatch.setattr(quota_probe.quota_prober, "probe", fake_probe)
    assert asyncio.run(srv._ensure_warp_exit_quota()) == "127.0.0.1:25344"
    assert calls == ["ensure", "probe", "rotate", "probe"]


def test_ensure_warp_exit_quota_keeps_identity_on_inconclusive_probe(monkeypatch):
    import quota_probe
    import warp_egress

    calls = []
    monkeypatch.setattr(warp_egress, "ensure", lambda: calls.append("ensure") or "127.0.0.1:25344")
    monkeypatch.setattr(warp_egress, "rotate", lambda: calls.append("rotate") or "127.0.0.1:25344")
    for verdict in (None, {"kind": "error", "status": 0}):
        calls.clear()

        async def fake_probe(addr, _v=verdict):
            calls.append("probe")
            return _v

        monkeypatch.setattr(quota_probe.quota_prober, "probe", fake_probe)
        assert asyncio.run(srv._ensure_warp_exit_quota()) == "127.0.0.1:25344"
        assert calls == ["ensure", "probe"], "must not rotate on an inconclusive probe"


def test_warp_shutdown_stops_wireproxy(monkeypatch):
    import warp_egress

    calls = []

    class _Proc:
        def terminate(self):
            calls.append("terminate")

        def wait(self, timeout=None):
            calls.append("wait")

    monkeypatch.setattr(warp_egress, "_proc", _Proc())
    monkeypatch.setattr(warp_egress, "socks_alive", lambda *a, **k: False)
    warp_egress.shutdown()
    assert calls == ["terminate", "wait"]
    assert warp_egress._proc is None


def test_warp_rotate_failure_keeps_previous_identity(monkeypatch, tmp_path):
    import warp_egress

    monkeypatch.setattr(warp_egress, "ENABLED", True)
    monkeypatch.setattr(warp_egress, "WARP_DIR", tmp_path)
    monkeypatch.setattr(warp_egress, "_WGCF", tmp_path / "wgcf.exe")
    monkeypatch.setattr(warp_egress, "_WIREPROXY", tmp_path / "wireproxy.exe")
    monkeypatch.setattr(warp_egress, "_ACCOUNT", tmp_path / "wgcf-account.toml")
    monkeypatch.setattr(warp_egress, "_PROFILE", tmp_path / "wgcf-profile.conf")
    monkeypatch.setattr(warp_egress, "_CONF", tmp_path / "wireproxy.conf")
    monkeypatch.setattr(warp_egress, "_LOG", tmp_path / "wireproxy.log")
    monkeypatch.setattr(warp_egress, "socks_alive", lambda *a, **k: False)
    (tmp_path / "wgcf.exe").write_bytes(b"x")
    (tmp_path / "wireproxy.exe").write_bytes(b"x")
    (tmp_path / "wgcf-account.toml").write_text("old-account", encoding="utf-8")
    (tmp_path / "wgcf-profile.conf").write_text(
        "[Interface]\nPrivateKey = old\nAddress = 172.16.0.2/32\n\n[Peer]\nPublicKey = y\nEndpoint = e:2408\n",
        encoding="utf-8",
    )
    started = []
    monkeypatch.setattr(warp_egress, "_stop_proc", lambda force_kill_port=False: None)
    monkeypatch.setattr(warp_egress, "_start_wireproxy", lambda: started.append("start"))

    def fake_wgcf(args, timeout=40.0):
        if args[0] == "register":
            raise RuntimeError("wgcf register failed: 429 Too Many Requests")

    monkeypatch.setattr(warp_egress, "_run_wgcf", fake_wgcf)
    try:
        warp_egress.rotate()
    except RuntimeError as exc:
        assert "429" in str(exc)
    else:
        raise AssertionError("rotate must surface the registration failure")
    assert (tmp_path / "wgcf-account.toml").read_text(encoding="utf-8") == "old-account"
    assert "PrivateKey = old" in (tmp_path / "wgcf-profile.conf").read_text(encoding="utf-8")
    assert started, "previous WARP tunnel must be restarted after a failed rotation"


def test_sidecar_startup_does_not_wait_for_warp_and_reports_missing_bun(monkeypatch):
    import socket

    class _Bridge:
        def __init__(self, *a, **k):
            self.host = "127.0.0.1"
            self.port = 6457

        async def start(self):
            return None

    async def slow_warp():
        await asyncio.sleep(30)

    logs = []
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    closed_port = sock.getsockname()[1]
    sock.close()

    async def run():
        monkeypatch.setattr(srv, "ZEN_SIDECAR_URL", f"http://127.0.0.1:{closed_port}")
        monkeypatch.setattr(srv, "PROXY_POOL_ENABLED", True)
        monkeypatch.setattr(srv, "ZEN_SIDECAR_AUTOSTART", True)
        monkeypatch.setattr(srv, "_find_bun", lambda: None)
        monkeypatch.setattr(srv, "PoolEgressBridge", _Bridge)
        monkeypatch.setattr(srv, "_ensure_warp_exit_quota", slow_warp)
        monkeypatch.setattr(srv, "_log", lambda *a: logs.append(" ".join(str(x) for x in a)))
        monkeypatch.setattr(srv, "_zen_bridge", None)
        monkeypatch.setattr(srv, "_sidecar_proc", None)
        monkeypatch.setattr(srv, "_warp_startup_task", None)
        started = time.time()
        await srv._sidecar_startup()
        elapsed = time.time() - started
        task = srv._warp_startup_task
        assert task is not None and not task.done()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return elapsed

    elapsed = asyncio.run(run())
    assert elapsed < 3.0, "startup must not block on the WARP quota probe"
    assert any("bun not found" in line for line in logs)


def test_warp_egress_disabled_or_missing_binaries(monkeypatch, tmp_path):
    import warp_egress

    monkeypatch.setattr(warp_egress, "WARP_DIR", tmp_path)
    monkeypatch.setattr(warp_egress, "_WGCF", tmp_path / "wgcf.exe")
    monkeypatch.setattr(warp_egress, "_WIREPROXY", tmp_path / "wireproxy.exe")
    monkeypatch.setattr(warp_egress, "_ACCOUNT", tmp_path / "wgcf-account.toml")
    monkeypatch.setattr(warp_egress, "_PROFILE", tmp_path / "wgcf-profile.conf")
    monkeypatch.setattr(warp_egress, "_CONF", tmp_path / "wireproxy.conf")
    monkeypatch.setattr(warp_egress, "ENABLED", False)
    monkeypatch.setattr(warp_egress, "socks_alive", lambda *a, **k: False)
    assert warp_egress.ensure() is None
    monkeypatch.setattr(warp_egress, "ENABLED", True)
    assert warp_egress.ensure() is None  # binaries missing -> graceful None

    # wireproxy.conf gets the [Socks5] section appended
    (tmp_path / "wgcf-profile.conf").write_text(
        "[Interface]\nPrivateKey = x\nAddress = 172.16.0.2/32\n\n[Peer]\nPublicKey = y\nEndpoint = e:2408\n",
        encoding="utf-8",
    )
    warp_egress._write_wireproxy_conf()
    conf = (tmp_path / "wireproxy.conf").read_text(encoding="ascii")
    assert "[Socks5]" in conf and "BindAddress = 127.0.0.1:25344" in conf
    assert conf.count("[Socks5]") == 1
