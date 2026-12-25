"""Zen sidecar relay tests (offline: fake sidecar, no sockets)."""
import asyncio
import json
import sys

from starlette.requests import Request

_argv = sys.argv
sys.argv = [sys.argv[0]]
import server as srv  # noqa: E402
sys.argv = _argv


def _make_request(path: str, body: dict) -> Request:
    raw = json.dumps(body).encode()

    async def receive():
        return {"type": "http.request", "body": raw, "more_body": False}

    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 54321),
    }
    return Request(scope, receive)


class _FakeSidecarResp:
    def __init__(self, status=200, chunks=(b'{"ok":true}',), headers=None, lines=()):
        self.status_code = status
        self._chunks = [chunks] if isinstance(chunks, (bytes, bytearray)) else list(chunks)
        self.headers = headers or {"content-type": "application/json"}
        self._lines = list(lines)
        self.closed = False

    async def aiter_raw(self):
        for chunk in self._chunks:
            yield chunk

    async def aiter_bytes(self):
        for chunk in self._chunks:
            yield chunk

    async def aread(self):
        return b"".join(self._chunks)

    async def aiter_lines(self):
        for line in self._lines:
            yield line

    @property
    def text(self):
        return b"".join(self._chunks).decode("utf-8", errors="replace")

    def json(self):
        return json.loads(self.text)

    async def aclose(self):
        self.closed = True


class _FakeStreamCtx:
    def __init__(self, resp):
        self.resp = resp

    async def __aenter__(self):
        return self.resp

    async def __aexit__(self, *exc):
        return False


class _FakeSidecar:
    def __init__(self, resp):
        self.resp = resp
        self.calls = []

    def build_request(self, method, url, json=None, headers=None):
        return {"method": method, "url": url, "json": json, "headers": headers or {}}

    async def send(self, req, stream=False):
        self.calls.append(req)
        return self.resp

    async def post(self, url, json=None, headers=None):
        self.calls.append({"method": "POST", "url": url, "json": json, "headers": headers or {}})
        return self.resp

    def stream(self, method, url, json=None, headers=None):
        self.calls.append({"method": method, "url": url, "json": json, "headers": headers or {}})
        return _FakeStreamCtx(self.resp)


def _wire_sidecar(monkeypatch, tmp_path, resp):
    fake = _FakeSidecar(resp)
    monkeypatch.setattr(srv, "ZEN_SIDECAR_URL", "http://127.0.0.1:6456")
    monkeypatch.setattr(srv, "_sidecar_http", fake)
    return fake


def _read_streaming(resp) -> bytes:
    async def collect():
        out = b""
        async for chunk in resp.body_iterator:
            out += chunk if isinstance(chunk, bytes) else chunk.encode()
        return out

    return asyncio.run(collect())


def test_sidecar_forward_relays_status_headers_and_body(monkeypatch, tmp_path):
    resp = _FakeSidecarResp(
        status=429,
        chunks=[b'{"error":', b'more}'],
        headers={"content-type": "application/json", "retry-after": "3651"},
    )
    fake = _wire_sidecar(monkeypatch, tmp_path, resp)
    req = _make_request("/v1/chat/completions", {})
    out = asyncio.run(srv._sidecar_forward(req, {"model": "big-pickle", "messages": []}))
    assert out.status_code == 429
    assert out.headers.get("retry-after") == "3651"
    assert _read_streaming(out) == b'{"error":more}'
    assert fake.calls == [{
        "method": "POST",
        "url": "http://127.0.0.1:6456/v1/chat/completions",
        "json": {"model": "big-pickle", "messages": []},
        "headers": {"Content-Type": "application/json", "Authorization": "Bearer public"},
    }]
    assert resp.closed is True


def test_chat_completions_delegates_with_normalized_model(monkeypatch, tmp_path):
    resp = _FakeSidecarResp(status=200, chunks=[b'{"choices":[]}'])
    fake = _wire_sidecar(monkeypatch, tmp_path, resp)

    async def boom(_model):
        raise AssertionError("our own model validation must not run in sidecar mode")

    monkeypatch.setattr(srv, "_ensure_model_known", boom)
    body = {
        "model": "opencode-local/big-pickle:high",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": False,
    }
    out = asyncio.run(srv.chat_completions(_make_request("/v1/chat/completions", body)))
    assert out.status_code == 200
    assert fake.calls[0]["url"].endswith("/v1/chat/completions")
    assert fake.calls[0]["json"]["model"] == "big-pickle"
    assert fake.calls[0]["json"]["messages"] == body["messages"]


def test_messages_and_responses_delegate(monkeypatch, tmp_path):
    resp = _FakeSidecarResp(status=200, chunks=[b"data: {}\n\n"])
    fake = _wire_sidecar(monkeypatch, tmp_path, resp)
    monkeypatch.setattr(srv, "_models_cache", ["big-pickle"])

    msg_body = {"model": "big-pickle", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
    out = asyncio.run(srv.messages(_make_request("/v1/messages", msg_body)))
    assert out.status_code == 200
    assert fake.calls[-1]["url"] == "http://127.0.0.1:6456/v1/messages"
    assert fake.calls[-1]["json"]["model"] == "big-pickle"

    resp_body = {"model": "big-pickle", "input": "hi", "stream": False}
    out = asyncio.run(srv.handle_responses(_make_request("/v1/responses", resp_body)))
    assert out.status_code == 200
    assert fake.calls[-1]["url"] == "http://127.0.0.1:6456/v1/responses"
    assert fake.calls[-1]["json"]["model"] == "big-pickle"




def test_ollama_sidecar_stream_and_sync(monkeypatch, tmp_path):
    lines = ['data: {"choices":[{"delta":{"content":"OK"}}]}', "data: [DONE]", ""]
    resp = _FakeSidecarResp(status=200, chunks=[b""], headers={"content-type": "text/event-stream"}, lines=lines)
    fake = _wire_sidecar(monkeypatch, tmp_path, resp)

    async def collect():
        return [block async for block in srv._sidecar_sse_blocks({"model": "big-pickle", "messages": []})]

    blocks = asyncio.run(collect())
    assert blocks == [
        'data: {"choices":[{"delta":{"content":"OK"}}]}\n\n',
        "data: [DONE]\n\n",
    ]
    assert fake.calls[-1]["url"] == "http://127.0.0.1:6456/v1/chat/completions"

    sync_resp = _FakeSidecarResp(status=200, chunks=[json.dumps({"choices": [{"message": {"content": "OK"}}]}).encode()])
    monkeypatch.setattr(srv, "_sidecar_http", _FakeSidecar(sync_resp))
    kind, payload = asyncio.run(srv._sidecar_ollama_result({"model": "big-pickle", "messages": []}, False))
    assert kind == "data" and payload["choices"][0]["message"]["content"] == "OK"


def test_sidecar_disabled_returns_clear_503(monkeypatch):
    monkeypatch.setattr(srv, "ZEN_SIDECAR_URL", "")
    out = asyncio.run(
        srv._sidecar_forward(
            _make_request("/v1/chat/completions", {}),
            {"model": "big-pickle", "messages": []},
        )
    )
    assert out.status_code == 503
    assert b"Bun sidecar" in out.body
