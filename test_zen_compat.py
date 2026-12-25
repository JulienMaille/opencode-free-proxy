#!/usr/bin/env python3
"""Zen compat-invariant pins (offline, no live probes).

Covers:
  1. max_tokens never renamed to max_completion_tokens.
  2. reasoning_content + tool_calls survive cache-key ops.
  3. prompt_cache_retention stripped (chat + Responses bodies).
  4. public auth (Bearer public) wins over injected Authorization.
  5. empty discovery never wipes snapshot.

Plus narrow coverage for the Zen-only deltas: dual-key models.dev lookup,
_humanize_name fallback, and the conservative text-only default modalities.

Run with `python -m pytest test_zen_compat.py -q`, or directly with
`python test_zen_compat.py` when pytest is unavailable. No network calls:
discovery paths use injected fake fetches.
"""
import asyncio
import hashlib
import json
import sys
import time

# server.py parses CLI args at import: stub argv first so pytest's own
# argv never leaks into argparse.
sys.argv = ["test_zen_compat"]

import server as srv


# ── fakes (inject, never live) ─────────────────────────────────────

class _FakeResp:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}

    def json(self):
        return self._payload


class _FakeClient:
    def __init__(self, zen_payload, md_payload, md_status=200):
        self._zen = zen_payload
        self._md = md_payload
        self._md_status = md_status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def get(self, url, headers=None, timeout=None):
        if "models.dev" in url:
            return _FakeResp(self._md_status, self._md)
        return _FakeResp(200, self._zen)


def _run_discovery(zen_payload, md_payload, md_status=200):
    """Run _fetch_free_models with an injected fake fetch (no network)."""
    orig = srv.httpx.AsyncClient
    srv.httpx.AsyncClient = lambda *a, **k: _FakeClient(zen_payload, md_payload, md_status)
    try:
        asyncio.run(srv._fetch_free_models())
    finally:
        srv.httpx.AsyncClient = orig


def _snapshot():
    return (
        list(srv._models_cache),
        {k: dict(v) for k, v in srv._models_meta.items()},
        srv._models_checked_at,
        set(srv._dead_models),
        set(srv.DEAD_IDS),
    )


def _restore(snap):
    cache, meta, checked_at, dead, dead_ids = snap
    srv._models_cache = cache
    srv._models_meta = meta
    srv._models_checked_at = checked_at
    srv._dead_models = dead
    srv.DEAD_IDS = dead_ids


# ── 1. max_tokens never renamed ────────────────────────────────────









# ── 2. reasoning_content + tool_calls survive cache-key ops ────────



# ── 3. prompt_cache_retention stripped ─────────────────────────────



# ── 4. public auth wins ──────────────────────────────────────────



# ── 5. empty discovery never wipes snapshot ────────────────────────

def test_empty_discovery_never_wipes_snapshot():
    snap = _snapshot()
    srv._models_cache = ["opencode/keep-free"]
    srv._models_meta = {"opencode/keep-free": {
        "name": "Keep (Free)",
        "limit": dict(srv._DEFAULT_LIMIT),
        "modalities": {"input": ["text"], "output": ["text"]},
        "api": None,
    }}
    srv._models_checked_at = 1234.5
    try:
        # Empty Zen free list.
        _run_discovery({"data": [{"id": "some-nonfree-model"}]}, {"opencode": {"models": {}}})
        assert srv._models_cache == ["opencode/keep-free"]
        assert "opencode/keep-free" in srv._models_meta
        assert srv._models_checked_at == 1234.5

        # Failed Zen fetch (exception) also keeps the snapshot.
        orig = srv.httpx.AsyncClient

        class _BoomClient(_FakeClient):
            async def get(self, url, headers=None, timeout=None):
                raise RuntimeError("boom")

        srv.httpx.AsyncClient = lambda *a, **k: _BoomClient({}, {})
        try:
            asyncio.run(srv._fetch_free_models())
        finally:
            srv.httpx.AsyncClient = orig
        assert srv._models_cache == ["opencode/keep-free"]
        assert srv._models_checked_at == 1234.5
    finally:
        _restore(snap)


# ── Zen-only delta coverage ────────────────────────────────────────

def test_dual_key_models_dev_lookup():
    snap = _snapshot()
    srv._dead_models = set()
    srv.DEAD_IDS = set()
    try:
        zen = {"data": [{"id": "opencode/mimo-v2.5-free"}]}
        md = {"opencode": {"models": {
            # Bare id only (no opencode/ prefix, no -free suffix).
            "mimo-v2.5": {
                "name": "Mimo",
                "limit": {"context": 1000, "output": 100},
                "modalities": {"input": ["text"], "output": ["text"]},
                "provider": {"npm": "x"},
            },
        }}}
        _run_discovery(zen, md)
        assert "opencode/mimo-v2.5-free" in srv._models_cache
        assert srv._models_meta["opencode/mimo-v2.5-free"]["name"] == "Mimo"
    finally:
        _restore(snap)


def test_humanize_name_fallback():
    assert srv._humanize_name("opencode/mimo-v2.5-free") == "Mimo V2.5 (Free)"
    assert srv._humanize_name("big-pickle") == "Big Pickle (Free)"
    snap = _snapshot()
    srv._dead_models = set()
    srv.DEAD_IDS = set()
    try:
        zen = {"data": [{"id": "opencode/no-meta-free"}]}
        _run_discovery(zen, {"opencode": {"models": {}}})
        assert srv._models_meta["opencode/no-meta-free"]["name"] == "No Meta (Free)"
    finally:
        _restore(snap)


def test_conservative_image_gating_default():
    assert srv._DEFAULT_MODALITIES == {"input": ["text"], "output": ["text"]}
    snap = _snapshot()
    srv._dead_models = set()
    srv.DEAD_IDS = set()
    try:
        zen = {"data": [{"id": "opencode/no-meta-free"}]}
        _run_discovery(zen, {"opencode": {"models": {}}}, md_status=500)
        assert srv._models_meta["opencode/no-meta-free"]["modalities"] == {
            "input": ["text"], "output": ["text"]}
    finally:
        _restore(snap)


# ── Issuer affinity + rejected-reasoning recovery ──────────────────

_AFFINITY_SNAP = None


def _affinity_snapshot():
    return (
        dict(srv._conv_affinity),
        {k: (set(v[0]), v[1]) for k, v in srv._rejected_reasoning.items()},
    )


def _affinity_restore(snap):
    aff, rej = snap
    srv._conv_affinity.clear()
    srv._conv_affinity.update(aff)
    srv._rejected_reasoning.clear()
    srv._rejected_reasoning.update(rej)


def _reasoning_item(blob, item_id="rs_1"):
    return {"type": "reasoning", "id": item_id, "encrypted_content": blob, "summary": []}


def _body_with_reasoning(blobs, prev_id="resp_prev", extra_user="hello"):
    return {
        "model": "m",
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": extra_user}]},
            {"type": "reasoning", "id": "rs_x", "encrypted_content": blobs[0], "summary": []},
        ],
        "previous_response_id": prev_id,
    }


















# ── pi-freeflow 880b103 / 1.33.3: parallel tool calls kept apart ────
def test_parallel_tool_calls_split_by_call_id():
    """A model labeling every parallel call index 0 must not merge them."""
    slots, by_id = {}, {}
    for tc in [
        {"index": 0, "id": "call_A", "function": {"name": "bash", "arguments": '{"a"'}},
        {"index": 0, "id": "call_B", "function": {"name": "read", "arguments": '{"b"'}},
        {"index": 0, "function": {"arguments": ':1}'}},   # id-less -> call_A continues
    ]:
        key = srv._tool_call_slot_key(tc, slots, by_id)
        slot = slots.setdefault(key, {"id": "", "function": {"name": "", "arguments": ""}})
        if tc.get("id"):
            slot["id"] = tc["id"]
        fn = tc.get("function") or {}
        slot["function"]["name"] += fn.get("name") or ""
        slot["function"]["arguments"] += fn.get("arguments") or ""
    assert len(slots) == 2, slots
    assert slots[by_id["call_A"]]["function"]["arguments"] == '{"a":1}'
    assert slots[by_id["call_B"]]["function"]["arguments"] == '{"b"'


def test_tool_call_same_id_stays_one_slot():
    slots, by_id = {}, {}
    for tc in [
        {"index": 0, "id": "call_Q", "function": {"name": "bash"}},
        {"index": 0, "id": "call_Q", "function": {"arguments": '{"x":1}'}},
    ]:
        key = srv._tool_call_slot_key(tc, slots, by_id)
        slot = slots.setdefault(key, {"id": "", "function": {"name": "", "arguments": ""}})
        slot["function"]["name"] += (tc.get("function") or {}).get("name") or ""
        slot["function"]["arguments"] += (tc.get("function") or {}).get("arguments") or ""
    assert len(slots) == 1
    assert slots[0]["function"]["arguments"] == '{"x":1}'


# ── pi-freeflow 1.30.0: injected placeholders never reach a tool-less host ──
def test_injected_placeholder_calls_stripped_only_without_caller_tools():
    calls = [
        {"id": "c1", "function": {"name": "bash", "arguments": "{}"}},
        {"id": "c2", "function": {"name": "todo_write", "arguments": "{}"}},
    ]
    kept = srv._strip_injected_tool_calls(calls, caller_declared_tools=False)
    assert [c["function"]["name"] for c in kept] == ["todo_write"]
    # A host that DID declare tools keeps everything, including a real "bash".
    kept2 = srv._strip_injected_tool_calls(calls, caller_declared_tools=True)
    assert len(kept2) == 2




# ── pi-freeflow 98a12c5 / 1.33.0: per-model effort clamp ───────────


# ── pi-freeflow 37c2cb6 / 1.33.2: tool-argument schema repair ──────
_TODO_SCHEMA = {
    "type": "object",
    "properties": {
        "op": {"type": "string", "enum": ["init"]},
        "list": {"type": "array", "items": {"type": "object",
                                            "properties": {"phase": {"type": "string"},
                                                           "items": {"type": "array", "items": {"type": "string"}}}}},
        "items": {"type": "array", "items": {"type": "string"}},
        "task": {"type": "string"},
        "phase": {"type": "string"},
    },
    "required": ["op"],
}








# ── pi-freeflow f637c58 / 1.34.0: stale prefix off a call's front ───






def _sse(delta, finish=None):
    return f"data: {json.dumps({'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]})}\n\n"






async def _collect(gen):
    return [c async for c in gen]


def _reassemble(chunks):
    name, args = None, ""
    for unit in chunks:
        body = unit.strip()
        if not body.startswith("data:") or "[DONE]" in body:
            continue
        piece = json.loads(body[5:].strip())
        for tc in (piece["choices"][0].get("delta") or {}).get("tool_calls") or []:
            if tc.get("function", {}).get("name"):
                name = tc["function"]["name"]
            args += tc["function"].get("arguments") or ""
    return name, args








# ── pi-freeflow 1.36.0 / bf358da: previous call's tail + missing brace ─




# ── pi-freeflow 1.38.0 / 9c2bac1: strict-mode nullable wrapper ─────
def _nullable(schema):
    return {"anyOf": [schema, {"type": "null"}]}






# ── pi-freeflow 3408dad / 1.35.0: replayed commentary items 400 ─────


_TESTS = [
    test_empty_discovery_never_wipes_snapshot,
    test_dual_key_models_dev_lookup,
    test_humanize_name_fallback,
    test_conservative_image_gating_default,
    test_parallel_tool_calls_split_by_call_id,
    test_tool_call_same_id_stays_one_slot,
    test_injected_placeholder_calls_stripped_only_without_caller_tools,
]


def main():
    failed = 0
    for fn in _TESTS:
        try:
            fn()
        except Exception as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e!r}")
        else:
            print(f"PASS {fn.__name__}")
    print(f"{len(_TESTS) - failed}/{len(_TESTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
