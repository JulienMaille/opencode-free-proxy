import argparse
import asyncio
import contextvars
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, StreamingResponse

from quota_probe import pipe_tunnel, socks5_connect
from proxy_pool import pool as proxy_pool

_BASE_DIR = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent

# ── CLI args ───────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OpenCode Free Proxy")
    p.add_argument("--port", type=int, default=6446, help="Listen port (default: 6446)")
    p.add_argument("--host", default="0.0.0.0", help="Listen host (default: 0.0.0.0)")
    p.add_argument("--proxy-pool", action=argparse.BooleanOptionalAction, default=True, help="Route sidecar traffic through the local WARP SOCKS5 exit via the egress bridge (default: on; --no-proxy-pool = sidecar egresses directly)")
    p.add_argument("--api-key", default=None, help="API key for client auth")
    return p.parse_args()

args = parse_args()

# SOCKS5 egress: default on (sidecar -> bridge -> local WARP SOCKS5 exit);
# --no-proxy-pool (or OPENCODE_PROXY_POOL=false) lets the sidecar egress directly.
_pp_env = os.environ.get("OPENCODE_PROXY_POOL", "").lower()
PROXY_POOL_ENABLED = args.proxy_pool
if _pp_env:
    PROXY_POOL_ENABLED = _pp_env not in ("0", "false", "no")

# —— App ————————————————————————————————————————

def _spawn_background(coro):
    """Spawn a background task with a clean req context (no inherited tag)."""
    _clear_req_ctx()
    return asyncio.ensure_future(coro)


@asynccontextmanager
async def _lifespan(app: Starlette):
    # Start background model discovery
    _spawn_background(_periodic_model_refresh())
    try:
        await _sidecar_startup()
    except Exception as exc:
        _log(f"[sidecar] startup failed: {type(exc).__name__}: {exc}")
    yield
    if _zen_bridge is not None:
        try:
            await _zen_bridge.close()
        except Exception:
            pass
    if _sidecar_proc is not None:
        try:
            _sidecar_proc.terminate()
        except Exception:
            pass
    if _warp_startup_task is not None and not _warp_startup_task.done():
        _warp_startup_task.cancel()
    try:
        import warp_egress
        await asyncio.to_thread(warp_egress.shutdown)
    except Exception:
        pass
    try:
        await _flush_background_io()
    except Exception:
        pass
    await proxy_pool.close()

app = Starlette(lifespan=_lifespan)


def _json(fn):
    """Wrap an endpoint so dict returns become JSONResponse (Starlette doesn't auto-encode)."""
    async def wrapper(request: Request):
        result = await fn(request)
        if isinstance(result, dict):
            return JSONResponse(result)
        return result
    return wrapper

PORT = args.port or int(os.environ.get("PORT", "6446"))
HOST = args.host or os.environ.get("HOST", "0.0.0.0")
OC_VERSION = "1.18.34"
# v23: FreeTier gate lines carry req= body digest for forensics.
# v24: tool-argument schema repair (items<->list, nested renames) + stale-prefix
#      salvage, per-model effort ceilings, injected-placeholder strip, dead
#      backend retirement, parallel tool-call separation.
PROXY_VERSION = "24"
# Native OpenCode project id: sha1 hex of "git-remote:<normalized remote>".
# pi-freeflow pins the reference client project so the gate sees a registered
# OpenCode project (anomalyco/opencode); a per-clone hash is fingerprintable.
_ZEN_PROJECT_ID = hashlib.sha1(b"git-remote:github.com/anomalyco/opencode").hexdigest()

# ── Zen sidecar (Bun) ────────────────────────────────────────────────
# The Zen free tier's /inference gate accepts only Bun's TLS hello and the
# official OpenCode v2.6.x wire shape. sidecar/zen-proxy.mjs (vendored
# 12errh/zen-proxy, see sidecar/NOTICE.md) speaks both; when ZEN_SIDECAR_URL is
# set (start.bat does) Zen-bound requests are relayed to it.
ZEN_SIDECAR_URL = os.environ.get("ZEN_SIDECAR_URL", "").strip().rstrip("/")
_SIDECAR_DIR = _BASE_DIR / "sidecar"
ZEN_SIDECAR_AUTOSTART = os.environ.get("ZEN_SIDECAR_AUTOSTART", "1").lower() not in ("0", "false", "no")
_sidecar_http: httpx.AsyncClient | None = None
_sidecar_proc: subprocess.Popen | None = None
_sidecar_log = None
# Local HTTP CONNECT bridge so the sidecar's Bun fetches ride the SOCKS5 proxy
# pool (Bun fetch cannot dial SOCKS5 itself; HTTPS_PROXY selects this bridge).
ZEN_EGRESS_BRIDGE_PORT = int(os.environ.get("ZEN_EGRESS_BRIDGE_PORT", "6457"))
_zen_bridge: "PoolEgressBridge | None" = None
_warp_rotate_task: asyncio.Task | None = None
_warp_retry_task: asyncio.Task | None = None
_warp_startup_task: asyncio.Task | None = None
_warp_rotate_lock: asyncio.Lock | None = None
_warp_generation = 0
_warp_last_ok = False
_SIDECAR_429_MAX_ROTATIONS = 2

# ── API Keys ──────────────────────────────────────────────────────

API_KEY = args.api_key or os.environ.get("LOCAL_KEY") or os.environ.get("API_KEY")

_AUTH_OPEN_WARNED = False


def _is_loopback_host(host: str | None) -> bool:
    try:
        h = (host or "").strip().lower()
    except Exception:
        return False
    return h in ("127.0.0.1", "localhost", "::1")


def auth(request: Request) -> str | None:
    if not API_KEY:
        # Fail closed for non-loopback clients (default --host 0.0.0.0 listens
        # on all interfaces): an unset key must NOT become a LAN-open proxy.
        # Open mode is allowed only for loopback clients so local tools stay
        # compatible. Gate on the client address, not the bind HOST.
        try:
            client_host = request.client.host if request.client else None
        except Exception:
            client_host = None
        if not _is_loopback_host(client_host):
            return None
        global _AUTH_OPEN_WARNED
        if not _AUTH_OPEN_WARNED:
            _AUTH_OPEN_WARNED = True
            print(
                "[auth] WARNING: no API key configured (LOCAL_KEY/API_KEY/--api-key unset) — "
                "running OPEN for loopback clients only; requests from other hosts get 401. "
                "Set an API key before exposing this port to the network.",
                flush=True,
            )
        return "user"
    hdr = request.headers.get("authorization") or request.headers.get("x-api-key") or ""
    tok = hdr[7:] if hdr.startswith("Bearer ") else hdr
    if tok and secrets.compare_digest(tok, API_KEY):
        return "user"
    return None


# ── Helpers ───────────────────────────────────────────────────────

def _require_auth(request: Request):
    if auth(request):
        return None
    return JSONResponse(status_code=401, content={"error": {"message": "Invalid API key"}})


def _redact_for_log(text: str) -> str:
    """Redact Authorization / Bearer / nvapi- secrets so logs never leak keys."""
    try:
        s = str(text)
        s = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._\-~+/=]+", r"\1***", s)
        s = re.sub(r"nvapi-[A-Za-z0-9._\-]+", "nvapi-***", s)
        s = re.sub(r"(?i)(authorization['\"\s:=]+)([A-Za-z0-9._\-~+/=]+)", r"\1***", s)
        return s
    except Exception:
        return str(text)


_req_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("req_ctx", default="")


def new_request_id() -> str:
    """Generate a per-request correlation id (8 hex chars) and bind it."""
    rid = f"req={secrets.token_hex(4)}"
    _req_ctx.set(rid)
    return rid


def _req_tag() -> str:
    try:
        v = _req_ctx.get()
    except Exception:
        return ""
    return f" {v}" if v else ""


def _log(*a):
    msg = _redact_for_log(f"[{time.strftime('%H:%M:%S')}]" + _req_tag() + " " + " ".join(str(x) for x in a))
    if "[zen] OK" in msg or "buffered fallback" in msg:
        print(f"\x1b[32m{msg}\x1b[0m", flush=True)
    elif "Stream error 400" in msg or "400 diag" in msg:
        print(f"\x1b[33m{msg}\x1b[0m", flush=True)
    elif "[zen]" in msg:
        print(f"\x1b[31m{msg}\x1b[0m", flush=True)
    elif "[pool]" in msg:
        print(f"\x1b[33m{msg}\x1b[0m", flush=True)
    else:
        print(msg, flush=True)
    _append_log(_BASE_DIR / "proxy.log", msg)


# ── Background disk-I/O tracking (never lose data on shutdown) ──
# _append_log() and _schedule_tokens_flush() offload sync disk writes via
# run_in_executor and register the futures here; _flush_background_io()
# awaits the outstanding ones (called from the lifespan shutdown path).

_BG_IO: set = set()
_BG_IO_LOCK = threading.Lock()


def _track_bg_io(fut):
    try:
        with _BG_IO_LOCK:
            _BG_IO.add(fut)
        fut.add_done_callback(_untrack_bg_io)
    except Exception:
        pass


def _untrack_bg_io(fut):
    try:
        with _BG_IO_LOCK:
            _BG_IO.discard(fut)
    except Exception:
        pass


async def _flush_background_io(timeout: float = 10.0):
    """Await outstanding background disk writes (log/tokens/reasoning)."""
    try:
        with _BG_IO_LOCK:
            pending = list(_BG_IO)
        if pending:
            await asyncio.wait(pending, timeout=timeout)
    except Exception:
        pass


_LOG_MAX_BYTES = 5 * 1024 * 1024  # rotate proxy.log past 5 MB
_LOG_KEEP_BYTES = 1 * 1024 * 1024  # ...keeping the last 1 MB
# Serialize check-then-act rotate+append so concurrent executor writers
# cannot interleave stat>cap -> tail-read -> truncate -> append.
_LOG_LOCK = threading.Lock()


def _append_log_sync(path, msg: str):
    """Append one line, rotating the file down to its tail past the cap."""
    try:
        with _LOG_LOCK:
            if path.exists() and path.stat().st_size > _LOG_MAX_BYTES:
                with open(path, "rb") as f:
                    f.seek(-_LOG_KEEP_BYTES, 2)
                    tail = f.read()
                nl = tail.find(b"\n")
                if nl != -1:
                    tail = tail[nl + 1:]
                with open(path, "wb") as f:
                    f.write(f"[... rotated, kept last {len(tail) // 1024} KB ...]\n".encode("utf-8"))
                    f.write(tail)
            with open(path, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
    except OSError:
        pass


def _append_log(path, msg: str):
    """Non-blocking append: offload the sync rotate+write to a worker thread.

    Keeps proxy.log rotation behavior identical to _append_log_sync while
    keeping _log() off the request hot path. Fire-and-forget from the event
    loop; flushed implicitly since the executor write completes — and every
    shutdown path calls _flush_background_io() before exit (see lifespan).
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        _append_log_sync(path, msg)
        return
    try:
        fut = loop.run_in_executor(None, _append_log_sync, path, msg)
        _track_bg_io(fut)
    except RuntimeError:
        # Loop closing / shutting down: fall back to a best-effort sync write.
        try:
            _append_log_sync(path, msg)
        except OSError:
            pass


_ZEN_ID_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_zen_id_timestamp = 0
_zen_id_counter = 0


def oc_id(prefix: str, descending: bool = False) -> str:
    """Native OpenCode identifier (verbatim port of the CLI's identifier.ts,
    verified against anomalyco/opencode): 6-byte timestamp+counter hex + 14
    random base62 chars → `<prefix>_<26 chars>` (30 total with prefix).
    Sessions descend (~inverted timestamp: newest sorts first), requests
    ascend. A per-millisecond monotonic counter keeps ids unique under the
    same ms; submission can be strided to interleave other id chains."""
    global _zen_id_timestamp, _zen_id_counter
    ts = int(time.time() * 1000)
    if ts != _zen_id_timestamp:
        _zen_id_timestamp = ts
        _zen_id_counter = 0
    _zen_id_counter += 1
    current = (ts << 12) + _zen_id_counter
    value = ~current if descending else current
    time_part = "".join(
        format((value >> (40 - 8 * i)) & 0xFF, "02x") for i in range(6)
    )
    rand = "".join(_ZEN_ID_CHARS[b % 62] for b in secrets.token_bytes(14))
    return f"{prefix}_{time_part}{rand}"


def _upstream_error(data):
    """Upstream error value as dict ({} when absent or non-dict).

    A plain-string ``{"error": "<msg>"}`` payload is wrapped as
    ``{"message": <msg>}`` so the message survives instead of degrading
    to a bare ``HTTP <status>``.
    """
    if not isinstance(data, dict):
        return {}
    err = data.get("error")
    if isinstance(err, dict):
        return err
    if isinstance(err, str) and err.strip():
        return {"message": err}
    return {}


# Fail fast on a gate sweep: a conversation that 403s on this many DISTINCT
# exits is usually gated upstream (the gate is session-shaped), so sweeping
# every attempt mostly burns latency and healthy exits. Rotation still recovers
# a real share of gated requests, though (~32% of gated requests reached OK in
# a 60-min sample), so the budget is deliberately >1 rather than "give up on the
# first gate". Any non-gate outcome resets the count.


# Free models are always discovered live from the Zen API — no hardcoded
# fallback list. The cache starts empty and fills within moments of startup.
_models_cache: list[str] = []
_models_meta: dict[str, dict] = {}  # model_id -> {name, limit, modalities}
_dead_models: set[str] = set()  # ids rejected upstream (free promotion ended); excluded from rediscovery
# Free-tier ids whose name does not carry a "-free" suffix (models.dev cost == 0),
# kept alongside name-tagged models so discovery doesn't drop them.
_FREE_MODEL_EXTRA: set[str] = {"big-pickle", "stealth/space-bunny-alpha"}
# Upstream lists these ids but they always fail: deepseek-v4-flash-free
# returns "Model is unavailable", north-mini-code-free 400s on multi-turn tool
# calls, ling-3.0-flash-free left the free tier (404, paid slug instead),
# ling-3.0-flash-fin-free is FreeTier-gated on chat path on all exits (403).
# Filtered from discovery AND from every listing/request path so clients never
# see them. Volatile upstream state lives here (not DEAD_IDS): a restart
# re-discovers when upstream heals, and session retire still applies below.
_MODELS_BLOCKED: set[str] = {"deepseek-v4-flash-free", "north-mini-code-free", "ling-3.0-flash-free", "ling-3.0-flash-fin-free"}
_MODELS_BLOCKED_LOWER: frozenset[str] = frozenset(m.lower() for m in _MODELS_BLOCKED)
# Precise free filter (port of pi-opencode-free FREE_REGEX): optional
# `opencode/` prefix + mandatory `-free` suffix, case-insensitive.
_FREE_MODEL_RE = re.compile(r"^(opencode/)?.*-free$", re.IGNORECASE)
_MODELS_REFRESH_SECS = 43200  # safety-net refresh every 12h; unknown models trigger on-demand
_DEFAULT_LIMIT = {"context": 128000, "output": 16384, "contextWindow": 128000, "maxTokens": 16384}
# Conservative image-gating default: unknown models advertise text-only input.
# Metadata-present path gates on models.dev modalities explicitly; only the
# unknown-model fallback uses this.
_DEFAULT_MODALITIES = {"input": ["text"], "output": ["text"]}
# Parallel discovery deadline: both Zen + models.dev run concurrently, so
# wall-clock = max(Zen, models.dev). Individual httpx timeout=10 guards each
# request; this outer bound must be larger to avoid killing a healthy fetch
# while the other is still in-flight (especially through SOCKS5 proxies).
_DISCOVERY_DEADLINE_SECS = 15
# Timestamp (epoch secs) of the last successful discovery snapshot; None until
# the first success. Never cleared on empty/failed refreshes (staleness signal).
_models_checked_at: float | None = None


def _is_blocked_model(model: str | None) -> bool:
    """True if the id is blocklisted (listed upstream but always fails)."""
    return bool(model) and str(model).lower() in _MODELS_BLOCKED_LOWER


def _served_models() -> list[str]:
    """Discovered free ids minus the always-failing blocklist (alphabetical)."""
    return sorted([m for m in _models_cache if not _is_blocked_model(m)], key=str.lower)


# ── Persistent dead-model denylist (pi-freeflow DEAD_MODEL_IDS pattern) ──
# File-backed so a retired -free id stays retired across restarts: stale
# disk state or a resurrected upstream listing cannot bring it back.
# Pattern only — no upstream id values are copied here.
_DEAD_IDS_FILE = _BASE_DIR / "data" / "dead-models.json"
DEAD_IDS: set[str] = set()  # persistent denylist; kept in sync with _dead_models


def _sanitize_models_cache() -> int:
    """Purge denylisted ids from the served snapshot. Returns purged count."""
    global _models_cache
    dead = _dead_models | DEAD_IDS
    if not dead:
        return 0
    purged = 0
    if _models_cache:
        kept = [m for m in _models_cache if m not in dead]
        purged = len(_models_cache) - len(kept)
        if purged:
            _models_cache = kept
    for m in list(_models_meta):
        if m in dead:
            _models_meta.pop(m, None)
    return purged


def _load_dead_ids() -> None:
    """Load the persistent denylist from disk (disk-cache read + sanitize)."""
    global DEAD_IDS
    try:
        with open(_DEAD_IDS_FILE, encoding="utf-8") as f:
            raw = json.load(f) or []
    except FileNotFoundError:
        raw = []
    except Exception:
        raw = []
    ids = {str(m).strip() for m in raw} if isinstance(raw, list) else set()
    ids = {m for m in ids if m}
    DEAD_IDS = ids
    _dead_models.update(ids)
    _sanitize_models_cache()


# ── Stealth/omen admission gate (stealth-models policy, pattern only) ──
# stealth/* and omen* ids enter the picker/aliases only with Zen free-list
# presence AND the free-regex (or explicit allowlist). Ghost client-side
# listings (e.g. Omen Alpha) fail the gate here instead of 404ing at
# request time. No new models are added by this gate.
_STEALTH_OMEN_RE = re.compile(r"^(opencode/)?(stealth[/\-_].*|omen.*)$", re.IGNORECASE)


def _is_stealth_or_omen(model_id: str | None) -> bool:
    try:
        return bool(model_id) and bool(_STEALTH_OMEN_RE.match(str(model_id).strip()))
    except Exception:
        return False


def _stealth_admitted(model_id: str, zen_free: set[str] | None = None) -> bool:
    """True unless a stealth/omen id fails the admission gate (logs rejection)."""
    if not _is_stealth_or_omen(model_id):
        return True
    mid = str(model_id).strip()
    if not (_FREE_MODEL_RE.match(mid) or mid in _FREE_MODEL_EXTRA):
        _log(f"[models] stealth gate: rejected {mid!r} (fails free filter, no allowlist entry)")
        return False
    if zen_free is not None and mid not in zen_free:
        _log(f"[models] stealth gate: rejected {mid!r} (absent from Zen free list)")
        return False
    return True


_load_dead_ids()


# Verified live specs for the Zen free lane (pi-freeflow 24bd955 / 1.40.0,
# reconciled against the published twins and boundary probes). models.dev
# lags or repeats a context figure as the output cap on several of these rows
# — deepseek was published as 200K/32K while the lane serves ~1.05M/384K — so
# the served limits understated what the model accepts and hosts truncated
# context they could have sent. These are lane caps, not twin maxima, so they
# replace the models.dev values verbatim rather than taking the larger one.
_MODEL_SPEC_OVERRIDES: dict[str, tuple[int, int]] = {
    "cat-jam-free": (1_048_576, 131_072),
    "mimo-v2.6-flash-free": (1_048_576, 131_072),
    "nemotron-3-ultra-free": (1_000_000, 182_520),
    "nemotron-3.5-lightning-free": (1_000_000, 235_929),
    "nemotron-3.5-super-vl-free": (1_048_576, 235_929),
    "longcat-2.5-preview-free": (1_048_576, 131_072),
    "glm-5.3-flash-free": (1_048_576, 131_072),
    "beam-free": (1_048_576, 131_072),
    "exo-free": (1_048_576, 131_072),
    "deepseek-v4.1-flash-free": (1_048_576, 393_216),
}


def _apply_model_spec_overrides(meta: dict[str, dict]) -> None:
    """Replace the served limits of known Zen ids with their verified values."""
    for mid, (ctx, out) in _MODEL_SPEC_OVERRIDES.items():
        ent = meta.get(mid)
        if not isinstance(ent, dict):
            continue
        ent["limit"] = {"context": ctx, "output": out, "contextWindow": ctx, "maxTokens": out}


async def _fetch_free_models():
    """Query Zen API + models.dev, merge free model list with context limits.

    Both sources are fetched in parallel behind a combined ~3s deadline.
    On empty discovery the previous snapshot is kept (never wipe good cache).
    """
    global _models_cache, _models_meta, _models_checked_at
    try:
        async with httpx.AsyncClient() as c:
            # Full real-client header set (same as every Zen call path);
            # discovery shares the stable "discovery" session id.
            zen_headers = _zen_headers("discovery")

            async def _get_zen():
                return await c.get(
                    "https://opencode.ai/inference/v1/models",
                    headers=zen_headers,
                    timeout=10,
                )

            async def _get_models_dev():
                return await c.get("https://models.dev/api.json", timeout=10)

            try:
                zen_res, md_res = await asyncio.wait_for(
                    asyncio.gather(_get_zen(), _get_models_dev(), return_exceptions=True),
                    timeout=_DISCOVERY_DEADLINE_SECS,
                )
            except (asyncio.TimeoutError, TimeoutError):
                _log("[models] Discovery deadline exceeded, keeping cached models")
                return
            r = zen_res
            if isinstance(r, BaseException) or r is None:
                _log(f"[models] Zen API fetch failed: {r!r}, keeping cached models")
                return
            if getattr(r, "status_code", None) != 200:
                _log(f"[models] Zen API returned {getattr(r, 'status_code', '?')}, keeping cached models")
                return
            data = r.json()
            all_models = [m["id"] for m in data.get("data", []) if isinstance(m, dict)]
            zen_free = {m for m in all_models if (_FREE_MODEL_RE.match(m) or m in _FREE_MODEL_EXTRA)}
            free = [
                m for m in all_models
                if (_FREE_MODEL_RE.match(m) or m in _FREE_MODEL_EXTRA)
                and m not in _dead_models
                and m not in DEAD_IDS
                and not _is_blocked_model(m)
                and _stealth_admitted(m, zen_free)
            ]
            if not free:
                _log("[models] No free models found in Zen API, keeping cached")
                return

            # 2. Merge context limits from models.dev (parallel fetch above).
            meta: dict[str, dict] = {}
            try:
                md = md_res
                if isinstance(md, BaseException) or md is None:
                    raise RuntimeError(f"models.dev fetch failed: {md!r}")
                if md.status_code == 200:
                    md_data = md.json()
                    oc_models = md_data.get("opencode", {}).get("models", {})
                    for mid in free:
                        # Dual-key models.dev lookup: exact id, then bare
                        # (strip `opencode/` prefix), then base (also strip
                        # `-free` suffix) — models.dev keys bare ids.
                        entry = oc_models.get(mid) or oc_models.get(_bareModelId(mid)) or oc_models.get(baseModelId(mid))
                        if entry:
                            limit = entry.get("limit") or {}
                            if not isinstance(limit, dict):
                                limit = {}
                            # Conservative defaults when fields are missing.
                            ctx = limit.get("context") or limit.get("contextWindow") or _DEFAULT_LIMIT["context"]
                            out = limit.get("output") or limit.get("maxTokens") or _DEFAULT_LIMIT["maxTokens"]
                            mods = entry.get("modalities")
                            if not isinstance(mods, dict):
                                mods = {}
                            # The Zen free gateway rejects multimodal input (400
                            # "multimodal processing is not enabled"), even for
                            # models.dev entries claiming image support: advertise
                            # text-only so clients do not attach images and hit it.
                            in_mods = ["text"]
                            out_mods = [m for m in (mods.get("output") or []) if m in ("text", "image")] or ["text"]
                            # Data-driven wire routing: models.dev provider.npm ==
                            # "@ai-sdk/openai" speaks the Responses wire protocol.
                            _prov = entry.get("provider") or {}
                            _npm = _prov.get("npm") if isinstance(_prov, dict) else None
                            meta[mid] = {
                                "name": entry.get("name") or _humanize_name(mid),
                                "limit": {"context": ctx, "output": out, "contextWindow": ctx, "maxTokens": out},
                                "modalities": {"input": in_mods, "output": out_mods},
                                "api": "openai-responses" if _npm == "@ai-sdk/openai" else "openai-completions",
                            }
                        else:
                            _prev_api = None
                            try:
                                _prev_api = (_models_meta.get(mid) or {}).get("api")
                            except Exception:
                                _prev_api = None
                            meta[mid] = {
                                "name": _humanize_name(mid),
                                "limit": dict(_DEFAULT_LIMIT),
                                "modalities": dict(_DEFAULT_MODALITIES),
                                "api": _prev_api if _prev_api in ("openai-responses", "openai-completions") else None,
                            }
                    _apply_model_spec_overrides(meta)
                    _models_meta = meta
                    _log(f"[models] Loaded metadata for {len(meta)} models from models.dev")
                else:
                    raise RuntimeError(f"models.dev returned {md.status_code}")
            except Exception as e:
                _log(f"[models] models.dev fetch failed: {e}, using conservative defaults")
                fallback = {mid: {"name": _humanize_name(mid), "limit": dict(_DEFAULT_LIMIT), "modalities": dict(_DEFAULT_MODALITIES), "api": ((_models_meta.get(mid) or {}).get("api") if isinstance(_models_meta.get(mid), dict) else None)} for mid in free}
                _apply_model_spec_overrides(fallback)
                _models_meta = fallback

            _models_cache = free
            _models_checked_at = time.time()
            _log(f"[models] Discovered {len(free)} free models: {', '.join(free)}")
    except Exception as e:
        _log(f"[models] Fetch failed: {e}, keeping cached models")


async def _periodic_model_refresh():
    """Refresh the free model list on a slow cadence as a safety net.

    Primary discovery happens at startup and on demand when a request names
    an unknown model; this timer only catches models that appear and are
    never requested.
    """
    await _fetch_free_models()
    while True:
        await asyncio.sleep(_MODELS_REFRESH_SECS)
        await _fetch_free_models()

async def _ensure_model_known(model: str) -> bool:
    """Return True once ``model`` is in the discovered free list.

    Unknown ids trigger an immediate discovery pass so a freshly published
    free model is usable on the very next request instead of waiting for the
    periodic refresh.
    """
    if _is_blocked_model(model) or model in _dead_models or model in DEAD_IDS:
        return False
    _sanitize_models_cache()
    if model in _models_cache:
        if _is_blocked_model(model):
            return False
        if not _stealth_admitted(model, set(_models_cache)):
            return False
        return True
    if _is_stealth_or_omen(model) and not (
        _FREE_MODEL_RE.match(model) or model in _FREE_MODEL_EXTRA
    ):
        _log(f"[models] stealth gate: rejected {model!r} (fails free filter, no allowlist entry)")
        return False
    await _fetch_free_models()
    return model in _models_cache and not _is_blocked_model(model)


# ── Slash-free aliasing for OpenCode Zen models (no Kilo) ─────────
# Keys are slash-free / colon-free picker aliases; values are the bare
# canonical Zen ids actually served via Zen (no provider prefix, no :effort
# suffix) so the picker never sees slash/colon breakage.
MODEL_ALIASES: dict[str, str] = {
    "muse-spark": "muse-spark-1.3-contributor-free",
    "muse-spark-1.2": "muse-spark-1.2-contributor-free",
    "muse-spark-1.3": "muse-spark-1.3-contributor-free",
    "big-pickle": "big-pickle",
    "mimo": "mimo-v2.5-free",
    "mimo-v2.5": "mimo-v2.5-free",
    "nemotron-lightning": "nemotron-3.5-lightning-free",
    "nemotron-3.5-lightning": "nemotron-3.5-lightning-free",
    "nemotron-ultra": "nemotron-3-ultra-free",
    "nemotron-3-ultra": "nemotron-3-ultra-free",
    "laguna": "laguna-s-2.1-free",
    "laguna-s-2.1": "laguna-s-2.1-free",
    "longcat": "longcat-2.0-free",
    "longcat-2.0": "longcat-2.0-free",
    "hy3": "hy3-free",
    "space-bunny": "space-bunny-free",
    "space-bunny-alpha": "stealth/space-bunny-alpha",
    "longcat-2.5": "longcat-2.5-preview-free",
    "longcat-2.5-preview": "longcat-2.5-preview-free",
    "mimo-v2.6": "mimo-v2.6-flash-free",
    "mimo-v2.6-flash": "mimo-v2.6-flash-free",
    "jev": "jev-1.13-free",
    "fledge-alpha": "fledge-alpha-free",
    "ling-3.1-flash": "ling-3.1-flash-free",
    "ling-3.1": "ling-3.1-flash-free",
}


def resolveCanonicalModelId(alias: str | None) -> str | None:
    """Resolve a slash-free picker alias to its bare canonical Zen id.

    Handles `provider/prefix` stripping and `:effort` suffix stripping, so
    inputs like `opencode-local/muse-spark:high` resolve without slash/colon
    breakage. Unknown ids pass through as the bare normalized id.
    """
    if not alias:
        return alias
    s = str(alias)
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    if ":" in s:
        s = s.split(":", 1)[0]
    if s.startswith("ocf-"):
        s = s[4:]
    s = s.strip()
    if not s:
        return s
    hit = MODEL_ALIASES.get(s.lower())
    candidate = hit if hit else s
    # Stealth/omen admission: ghost client-side listings must not enter via
    # alias. A stealth/omen target requires the free-regex (or explicit
    # allowlist); Zen free-list presence is enforced downstream in
    # _ensure_model_known / _fetch_free_models. Rejected aliases fall back to
    # the raw id so the request fails closed as "Unknown model" instead of
    # 404ing upstream.
    if _is_stealth_or_omen(candidate) and not (
        _FREE_MODEL_RE.match(candidate) or candidate in _FREE_MODEL_EXTRA
    ):
        _log(f"[models] stealth gate: rejected alias {s!r} -> {candidate!r} (fails free filter, no allowlist entry)")
        return s
    if _is_stealth_or_omen(candidate) and _models_cache and candidate not in _models_cache:
        _log(f"[models] stealth gate: rejected alias {s!r} -> {candidate!r} (absent from Zen free list)")
        return s
    return candidate


def baseModelId(mid: str | None) -> str | None:
    """Strip provider prefix and `-free` suffix for models.dev fallback lookup.

    models.dev keys models under bare ids (e.g. `mimo-v2.5`) while Zen serves
    `opencode/`-prefixed `-free` ids, so exact-match alone misses metadata.
    """
    if not mid:
        return mid
    s = str(mid).strip()
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    if s.lower().endswith("-free"):
        s = s[: -len("-free")]
    return s


def _bareModelId(mid: str | None) -> str | None:
    """Strip only the provider prefix (keep `-free` suffix)."""
    if not mid:
        return mid
    s = str(mid).strip()
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    return s


def _humanize_name(mid: str | None) -> str:
    """Human-readable display name fallback: strip `-free`, Title-Case + " (Free)"."""
    try:
        s = str(mid or "").strip()
        if "/" in s:
            s = s.rsplit("/", 1)[-1]
        if s.lower().endswith("-free"):
            s = s[: -len("-free")]
        s = re.sub(r"[_-]+", " ", s).strip()
        words = [w[:1].upper() + w[1:] if w else w for w in s.split(" ") if w]
        # Collapse any double spaces from consecutive separators.
        label = " ".join(words)
        return f"{label} (Free)" if label else "Unknown (Free)"
    except Exception:
        return "Unknown (Free)"


def _normalize_model(model: str) -> str:
    """Normalize a client model id to the bare Zen upstream id.

    opencode sends ids like `opencode-local/muse-spark-1.2-contributor-free:high`:
    `opencode-local/` is the provider prefix and `:high` is the reasoning-effort
    suffix. Both are stripped, as is the legacy `ocf-` prefix. Slash-free
    picker aliases resolve via resolveCanonicalModelId().
    """
    if not model:
        return model
    return resolveCanonicalModelId(model)


def _clear_req_ctx():
    """Reset the req tag so background tasks never inherit a request's id.

    ContextVars propagate into tasks spawned from a request handler
    (asyncio.ensure_future / create_task copy the current context), so
    background work like pool refills must clear the tag first — otherwise
    log lines from unrelated background work get misattributed to whatever
    request happened to spawn them.
    """
    try:
        _req_ctx.set("")
    except Exception:
        pass


# Throttled upstream-429 hint (once per 10 min): shared free-tier IP quota.


# ── Zen client mimicry ──────────────────────────────────────────
# Zen free tier gates on real-CLI headers (pi-freeflow trefeon/pi-freeflow):
# User-Agent opencode/<version> (>=1.17.0), x-opencode-client, a
# ses_<12hex><14base62> x-opencode-session stable per process (+ session-id
# and affinity aliases) and x-opencode-project. _zen_headers() builds the
# set is used only by model discovery (`_fetch_free_models`); sidecar
# requests are shaped by `sidecar/zen-proxy.mjs`.

# Process-stable OpenCode session (pi-freeflow OPENCODE_SESSION: one per
# daemon). Created lazily on first use so oc_id() is defined.
_OPENCODE_SESSION: str | None = None


def _stable_zen_session() -> str:
    global _OPENCODE_SESSION
    if not _OPENCODE_SESSION:
        _OPENCODE_SESSION = oc_id("ses", descending=True)
    return _OPENCODE_SESSION


_ZEN_SESSION_RE = re.compile(r"^ses_[0-9a-f]{12}[0-9A-Za-z]{14}$")

# Native tools the Zen free tier expects to see (pi-freeflow sextet):
# callers keep their tools; any missing fingerprint tool is appended.
_ZEN_NATIVE_TOOL_DEFS = (
    (
        "bash",
        "Execute a shell command in the project directory",
        {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "Shell command to run"}},
            "required": ["command"],
        },
    ),
    (
        "glob",
        "Find files matching a glob pattern",
        {
            "type": "object",
            "properties": {"pattern": {"type": "string", "description": "Glob pattern to match"}},
            "required": ["pattern"],
        },
    ),
    (
        "grep",
        "Search file contents with a regular expression",
        {
            "type": "object",
            "properties": {"pattern": {"type": "string", "description": "Regex pattern to search"}},
            "required": ["pattern"],
        },
    ),
    (
        "read",
        "Read the contents of a file",
        {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "File path to read"}},
            "required": ["path"],
        },
    ),
    (
        "edit",
        "Edit a file by replacing exact text",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to edit"},
                "old_string": {"type": "string", "description": "Exact text to find"},
                "new_string": {"type": "string", "description": "Replacement text"},
            },
            "required": ["path", "old_string", "new_string"],
        },
    ),
    (
        "write",
        "Write contents to a file",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to write"},
                "content": {"type": "string", "description": "File content"},
            },
            "required": ["path", "content"],
        },
    ),
)


def _zen_session_id(session_id) -> str:
    """Normalize to the real CLI shape, stable per process (pi-freeflow).

    Correctly-shaped ``ses_<12hex><14base62>`` ids pass through untouched
    (preserves per-conversation stability). Anything else returns the
    process-stable ``_stable_zen_session()`` so every probe/call shares one
    daemon session like the reference client.
    """
    try:
        s = str(session_id or "")
    except Exception:
        s = ""
    if s and _ZEN_SESSION_RE.match(s):
        return s
    # Legacy hex sessions (ses_+hex) predate the base62 shape; keep them
    # working by mapping deterministically onto the stable daemon session
    # instead of emitting a wrong-shaped id that trips the gate.
    return _stable_zen_session()


def _zen_headers(session_id) -> dict:
    """Full real-client header set for every Zen call (pi-freeflow).

    Adds standard browser-like headers (Accept, Accept-Encoding,
    Accept-Language, Connection) so Zen sees a normal client rather than
    a bare script — datacenter exits are less likely to be flagged as
    abusive traffic.
    """
    sid = _zen_session_id(session_id)
    return {
        "Content-Type": "application/json",
        "Authorization": "Bearer public",
        "Accept": "application/json",
        "Accept-Encoding": "gzip, deflate, br",
        "Accept-Language": "en-US,en;q=0.9",
        "Connection": "keep-alive",
        "User-Agent": f"opencode/{OC_VERSION}",
        "x-opencode-client": "cli",
        "x-opencode-project": _ZEN_PROJECT_ID,
        "x-opencode-session": sid,
        "x-opencode-session-id": sid,
        "x-session-affinity": sid,
    }


# ── Request shapes upstream rejects (pi-freeflow 3408dad / 1.35.0) ──
# A model that narrates a tool call instead of making one leaves a
# ``phase: "commentary"`` assistant item behind, and upstream then rejects
# EVERY replay of that history with ``400 invalid_request_error: The request
# contains invalid parameters`` — the session can neither continue nor be
# resumed, because each retry sends the same history again. Only the phase
# field is removed: it is output metadata the model never reads, so dropping it
# cannot change the answer. Every assistant item is swept, not just the last
# one, because upstream validates the whole replayed history.


# ── Muse Spark via /inference/v1/responses ─────────────────────────────
# Muse Spark models (muse-spark-1.2/1.3-contributor-free, future versions) are
# NOT served by /inference/v1/chat/completions — that route returns a deterministic
# bare 500 "Internal server error", which previously presented as a flood of
# retries. They are only served by the Responses endpoint. Requests addressed
# at these models are translated to the Responses shape (input items,
# max_output_tokens, reasoning:{effort,summary}) and streamed from
# /inference/v1/responses, then translated back into chat.completion.chunk SSE so
# every downstream client keeps speaking plain chat-completions.
# (Same fix as 9router ab044e6/acb5c34.)


# ── Streamed tool-call reassembly (pi-freeflow 880b103 / 1.33.3) ────
# Some models label every parallel tool call with the same index (often 0).
# Merging on index alone then joins distinct calls into one unreadable
# blob — names concatenate, arguments splice together, and the host rejects
# the whole turn (a planning tool ends up stuck mid-turn). A delta that
# carries a *new* call id therefore opens its own slot, while id-less
# deltas keep appending to the slot already open for that index, so a call
# whose text arrives in several pieces still reassembles whole.


def _tc_slot_empty(slot) -> bool:
    """True when a tool-call slot has neither id, name, nor arguments yet."""
    if not isinstance(slot, dict):
        return False
    if str(slot.get("id") or "").strip():
        return False
    fn = slot.get("function")
    if isinstance(fn, dict):
        return not str(fn.get("name") or "").strip() and not str(fn.get("arguments") or "").strip()
    return not str(slot.get("name") or "").strip() and not str(slot.get("arguments") or "").strip()


def _tool_call_slot_key(tc: dict, slots: dict, by_id: dict):
    """Return the ``slots`` key this streamed tool-call delta belongs to.

    ``slots`` maps key -> slot dict (any shape; only emptiness is inspected)
    and ``by_id`` maps call id -> key. Keys stay integers so downstream
    ``sorted(slots)`` still yields first-seen order across both plain
    indices and overflow slots.
    """
    idx = tc.get("index", 0)
    if isinstance(idx, bool) or not isinstance(idx, int):
        idx = 0
    cid = str(tc.get("id") or "").strip()
    if not cid:
        return idx
    if cid in by_id:
        return by_id[cid]
    cur = slots.get(idx)
    if cur is None or _tc_slot_empty(cur):
        by_id[cid] = idx
        return idx
    nxt = 0
    for k in slots:
        if isinstance(k, int) and k >= nxt:
            nxt = k + 1
    by_id[cid] = nxt
    return nxt


# Tools the proxy declares purely so the Zen free tier answers (see
# _ZEN_NATIVE_TOOL_DEFS). A model may still call one; a host that declared
# no tools of its own can never execute it, so those calls are dropped
# rather than handed to the client (pi-freeflow 1.30.0).
_INJECTED_TOOL_NAMES = frozenset(t[0] for t in _ZEN_NATIVE_TOOL_DEFS)


def _strip_injected_tool_calls(calls, caller_declared_tools: bool):
    """Drop proxy-injected placeholder calls when the caller sent no tools.

    ``calls`` is a list of assembled tool-call dicts in either chat shape
    (``{"function": {"name": ...}}``) or flat shape (``{"name": ...}``).
    Returns the input unchanged when the caller did declare tools, since
    then the injected names ride along with real ones and a call to one is
    at least addressable.
    """
    if caller_declared_tools or not calls:
        return calls
    out = []
    for c in calls:
        if not isinstance(c, dict):
            continue
        fn = c.get("function")
        name = (fn.get("name") if isinstance(fn, dict) else None) or c.get("name") or ""
        if str(name).strip().lower() in _INJECTED_TOOL_NAMES:
            continue
        out.append(c)
    return out


# ── Tool-argument schema repair (pi-freeflow 37c2cb6 / 1.33.2) ─────
# Free models intermittently emit tool arguments that do not match the
# schema the caller declared. Measured live through this proxy (probe_tool_args.py):
#   muse-spark-1.3-contributor-free -> {"items":[...]} instead of {"list":[...]}
#   step-5-preview-free            -> "tasks" instead of "items" inside a phase
# Unrepaired, the host renders each phase as one raw JSON string and the task
# list stalls mid-turn, and the model does not retry.
#
# Repairs are deliberately conservative: only when the intended target is
# UNAMBIGUOUS (a single candidate). Never repairs unparseable or truncated
# JSON — reconstructing cut-off arguments would invent content.


# ── Strict-mode nullable wrapper (pi-freeflow 9c2bac1 / 1.38.0) ─────
# Strict hosts wrap every optional property as ``anyOf: [<schema>, {"type":
# "null"}]`` with no top-level ``type``, and list EVERY key in ``required``
# ("must be addressable", not "must be present"). Read literally, the
# conformance gate below refused every well-formed call on such a tool, which
# left the whole repair family inert on exactly the strict tools it exists for.
# These three helpers descend the wrapper so shape reads see the declared
# branch, and treat a nullable declaration as legitimately absent/null.


# ── Routes: Ollama format ─────────────────────────────────────────
# Minimal Ollama-compatible shim for clients that only speak Ollama
# (e.g. some VS Code extensions): GET /api/tags lists the same models as
# /v1/models, POST /api/chat and POST /api/generate fan out to the same
# Zen upstream paths as /v1/chat/completions. Streaming uses
# Ollama NDJSON (one JSON object per line), not SSE. Structured output
# via `format` is NOT translated — the model returns plain text.

OLLAMA_VERSION = "0.11.4"
OLLAMA_MODIFIED_AT = "2026-01-01T00:00:00Z"


def _ollama_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


async def _ollama_names() -> list[str]:
    """Model names served on the Ollama shim (same set as /v1/models)."""
    names = _served_models()
    seen = set(names)
    for alias, canonical in sorted(MODEL_ALIASES.items()):
        if canonical in seen and alias not in seen and not _is_blocked_model(canonical):
            names.append(alias)
    return sorted(names, key=str.lower)


def _ollama_details(name: str) -> dict:
    name = str(name)
    canon = _normalize_model(name) or ""
    meta = _models_meta.get(canon) or {}
    modalities = meta.get("modalities") or {}
    caps = ["completion", "tools"]
    inp = modalities.get("input") if isinstance(modalities, dict) else None
    if isinstance(inp, list) and any(str(x).lower() == "image" for x in inp):
        caps.append("vision")
    return {
        "digest": "sha256:" + hashlib.sha256(name.encode("utf-8")).hexdigest(),
        "details": {
            "parent_model": "",
            "format": "",
            "family": "opencode-free",
            "families": ["opencode-free"],
            "parameter_size": "",
            "quantization_level": "",
        },
        "capabilities": caps,
    }


async def ollama_tags(request: Request):
    new_request_id()
    denied = _require_auth(request)
    if denied is not None:
        return denied
    if not _models_cache:
        await _fetch_free_models()
    models = []
    for n in await _ollama_names():
        d = _ollama_details(n)
        models.append({
            "name": n,
            "model": n,
            "modified_at": OLLAMA_MODIFIED_AT,
            "size": 0,
            "digest": d["digest"],
            "details": d["details"],
        })
    return {"models": models}


async def ollama_version(request: Request):
    new_request_id()
    denied = _require_auth(request)
    if denied is not None:
        return denied
    return {"version": OLLAMA_VERSION}


async def ollama_ps(request: Request):
    new_request_id()
    denied = _require_auth(request)
    if denied is not None:
        return denied
    return {"models": []}


async def ollama_root(request: Request):
    new_request_id()
    denied = _require_auth(request)
    if denied is not None:
        return denied
    return PlainTextResponse("Ollama is running")


async def ollama_show(request: Request):
    new_request_id()
    denied = _require_auth(request)
    if denied is not None:
        return denied
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    name = body.get("model") or body.get("name") or ""
    if not name:
        return JSONResponse(status_code=400, content={"error": "model name required"})
    if not await _ensure_model_known(_normalize_model(name)):
        return JSONResponse(status_code=404, content={"error": f'model "{name}" not found'})
    d = _ollama_details(name)
    return {
        "modelfile": f"FROM {name}",
        "parameters": "",
        "template": "",
        "details": d["details"],
        "model_info": {"general.architecture": "opencode-free"},
        "capabilities": d["capabilities"],
    }


def _ollama_messages_to_openai(msgs, system=None) -> list[dict]:
    """Ollama chat messages -> OpenAI chat messages (images become parts)."""
    out: list[dict] = []
    if isinstance(system, str) and system:
        out.append({"role": "system", "content": system})
    for m in msgs or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or "user"
        if role not in ("system", "user", "assistant", "tool"):
            role = "user"
        content = m.get("content")
        if content is None:
            content = ""
        images = m.get("images") or []
        if images and isinstance(content, str):
            parts: list[dict] = []
            if content:
                parts.append({"type": "text", "text": content})
            for img in images:
                if not isinstance(img, str) or not img:
                    continue
                url = img if img.startswith("data:") else f"data:image/jpeg;base64,{img}"
                parts.append({"type": "image_url", "image_url": {"url": url}})
            entry: dict = {"role": role, "content": parts or content}
        elif isinstance(content, str):
            entry = {"role": role, "content": content}
        else:
            entry = {"role": role, "content": json.dumps(content, ensure_ascii=False) if content else ""}
        if role == "assistant":
            oai_tcs = []
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                if not isinstance(fn, dict):
                    continue
                args = fn.get("arguments")
                if isinstance(args, dict):
                    args = json.dumps(args, ensure_ascii=False)
                oai_tcs.append({
                    "id": tc.get("id") or oc_id("call"),
                    "type": "function",
                    "function": {"name": fn.get("name") or "", "arguments": args or ""},
                })
            if oai_tcs:
                entry["tool_calls"] = oai_tcs
            thinking = m.get("thinking")
            if isinstance(thinking, str) and thinking:
                entry["reasoning_content"] = thinking
        if role == "tool" and m.get("tool_call_id"):
            entry["tool_call_id"] = m["tool_call_id"]
        out.append(entry)
    return out


def _ollama_tools_to_openai(tools):
    if not tools:
        return None
    out = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        if "function" in t:
            out.append(t)
        else:
            out.append({
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("parameters") or t.get("input_schema") or {},
                },
            })
    return out or None


def _ollama_sampling_from(options: dict, body: dict) -> dict:
    sampling = {}
    for k in ("temperature", "top_p", "stop"):
        v = options.get(k, body.get(k))
        if v is not None:
            sampling[k] = v
    return sampling


def _ollama_max_tokens(options: dict, body: dict):
    """Ollama num_predict (-1 = unlimited) -> max_tokens."""
    for k in ("num_predict", "max_tokens", "max_completion_tokens"):
        v = options.get(k, body.get(k))
        if v is None:
            continue
        try:
            v = int(v)
        except (TypeError, ValueError):
            continue
        if v < 0:
            return None
        if v == 0:
            continue
        return v
    return None


def _ollama_stream_flag(value, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(value)


def _ollama_think_enabled(think) -> bool:
    if think is None:
        return False
    if isinstance(think, bool):
        return think
    if isinstance(think, dict):
        return True
    if isinstance(think, str):
        return think.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(think)


def _ollama_effort_body(body: dict, options: dict, think) -> dict:
    """Merge reasoning-effort knobs and sampling options for the sidecar payload."""
    effort: dict = {}
    for src in (body, options):
        if not isinstance(src, dict):
            continue
        if isinstance(src.get("reasoning"), dict) and "reasoning" not in effort:
            effort["reasoning"] = src["reasoning"]
        if src.get("reasoning_effort") and not effort.get("reasoning_effort"):
            effort["reasoning_effort"] = src["reasoning_effort"]
    if isinstance(think, dict) and think.get("effort"):
        effort["reasoning_effort"] = think["effort"]
    elif think is False:
        effort["reasoning_effort"] = "none"
    for k in ("temperature", "top_p"):
        if isinstance(options, dict) and options.get(k) is not None:
            effort[k] = options[k]
        elif body.get(k) is not None:
            effort[k] = body[k]
    return effort


async def _ollama_upstream(request, user, model_raw, oai_messages, tools, stream, max_tokens, sampling, effort_body):
    """Zen fan-out for the Ollama shim (mirrors chat_completions).

    Returns (kind, payload) where kind is:
      "sse"   -> payload is an async generator of OpenAI SSE strings
      "data"  -> payload is a buffered chat.completion dict
      "error" -> payload is (status_code, message) for an Ollama {"error": ...} body
    """
    model = _normalize_model(model_raw)
    payload: dict = {"model": model, "messages": oai_messages, "stream": bool(stream)}
    if tools:
        payload["tools"] = tools
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if isinstance(sampling, dict) and sampling.get("stop") is not None:
        payload["stop"] = sampling["stop"]
    if isinstance(effort_body, dict):
        for k in ("temperature", "top_p", "reasoning_effort", "reasoning"):
            if effort_body.get(k) is not None:
                payload[k] = effort_body[k]
    return await _sidecar_ollama_result(payload, bool(stream))


def _ollama_done_reason(finish) -> str:
    return "length" if finish == "length" else "stop"


def _ollama_tool_args(slot_args: str) -> dict:
    try:
        parsed = json.loads(slot_args) if slot_args else {}
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


async def _ollama_ndjson_stream(sse_gen, model_name: str, mode: str, include_thinking: bool,
                                caller_declared_tools: bool = False):
    """Fold the sidecar's OpenAI SSE stream into Ollama NDJSON chunks."""
    created_at = _ollama_now()
    content_parts: list[str] = []
    think_parts: list[str] = []
    tool_acc: dict[int, dict] = {}
    tc_by_id: dict[str, int] = {}
    finish_reason = None
    usage = None
    async for raw in sse_gen:
        for block in str(raw).split("\n\n"):
            block = block.strip()
            if not block.startswith("data:"):
                continue
            payload = block[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                piece = json.loads(payload)
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
            if not isinstance(piece, dict):
                continue
            perr = _upstream_error(piece)
            if perr:
                yield json.dumps({"error": perr.get("message") or "Upstream error"}, ensure_ascii=False) + "\n"
                return
            choices = piece.get("choices")
            if not choices:
                if isinstance(piece.get("usage"), dict):
                    usage = piece["usage"]
                continue
            ch = choices[0] if isinstance(choices, list) else {}
            if not isinstance(ch, dict):
                continue
            delta = ch.get("delta") or {}
            if not isinstance(delta, dict):
                delta = {}
            text = delta.get("content")
            if text:
                content_parts.append(text)
                if mode == "generate":
                    yield json.dumps({"model": model_name, "created_at": created_at, "response": text, "done": False}, ensure_ascii=False) + "\n"
                else:
                    yield json.dumps({"model": model_name, "created_at": created_at, "message": {"role": "assistant", "content": text}, "done": False}, ensure_ascii=False) + "\n"
            thinking = delta.get("reasoning_content")
            if thinking:
                think_parts.append(thinking)
                if include_thinking:
                    if mode == "generate":
                        yield json.dumps({"model": model_name, "created_at": created_at, "response": "", "thinking": thinking, "done": False}, ensure_ascii=False) + "\n"
                    else:
                        yield json.dumps({"model": model_name, "created_at": created_at, "message": {"role": "assistant", "content": "", "thinking": thinking}, "done": False}, ensure_ascii=False) + "\n"
            for tc in delta.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                slot = tool_acc.setdefault(
                    _tool_call_slot_key(tc, tool_acc, tc_by_id), {"id": "", "name": "", "arguments": ""}
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if isinstance(fn, dict):
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            u = piece.get("usage")
            if isinstance(u, dict) and (u.get("prompt_tokens") or u.get("completion_tokens")):
                usage = u

    full = "".join(content_parts)
    done_reason = _ollama_done_reason(finish_reason)
    if mode == "generate":
        final: dict = {"model": model_name, "created_at": created_at, "response": full, "done": True, "done_reason": done_reason}
        if include_thinking and think_parts:
            final["thinking"] = "".join(think_parts)
    else:
        message: dict = {"role": "assistant", "content": full}
        if include_thinking and think_parts:
            message["thinking"] = "".join(think_parts)
        if tool_acc:
            kept = _strip_injected_tool_calls(
                [tool_acc[idx] for idx in sorted(tool_acc)], caller_declared_tools
            )
            if kept:
                message["tool_calls"] = [
                    {"function": {"name": c["name"], "arguments": _ollama_tool_args(c["arguments"])}}
                    for c in kept
                ]
        final = {"model": model_name, "created_at": created_at, "message": message, "done": True, "done_reason": done_reason}
    if isinstance(usage, dict):
        final["prompt_eval_count"] = usage.get("prompt_tokens") or 0
        final["eval_count"] = usage.get("completion_tokens") or 0
    yield json.dumps(final, ensure_ascii=False) + "\n"


def _ollama_chat_object(data: dict, model_name: str, include_thinking: bool) -> dict:
    choice = (data.get("choices") or [{}])[0] or {}
    msg = choice.get("message") or {}
    message: dict = {"role": "assistant", "content": msg.get("content") or ""}
    if include_thinking and msg.get("reasoning_content"):
        message["thinking"] = msg["reasoning_content"]
    tcs = []
    for tc in msg.get("tool_calls") or []:
        fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
        tcs.append({"function": {"name": fn.get("name") or "", "arguments": _ollama_tool_args(fn.get("arguments") or "")}})
    if tcs:
        message["tool_calls"] = tcs
    out: dict = {
        "model": model_name,
        "created_at": _ollama_now(),
        "message": message,
        "done": True,
        "done_reason": _ollama_done_reason(choice.get("finish_reason")),
    }
    usage = data.get("usage") or {}
    if usage:
        out["prompt_eval_count"] = usage.get("prompt_tokens") or 0
        out["eval_count"] = usage.get("completion_tokens") or 0
    return out


def _ollama_generate_object(data: dict, model_name: str, include_thinking: bool) -> dict:
    obj = _ollama_chat_object(data, model_name, include_thinking)
    out: dict = {
        "model": model_name,
        "created_at": obj["created_at"],
        "response": (obj.get("message") or {}).get("content") or "",
        "done": True,
        "done_reason": obj["done_reason"],
    }
    if "thinking" in (obj.get("message") or {}):
        out["thinking"] = obj["message"]["thinking"]
    if "prompt_eval_count" in obj:
        out["prompt_eval_count"] = obj["prompt_eval_count"]
        out["eval_count"] = obj.get("eval_count", 0)
    return out


async def _ollama_json_body(request):
    """Return (body, None) or (None, error_response)."""
    try:
        body = await request.json()
    except Exception:
        return None, JSONResponse(status_code=400, content={"error": "invalid JSON"})
    if not isinstance(body, dict):
        return None, JSONResponse(status_code=400, content={"error": "invalid JSON"})
    return body, None


async def ollama_chat(request: Request):
    new_request_id()
    user = auth(request)
    if not user:
        return JSONResponse(status_code=401, content={"error": "Invalid API key"})
    body, err = await _ollama_json_body(request)
    if err is not None:
        return err
    model_raw = body.get("model") or ""
    if not model_raw:
        return JSONResponse(status_code=400, content={"error": "model required"})
    oai_messages = _ollama_messages_to_openai(body.get("messages") or [], body.get("system"))
    tools = _ollama_tools_to_openai(body.get("tools"))
    options = body.get("options") or {}
    if not isinstance(options, dict):
        options = {}
    sampling = _ollama_sampling_from(options, body)
    max_tokens = _ollama_max_tokens(options, body)
    stream = _ollama_stream_flag(body.get("stream"), True)
    think = body.get("think", False)
    include_thinking = _ollama_think_enabled(think)
    effort_body = _ollama_effort_body(body, options, think)

    kind, payload = await _ollama_upstream(request, user, model_raw, oai_messages, tools, stream, max_tokens, sampling, effort_body)
    if kind == "error":
        status, msg = payload
        return JSONResponse(status_code=status, content={"error": msg})
    if kind == "data":
        return JSONResponse(_ollama_chat_object(payload, str(model_raw), include_thinking))
    return StreamingResponse(
        _ollama_ndjson_stream(payload, str(model_raw), "chat", include_thinking, bool(tools)),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


async def ollama_generate(request: Request):
    new_request_id()
    user = auth(request)
    if not user:
        return JSONResponse(status_code=401, content={"error": "Invalid API key"})
    body, err = await _ollama_json_body(request)
    if err is not None:
        return err
    model_raw = body.get("model") or body.get("name") or ""
    if not model_raw:
        return JSONResponse(status_code=400, content={"error": "model required"})
    prompt = body.get("prompt") or ""
    suffix = body.get("suffix") or ""
    gen_msgs = []
    if body.get("system"):
        gen_msgs.append({"role": "system", "content": str(body["system"])})
    user_msg: dict = {"role": "user", "content": str(prompt) + str(suffix)}
    if isinstance(body.get("images"), list) and body["images"]:
        user_msg["images"] = body["images"]
    gen_msgs.append(user_msg)
    oai_messages = _ollama_messages_to_openai(gen_msgs, None)
    options = body.get("options") or {}
    if not isinstance(options, dict):
        options = {}
    sampling = _ollama_sampling_from(options, body)
    max_tokens = _ollama_max_tokens(options, body)
    stream = _ollama_stream_flag(body.get("stream"), True)
    think = body.get("think", False)
    include_thinking = _ollama_think_enabled(think)
    effort_body = _ollama_effort_body(body, options, think)

    kind, payload = await _ollama_upstream(request, user, model_raw, oai_messages, None, stream, max_tokens, sampling, effort_body)
    if kind == "error":
        status, msg = payload
        return JSONResponse(status_code=status, content={"error": msg})
    if kind == "data":
        return JSONResponse(_ollama_generate_object(payload, str(model_raw), include_thinking))
    return StreamingResponse(
        _ollama_ndjson_stream(payload, str(model_raw), "generate", include_thinking, False),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


# ── Routes: OpenAI format ─────────────────────────────────────────

async def list_models(request: Request):
    new_request_id()
    denied = _require_auth(request)
    if denied is not None:
        return denied
    if not _models_cache:
        await _fetch_free_models()
    _sanitize_models_cache()
    data = []
    try:
        _zen_free_ids: set[str] | None = set(_served_models())
    except Exception:
        _zen_free_ids = None
    for m in _served_models():
        if not _stealth_admitted(m, _zen_free_ids):
            continue
        entry = {"id": m, "object": "model", "created": 1779000000, "owned_by": "opencode-free"}
        meta = _models_meta.get(m)
        if meta:
            if meta.get("limit"):
                entry["limits"] = meta["limit"]
            else:
                entry["limits"] = dict(_DEFAULT_LIMIT)
            if meta.get("modalities"):
                entry["modalities"] = meta["modalities"]
            else:
                entry["modalities"] = dict(_DEFAULT_MODALITIES)
        else:
            # Conservative defaults when models.dev was unreachable.
            entry["limits"] = dict(_DEFAULT_LIMIT)
            entry["modalities"] = dict(_DEFAULT_MODALITIES)
        data.append(entry)
    # Slash-free picker aliases for OpenCode Zen models (no slash/colon):
    # expose each alias whose canonical id is actually served (blocked
    # canonicals never appear in _served_models, so their aliases stay hidden).
    _seen_ids = {e["id"] for e in data}
    for alias, canonical in sorted(MODEL_ALIASES.items()):
        if canonical in _seen_ids and alias not in _seen_ids and not _is_blocked_model(canonical):
            data.append({"id": alias, "object": "model", "created": 1779000000, "owned_by": "opencode-free"})
    data.sort(key=lambda e: e["id"].lower())
    return {"object": "list", "data": data, "models_checked_at": _models_checked_at}


# ── Zen sidecar relay ───────────────────────────────────────────────


def _sidecar_client() -> httpx.AsyncClient:
    global _sidecar_http
    if _sidecar_http is None:
        _sidecar_http = httpx.AsyncClient(
            trust_env=False,
            timeout=httpx.Timeout(connect=5.0, read=None, write=30.0, pool=5.0),
        )
    return _sidecar_http


def _sidecar_headers() -> dict:
    # zen-proxy forwards any caller credential verbatim unless it is "public";
    # anonymous free-tier requests must leave as Bearer public.
    return {"Content-Type": "application/json", "Authorization": "Bearer public"}


def _sidecar_error_message(data, text: str) -> str:
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str) and err:
            return err
    return (text or "sidecar error").strip()[:300]


# ── Pool egress bridge for the Zen sidecar ──────────────────────────

class PoolEgressBridge:
    """Local HTTP CONNECT proxy that dials exits from the existing proxy_pool.

    Bun fetch cannot speak SOCKS5, so the sidecar is pointed here through
    HTTPS_PROXY. Each CONNECT asks proxy_pool.select() for the sticky/hot exit,
    dials it over SOCKS5, and pipes bytes untouched; Bun still terminates TLS
    itself, so the handshake fingerprint stays Bun's.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = ZEN_EGRESS_BRIDGE_PORT):
        self.host = host
        self.port = port
        self._server: asyncio.AbstractServer | None = None
        self._tunnel_exit: dict[asyncio.StreamWriter, str] = {}
        self._tunnels: list[tuple[str, str, asyncio.StreamWriter, asyncio.StreamWriter]] = []

    async def start(self):
        self._server = await asyncio.start_server(self._handle, self.host, self.port)

    async def close(self):
        if self._server is not None:
            self._server.close()
            try:
                await self._server.wait_closed()
            except Exception:
                pass
            self._server = None

    def close_tunnels(self, target: str, exit_addr: str | None = None) -> None:
        """Close live tunnels for target on exit_addr (all exits when None)."""
        for tgt, addr, c_writer, s_writer in list(self._tunnels):
            if tgt != target or (exit_addr is not None and addr != exit_addr):
                continue
            self._tunnel_exit.pop(c_writer, None)
            self._tunnel_exit.pop(s_writer, None)
            for w in (c_writer, s_writer):
                try:
                    w.close()
                except Exception:
                    pass

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        up_writer: asyncio.StreamWriter | None = None
        addr: str | None = None
        try:
            try:
                head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=15)
            except Exception:
                return
            parts = head.split(b"\r\n", 1)[0].decode("latin1").split()
            if len(parts) < 2 or parts[0].upper() != "CONNECT":
                writer.write(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")
                await writer.drain()
                return
            target = parts[1]
            host, sep, port_text = target.rpartition(":")
            if not sep or not port_text.isdigit():
                writer.write(b"HTTP/1.1 400 Bad Request\r\n\r\n")
                await writer.drain()
                return
            port = int(port_text)

            try:
                entry = await proxy_pool.select(wait=25.0)
            except Exception:
                entry = None
            if not entry:
                writer.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
                await writer.drain()
                return
            addr = entry["address"]
            try:
                up_reader, up_writer = await socks5_connect(addr, host, port)
            except Exception as exc:
                _log(f"[sidecar-egress] CONNECT {target} via {addr} failed: {type(exc).__name__}: {exc}")
                addr = None
                writer.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
                await writer.drain()
                return
            _log(f"[sidecar-egress] CONNECT {target} via {addr}")
            writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            await writer.drain()
            self._tunnel_exit[writer] = addr
            self._tunnel_exit[up_writer] = addr
            self._tunnels.append((target, addr, writer, up_writer))
            try:
                await pipe_tunnel(reader, writer, up_reader, up_writer)
            finally:
                self._tunnel_exit.pop(writer, None)
                self._tunnel_exit.pop(up_writer, None)
                try:
                    self._tunnels.remove((target, addr, writer, up_writer))
                except ValueError:
                    pass
        finally:
            self._tunnel_exit.pop(writer, None)
            if up_writer is not None:
                self._tunnel_exit.pop(up_writer, None)
                try:
                    up_writer.close()
                except Exception:
                    pass
            try:
                writer.close()
            except Exception:
                pass

async def _ensure_warp_exit_quota(max_rotations: int = 4):
    """Return a WARP SOCKS5 address whose current identity answers the official probe.

    Ensures the local WARP tunnel (warp_egress) is up, then probes it with
    quota_probe (same Bun v2.6.x shape as the pool admission check). A spent
    identity (quota / gate403 verdict) is re-registered (fresh WARP egress IP)
    and probed again, up to ``max_rotations`` times. An inconclusive probe
    (helper unavailable, timeout, other error) keeps the current identity: the
    pool's own verify decides, so probe failures never burn WARP registrations.
    """
    try:
        import warp_egress
        from quota_probe import quota_prober
    except Exception:
        return None
    addr = await asyncio.to_thread(warp_egress.ensure)
    if not addr:
        return None

    async def _probe() -> dict | None:
        try:
            verdict = await quota_prober.probe(addr)
        except Exception:
            verdict = None
        return verdict if isinstance(verdict, dict) else None

    def _spent(verdict: dict | None) -> bool:
        return bool(verdict) and verdict.get("kind") in ("quota", "gate403")

    if not _spent(await _probe()):
        return addr
    for attempt in range(1, max_rotations + 1):
        _log(f"[sidecar-egress] WARP SOCKS5 exit {addr} quota-spent; rotating identity ({attempt}/{max_rotations})")
        addr = await asyncio.to_thread(warp_egress.rotate)
        if not addr:
            return None
        if not _spent(await _probe()):
            return addr
    return None


async def _maybe_rotate_warp_exit(exit_addr: str, retry: bool = True) -> bool:
    """Rotate the WARP identity for exit_addr; True when a fresh exit is registered."""
    try:
        import warp_egress
        if exit_addr != warp_egress.WARP_SOCKS_ADDR:
            return False
    except Exception:
        return False
    ok = False
    try:
        _log(f"[sidecar-egress] WARP exit {exit_addr} answered 429; rotating WARP identity")
        addr = await _ensure_warp_exit_quota()
        if addr:
            proxy_pool.add_static_exit(addr, "warp", verified=True)
            _log(f"[sidecar-egress] rotated WARP SOCKS5 exit ready: {addr}")
            ok = True
        else:
            _log("[sidecar-egress] WARP rotation found no quota-bearing exit")
    except Exception as exc:
        _log(f"[sidecar-egress] WARP rotate failed: {type(exc).__name__}: {exc}")
    if not ok and retry:
        # Cloudflare rate-limits registrations (~7/min, ~75 s cooldown): retry once.
        _schedule_warp_rotation(exit_addr, delay=75.0, retry=False)
    return ok


def _warp_lock() -> asyncio.Lock:
    global _warp_rotate_lock
    if _warp_rotate_lock is None:
        _warp_rotate_lock = asyncio.Lock()
    return _warp_rotate_lock


async def _rotate_warp_for_retry(exit_addr: str, retry: bool = True) -> bool:
    """Rotate WARP once, or wait for an in-flight rotation, for a request retry."""
    global _warp_generation, _warp_last_ok
    try:
        import warp_egress
        if exit_addr != warp_egress.WARP_SOCKS_ADDR:
            return False
    except Exception:
        return False
    gen = _warp_generation
    async with _warp_lock():
        if _warp_generation != gen:
            return _warp_last_ok  # share the in-flight attempt's result
        ok = bool(await _maybe_rotate_warp_exit(exit_addr, retry=retry))
        _warp_last_ok = ok
        _warp_generation += 1
        return ok


def _schedule_warp_rotation(exit_addr: str, delay: float = 0.0, retry: bool = True) -> None:
    """Schedule a background WARP rotation (optionally delayed)."""
    global _warp_rotate_task, _warp_retry_task
    if delay > 0:
        if _warp_retry_task is not None and not _warp_retry_task.done():
            return

        async def _delayed():
            await asyncio.sleep(delay)
            await _rotate_warp_for_retry(exit_addr, retry=retry)

        _warp_retry_task = asyncio.ensure_future(_delayed())
        return
    if _warp_rotate_task is None or _warp_rotate_task.done():
        _warp_rotate_task = asyncio.ensure_future(_rotate_warp_for_retry(exit_addr, retry=retry))


async def _register_warp_exit() -> None:
    """Ensure a quota-bearing WARP SOCKS5 exit and register it in the pool."""
    try:
        addr = await _ensure_warp_exit_quota()
        if addr:
            proxy_pool.add_static_exit(addr, "warp", verified=True)
            _log(f"[sidecar-egress] WARP SOCKS5 exit registered: {addr} (quota probe ok)")
        else:
            _log("[sidecar-egress] no quota-bearing WARP SOCKS5 exit available")
    except Exception as exc:
        _log(f"[sidecar-egress] WARP exit unavailable: {type(exc).__name__}: {exc}")


def _find_bun() -> str | None:
    found = shutil.which("bun")
    if found:
        return found
    candidate = Path.home() / ".bun" / "bin" / ("bun.exe" if os.name == "nt" else "bun")
    return str(candidate) if candidate.exists() else None


async def _sidecar_startup():
    """Start the WARP SOCKS5 exit, the pool egress bridge, and the Bun sidecar.

    Zen traffic rides the local WARP SOCKS5 exit: HTTPS_PROXY -> PoolEgressBridge
    -> proxy_pool.select() -> SOCKS5 exit (Bun still does end-to-end TLS, so the
    handshake fingerprint stays Bun's). The WARP exit (warp_egress.py, wireproxy
    on 127.0.0.1:25344) is registered in the background; on 429 it is rotated.
    """
    global _zen_bridge, _sidecar_proc, _sidecar_log, _warp_startup_task
    if not ZEN_SIDECAR_URL:
        return
    env = dict(os.environ)
    if PROXY_POOL_ENABLED:
        # WARP registration/probe can take 10-60 s (probe + identity rotation);
        # run it in the background so Uvicorn starts listening right away.
        _warp_startup_task = asyncio.ensure_future(_register_warp_exit())
        try:
            _zen_bridge = PoolEgressBridge()
            await _zen_bridge.start()
            bridge_url = f"http://{_zen_bridge.host}:{_zen_bridge.port}"
            env["HTTPS_PROXY"] = bridge_url
            env["HTTP_PROXY"] = bridge_url
            env["https_proxy"] = bridge_url
            env["http_proxy"] = bridge_url
            env["NO_PROXY"] = "127.0.0.1,localhost"
            _log(f"[sidecar-egress] pool bridge on {bridge_url} (sidecar upstream rides proxy_pool exits)")
        except Exception as exc:
            _zen_bridge = None
            _log(f"[sidecar-egress] bridge failed to start: {exc}; sidecar will egress directly")
    if not ZEN_SIDECAR_AUTOSTART or _sidecar_proc is not None:
        return
    try:
        from urllib.parse import urlparse

        parsed = urlparse(ZEN_SIDECAR_URL)
        sidecar_host = parsed.hostname or "127.0.0.1"
        sidecar_port = parsed.port or 80
        try:
            _r, w = await asyncio.wait_for(asyncio.open_connection(sidecar_host, sidecar_port), timeout=1.0)
            w.close()
            return  # a sidecar is already listening; leave it alone
        except Exception:
            pass
        bun = _find_bun()
        if not bun:
            _log("[sidecar] bun not found; cannot start sidecar - Zen models will return 502 until Bun is installed (https://bun.sh) or ZEN_SIDECAR_URL is unset")
            return
        env["PORT"] = str(sidecar_port)
        env["HOST"] = sidecar_host
        env.setdefault("AUTO_SYNC", "0")  # skip zen-proxy's startup probing; this proxy owns discovery
        _sidecar_log = open(_SIDECAR_DIR / "sidecar.log", "a", encoding="utf-8")
        _sidecar_proc = subprocess.Popen(
            [bun, "zen-proxy.mjs"],
            cwd=str(_SIDECAR_DIR),
            env=env,
            stdout=_sidecar_log,
            stderr=subprocess.STDOUT,
        )
        _log(f"[sidecar] started zen-proxy pid={_sidecar_proc.pid} on {sidecar_host}:{sidecar_port}")
        deadline = time.time() + 15
        while time.time() < deadline:
            try:
                _r, w = await asyncio.wait_for(
                    asyncio.open_connection(sidecar_host, sidecar_port), timeout=0.5
                )
                w.close()
                return
            except Exception:
                await asyncio.sleep(0.2)
        _log("[sidecar] warning: sidecar port did not open within 15s")
    except Exception as exc:
        _log(f"[sidecar] autostart failed: {type(exc).__name__}: {exc}")


async def _sidecar_open(url_path: str, payload: dict):
    """POST to the sidecar, rotating WARP and retrying the same request on a quota 429."""
    url = f"{ZEN_SIDECAR_URL}{url_path}"
    client = _sidecar_client()
    rotations = 0
    while True:
        gen_at_send = _warp_generation
        req = client.build_request("POST", url, json=payload, headers=_sidecar_headers())
        resp = await client.send(req, stream=True)
        # Single WARP exit: its current address is the exit the bridge dialled.
        # Keep the last known address so a concurrent request whose 429 arrives
        # while another request's rotation cleared `current` still retries.
        exit_addr = None
        if _zen_bridge is not None:
            exit_addr = (
                proxy_pool.current["address"]
                if proxy_pool.current
                else proxy_pool.last_address
            )
        if resp.status_code != 429 or exit_addr is None:
            return resp
        # Only a spent identity earns a rotation: a shape/auth 429 has nothing
        # to do with the exit, so surface it as-is and save registrations.
        try:
            body = (await resp.aread()).decode("utf-8", errors="replace")
        except Exception:
            body = ""
        low = body.lower()
        quota_429 = (
            "freeusagelimiterror" in low
            or "free_usage_limit_error" in low
            or "free usage limit reached" in low
        )
        if not quota_429:
            return resp
        # A rotation finished while this request was in flight: the 429 came
        # from the old identity, so just retry on the fresh exit without
        # clearing/rotating it again.
        if _warp_generation != gen_at_send:
            if not _warp_last_ok:
                return resp
            rotations += 1
            _log(f"[sidecar] stale 429 from {exit_addr}; retrying on fresh WARP identity ({rotations}/{_SIDECAR_429_MAX_ROTATIONS})")
            try:
                await resp.aclose()
            except Exception:
                pass
            continue
        try:
            proxy_pool.report_ratelimit(exit_addr)
            # Bun keeps the CONNECT tunnel alive and would reuse the exhausted
            # exit: drop it so the retry opens a fresh tunnel/identity.
            _zen_bridge.close_tunnels("opencode.ai:443", exit_addr)
        except Exception:
            pass
        if rotations >= _SIDECAR_429_MAX_ROTATIONS:
            _schedule_warp_rotation(exit_addr)
            return resp
        rotations += 1
        _log(f"[sidecar] 429 from {exit_addr}; rotating WARP identity and retrying ({rotations}/{_SIDECAR_429_MAX_ROTATIONS})")
        rotated = False
        try:
            rotated = await _rotate_warp_for_retry(exit_addr, retry=True)
        except Exception as exc:
            _log(f"[sidecar] WARP rotation for retry failed: {type(exc).__name__}: {exc}")
        if not rotated:
            return resp
        try:
            await resp.aclose()
        except Exception:
            pass


async def _sidecar_forward(request: Request, body: dict):
    """Relay one Zen-bound request to the Bun sidecar, streaming its answer back.

    The shared error shape (top-level ``type: error`` plus ``error.message``)
    is readable by both OpenAI and Anthropic clients. A 429 from the WARP exit
    rotates the WARP identity and retries the same request transparently; the
    caller only sees the final status. Success is reported once the stream
    completes (no exit-health bookkeeping: there is a single WARP exit).
    """
    if not ZEN_SIDECAR_URL:
        msg = "Zen models require the Bun sidecar (set ZEN_SIDECAR_URL; start.bat does)"
        _log(f"[sidecar] {request.url.path} rejected: {msg}")
        return JSONResponse(
            status_code=503,
            content={"type": "error", "error": {"type": "service_unavailable", "message": msg}},
        )
    path = request.url.path
    if request.url.query:
        path += f"?{request.url.query}"
    try:
        resp = await _sidecar_open(path, body)
    except httpx.HTTPError as exc:
        _log(f"[sidecar] {request.url.path} forward failed: {type(exc).__name__}: {exc}")
        return JSONResponse(
            status_code=502,
            content={"type": "error", "error": {"type": "upstream_error", "message": f"Zen sidecar unreachable at {ZEN_SIDECAR_URL}: {exc}"}},
        )

    # _sidecar_open may have buffered this 429 body to classify it; replay it.
    async def _relay():
        try:
            async for chunk in resp.aiter_bytes():
                yield chunk
        finally:
            await resp.aclose()

    headers = {"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"}
    for name in ("retry-after", "x-request-id"):
        value = resp.headers.get(name)
        if value:
            headers[name] = value
    return StreamingResponse(
        _relay(),
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type"),
        headers=headers,
    )


async def _sidecar_sse_blocks(payload: dict):
    """Stream the sidecar's OpenAI SSE back as `data:` blocks (Ollama shim shape)."""
    if not ZEN_SIDECAR_URL:
        yield f"data: {json.dumps({'error': {'message': 'Zen models require the Bun sidecar (set ZEN_SIDECAR_URL; start.bat does)'}})}\n\n"
        yield "data: [DONE]\n\n"
        return
    resp = None
    try:
        resp = await _sidecar_open("/v1/chat/completions", payload)
        if resp.status_code != 200:
            text = (await resp.aread()).decode("utf-8", errors="replace")
            try:
                data = json.loads(text)
            except ValueError:
                data = None
            yield f"data: {json.dumps({'error': {'message': _sidecar_error_message(data, text)}})}\n\n"
            yield "data: [DONE]\n\n"
            return
        async for line in resp.aiter_lines():
            if line.startswith("data:"):
                yield f"{line}\n\n"
    except httpx.HTTPError as exc:
        yield f"data: {json.dumps({'error': {'message': f'Zen sidecar unreachable: {exc}'}})}\n\n"
        yield "data: [DONE]\n\n"
    finally:
        if resp is not None:
            try:
                await resp.aclose()
            except Exception:
                pass


async def _sidecar_ollama_result(payload: dict, stream: bool):
    """Run an Ollama-shim request through the sidecar: (kind, payload) like _ollama_upstream."""
    if not ZEN_SIDECAR_URL:
        return ("error", (503, "Zen models require the Bun sidecar (set ZEN_SIDECAR_URL; start.bat does)"))
    if stream:
        return ("sse", _sidecar_sse_blocks(payload))
    resp = None
    try:
        resp = await _sidecar_open("/v1/chat/completions", payload)
        raw = await resp.aread()
    except httpx.HTTPError as exc:
        return ("error", (502, f"Zen sidecar unreachable: {exc}"))
    finally:
        if resp is not None:
            try:
                await resp.aclose()
            except Exception:
                pass
    text = raw.decode("utf-8", errors="replace")
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if resp.status_code >= 400 or not isinstance(data, dict) or not data.get("choices"):
        return ("error", (resp.status_code if resp.status_code >= 400 else 502, _sidecar_error_message(data, text)))
    return ("data", data)


async def chat_completions(request: Request):
    new_request_id()
    user = auth(request)
    if not user:
        return JSONResponse(status_code=401, content={"error": {"message": "Invalid API key"}})

    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": "invalid JSON body", "type": "invalid_request_error"}},
        )
    model = body.get("model")
    messages = body.get("messages")

    if not isinstance(messages, list) or not messages:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": "messages is required", "type": "invalid_request_error"}},
        )

    return await _sidecar_forward(request, {**body, "model": _normalize_model(model)})


# ── Routes: Anthropic Messages format ─────────────────────────────

async def messages(request: Request):
    new_request_id()
    user = auth(request)
    if not user:
        return JSONResponse(
            status_code=401,
            content={"type": "error", "error": {"type": "authentication_error", "message": "Invalid API key"}},
        )

    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": "invalid JSON body", "type": "invalid_request_error"}},
        )
    model = body.get("model")

    return await _sidecar_forward(request, {**body, "model": _normalize_model(model)})


# ── /v1/responses (Responses API for Codex openai_base_url) ─────────────


async def handle_responses(request: Request):
    new_request_id()
    try:
        body = await request.json()
        model = body.get("model", "")
        user = auth(request)
        if not user:
            return JSONResponse(status_code=401, content={"error": {"message": "Invalid API key"}})
        # Warm the discovered model list before alias mapping (cold-start gap).
        if not _models_cache:
            await _fetch_free_models()
        return await _sidecar_forward(request, {**body, "model": _map_model(model)})
    except Exception as e:
        import traceback as _tb
        _log(f"[responses] ERROR: {_tb.format_exc()}")
        return JSONResponse(
            status_code=500,
            content={"error": {"message": str(e), "type": "proxy_error"}},
        )


def _map_model(model: str) -> str:
    """Resolve legacy role aliases against the DISCOVERED model list only.

    No model ids are hardcoded: aliases pick from whatever the Zen API
    currently exposes, falling back to the first discovered free model.
    Blocklisted ids are excluded, so the default/fast/smart fallbacks never
    land on an always-failing model.
    """
    served = _served_models() or _models_cache
    if not served:
        return _normalize_model(model)
    m = model.lower().replace("-", "").replace("_", "")
    if m == "opencodedefault":
        return served[0]
    if m == "opencodefast":
        return next((x for x in served if "flash" in x or "lightning" in x or "mini" in x), served[0])
    if m == "opencodesmart":
        return next((x for x in served if "ultra" in x or "pro" in x or "smart" in x), served[0])
    return _normalize_model(model)


async def health(request: Request):
    denied = _require_auth(request)
    if denied is not None:
        return denied
    pool_state = None
    if PROXY_POOL_ENABLED:
        pool_state = proxy_pool.get_pool_state() if proxy_pool.ready else "loading"
    return {
        "status": "ok",
        "version": f"v{PROXY_VERSION}",
        "models": len(_models_cache),
        "models_checked_at": _models_checked_at,
        "proxy_pool": PROXY_POOL_ENABLED,
        "pool_state": pool_state,
        "pool_size": len(proxy_pool.hot) if PROXY_POOL_ENABLED else None,
        "zen_sidecar": ZEN_SIDECAR_URL or None,
        "endpoints": ["/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/models", "/api/tags", "/api/show", "/api/chat", "/api/generate"],
    }


app.add_route("/v1/models", _json(list_models), methods=["GET"])
app.add_route("/v1/chat/completions", _json(chat_completions), methods=["POST"])
app.add_route("/v1/messages", _json(messages), methods=["POST"])
app.add_route("/v1/responses", _json(handle_responses), methods=["POST"])
app.add_route("/health", _json(health), methods=["GET"])
app.add_route("/api/tags", _json(ollama_tags), methods=["GET"])
app.add_route("/api/version", _json(ollama_version), methods=["GET"])
app.add_route("/api/ps", _json(ollama_ps), methods=["GET"])
app.add_route("/api/show", _json(ollama_show), methods=["POST"])
app.add_route("/api/chat", ollama_chat, methods=["POST"])
app.add_route("/api/generate", ollama_generate, methods=["POST"])
app.add_route("/", ollama_root, methods=["GET"])


# ── Start ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"OpenCode Free Proxy v{PROXY_VERSION} on http://{HOST}:{PORT}")
    if PROXY_POOL_ENABLED:
        print("  SOCKS5 egress: ENABLED (local WARP SOCKS5 exit + bridge, rotates on 429)")
    else:
        print("  SOCKS5 egress: OFF (sidecar egresses directly)")
    print("  OpenAI:    POST /v1/chat/completions")
    print("  Anthropic: POST /v1/messages")
    print("  Ollama:    GET  /api/tags, POST /api/chat|generate")
    print("  Models:    GET  /v1/models")
    print("  Health:    GET  /health")
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
