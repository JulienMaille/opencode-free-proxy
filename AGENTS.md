# opencode-free-proxy — Agent Guide

Python proxy (OpenAI + Anthropic + Ollama formats) for the OpenCode Zen free tier. Windows working copy: `D:\Codez\opencode-free-proxy` (upstream fork `JulienMaille/opencode-free-proxy` via `JohnDoe150489`/`mmkeeper`).

## Layout

- `server.py` — main proxy (routes, `_sidecar_*` relay, `PoolEgressBridge` local HTTP CONNECT proxy in front of `proxy_pool`). Large, heavily patched file.
- `proxy_pool.py` — SOCKS5 exit pool (sources, verify + official-shape quota admission, hot buffer, rate-limit/blacklist, static/local exits via `add_static_exit`).
- `warp_egress.py` — local Cloudflare WARP egress as a SOCKS5 proxy: `wgcf` registers the WARP WireGuard identity, `wireproxy` exposes it on `127.0.0.1:25344`; `ensure()` / `rotate()` (re-register → fresh egress IP → fresh quota). Binaries live in `data/warp/` (`wgcf.exe`, `wireproxy.exe`, not committed; `data/` is gitignored).
- `quota_probe.py` — official-shape exit admission probe: starts `sidecar/quota_probe.mjs` under Bun, tunnels each probe via a one-shot `PinnedBridge` (HTTP CONNECT → SOCKS5 exit).
- `sidecar/` — vendored `12errh/zen-proxy` (MIT): `zen-proxy.mjs`, `agent-preamble.txt`, `agent-tools.json` (v2.6.4 capture), `models.json`, `scripts/capture-opencode.mjs`; our `quota_probe.mjs` (same v2.6.x shape); `NOTICE.md`. Runs under Bun on `127.0.0.1:6456` with **direct egress** (no pool bridge).
- `docs/`, `README.md` — setup + model sync notes.
- Tests: `python -m pytest -q` (offline; ~178 tests; fakes, no network). Live servers: `start.bat` (port 6446), sidecar 6456, pool bridge 6457.

## Key env toggles

| Var | Meaning |
|---|---|
| `ZEN_SIDECAR_URL` (e.g. `http://127.0.0.1:6456`) | enables sidecar delegation in `server.py`; `server.py` auto-spawns `sidecar/zen-proxy.mjs` under Bun when nothing is listening there (`PORT`/`HOST` env, `AUTO_SYNC=0`) |
| `ZEN_SIDECAR_AUTOSTART=0` | do not spawn the sidecar |
| `OPENCODE_PROXY_POOL=0` (or `--no-proxy-pool`) | disable SOCKS pool (`start.bat` = pool ON: sidecar rides pool → WARP SOCKS5 exit; `start-simple.bat` = pool off, direct) |
| `OPENCODE_WARP_SOCKS5=0` | disable the local WARP-backed SOCKS5 exit |
| `OPENCODE_WARP_SOCKS_PORT` / `OPENCODE_WARP_DIR` | wireproxy SOCKS5 port (25344) / binaries+account dir (`data/warp`) |
| `OPENCODE_PROXY_PORT_FILTER` | **off by default** (all ports); `1` restricts to 1080/4145 |
| `OPENCODE_PROXY_QUOTA_PROBE` | on by default: `_verify()` admits an exit only if the Bun official-shape chat probe returns `kind=="ok"`; `0` = transport-only |
| `OPENCODE_DEEPSEEK_QUOTA_PROBE` | legacy opt-in probe (old Python shape — invalidated by the v2 gate, leave off) |

## OpenCode Zen free-tier gate — hard-won facts (verified 2026-12-21)

The gate has moved several times. **Hungkevin's v2.2.3 wire shape got `429 FreeUsageLimitError` everywhere; it was replaced 2026-12-21 by vendored `12errh/zen-proxy` (v2.6.x shape), which returns 200 from our IP.** Verified through our own proxy: `/v1/chat/completions` (stream + non-stream, aliases), `/v1/messages`, `/v1/responses`, `/api/chat` (Ollama) all HTTP 200. Old Python Zen path (`zen_request` + `/inference/v1` + proxy pool) is untouched and still stale — sidecar mode is the working path.

Current working contract (OpenCode 2.6.x, captured from v2.6.4; verified 200 via zen-proxy and an independent Bun probe):

1. **Runtime**: Bun is mandatory. Node/curl/OpenSSL TLS ClientHellos are rejected on `/inference*` (Bun: 17 ciphers, 12 extensions, `X25519MLKEM768`, ALPN `http/1.1`; Python/OpenSSL 3.0 missing ML-KEM). Python `httpx` cannot pass transport — only via a Bun (or uTLS) tunnel.
2. **Endpoint**: `https://opencode.ai/inference/openai/v1/chat/completions` (chat/OpenAI). Old `/zen/v1` and `/inference/v1` are refused by the gate (discovery/models stays on `https://opencode.ai/inference/v1/models`).
3. **System prompt**: must contain the full OpenCode **harness preamble** (~12 KB captured in `agent-preamble.txt` from OpenCode v2.6.4). Short/generic prompts → 429.
4. **Tools**: the full **12-tool v2.6.x manifest** verbatim (`agent-tools.json`: edit, glob, grep, question, read, shell, skill, subagent, webfetch, websearch, write, execute). Bare `read`-only stubs no longer pass.
5. **Headers**: `authorization: Bearer public`, `user-agent: opencode/latest/2.6.6/cli` (format `opencode/latest/<ver>/cli`), `x-opencode-client: cli`, `x-opencode-project` 40-hex, four same-value session headers `x-opencode-session`, `x-opencode-session-id`, `x-session-affinity`, `x-session-id`, plus `b3` and `traceparent`. NEVER `x-opencode-request`. Session id: `ses_<12 hex>` where hex = `~(Date.now()*0x1000 + counter 1..15)` + 14 random base62 (random hex session is refused).
6. **Body**: `stream: true`, `stream_options: {include_usage: true}`, `max_completion_tokens` (~64 for probes, 32000 normal), model from live list (e.g. `big-pickle`, `deepseek-v4.1-flash-free`, `mimo-v2.6-flash-free`).
7. **`429 FreeUsageLimitError` is ambiguous**: it is both (a) the gate's verdict on a wrong shape/path/transport and (b) real per-egress-IP quota exhaustion. `retry-after` (~3600–4400 s observed; docs say daily reset 00:00 UTC) does not prove quota. Only a same-IP, same-minute A/B or a correct-shape 200 distinguishes them.
8. **Quota is per egress IP** (shared by everyone behind that IP; possibly per day). Fresh IPs → 200; shared public proxies mostly spent.
9. **Resolved 2026-12-21**: `sidecar/` vendors `12errh/zen-proxy` (zero-dep, auto-UA to latest OpenCode, v2.6.4 captured preamble/tools); `server.py` spawns `sidecar/zen-proxy.mjs` under Bun on 6456. `sidecar/quota_probe.mjs` uses the same v2.6.x assets.
10. **SOCKS5 pool fix (2026-12-21)**: public SOCKS5 exits are unusable for Zen — exhaustive sweep: 26,851 unique candidates checked, 2,079 SOCKS tunnels, 41 distinct exits reached the gateway, **all 41 → 429**, 0 × 200 (mostly dead/TLS-MITM). The 429 follows the exit IP (same request direct = 200; residents ISPs included). Fix: a local **WARP-backed SOCKS5 exit** (`warp_egress.py`: `wgcf` + `wireproxy` @ `127.0.0.1:25344`) registered as a static pool exit via `proxy_pool.add_static_exit(..., verified=True)`. Flow: sidecar `HTTPS_PROXY` → `PoolEgressBridge` (`127.0.0.1:6457`, HTTP CONNECT) → `proxy_pool.select()` → SOCKS5 exit → upstream (Bun TLS end-to-end). On 429: exit parked, tunnel closed, `_ensure_warp_exit_quota()` rotates WARP identity until the quota probe returns 200, exit re-added. 5 of 6 fresh WARP identities gave 200 through the SOCKS5 exit. `start.bat` = pool on; `start-simple.bat` = `--no-proxy-pool` (direct).

### Proxy findings (public lists, tested 2026-12-21)

- Pool candidate count: **5,009** with all ports allowed (4 extra sources) vs **1,242** with the old 1080/4145 filter; connect success ~12% vs ~0.4%.
- With the correct v2.6.x shape: **exhaustive sweep** of 26,851 unique candidates → 2,079 SOCKS tunnels → **41 distinct exits reached the gateway, all 429** (Retry-After ~3600–4400 s, same on 3 models), **0 × 200**; the rest died or TLS-intercepted. Public SOCKS5 lists are not a quota supply. Working SOCKS5 exit = local WARP tunnel (`warp_egress.py`, wireproxy 127.0.0.1:25344, rotated per identity on 429).
- Do not rely on the old shape for probing; always probe with v2.6.x assets.

## Sources that gave the right tips (GitHub)

| Source | What it gave |
|---|---|
| `12errh/zen-proxy` (166★, pushed 2026-12-20, MIT) | **Working reference.** `agent-preamble.txt` + `agent-tools.json` (v2.6.4 capture, 2026-12-19), `agent-capture.json`, endpoint `/inference/openai/v1`, UA auto `opencode/latest/<latest>/cli`, tracing headers, three-layer gate explanation. Ran locally under Bun → 200 in 1.7 s. |
| `x5427876/dsh-opencode-free` → `docs/protocol-notes.md` | OpenCode 2.4.2 capture (2026-11-27): endpoint, 12 tools, env block, headers, session algorithm, differential admission tests. |
| `trefeon/pi-freeflow` (169★, pushed 2026-12-21) | Bun TLS requirement; relay pool; note that the gate validates the `edit` tool's replace shape. |
| `yetone/magpie` issue #3491 | Path drift `/zen/v1` → `/inference/v1` → `/inference/openai/v1`; same-IP probes all 429; disambiguating signed-in state / UTC reset. |
| `anomalyco/opencode` issues #55816, #48988; releases | Free limit is dynamic/capacity-based, not published; latest release 2026-12-20 = v2.6.6. |
| `openbot-hub/openbot` issue #10742 | Zen counts free messages per internet address per day, resets 00:00 UTC; per-IP shared bucket. |
| `Deury08/warp-minimal`, `430L/Unlimited-Opencode`, `Brotherhood17/WarpAutoReset`, `ridhoarmand/ocproxyhop` | Cloudflare WARP (MASQUE) IPv6 egress rotation → fresh per-IP quota; rotate on 429/403. |
| `hungkevin/opencode-free-proxy` @ `77ac2c9` | Previous vendored sidecar origin (v2.2.3 snapshot, Nov 24 — now stale/removed; its `free_model.md` is still a good research log). |
| `azrinaldi/opencode-free-bridge`, `jcleng/opencode-free-provider`, `festum/zen-free`, `PravinMandal/opencode-cc`, `routatic/proxy` #137 | Historical/parallel gate observations (session encoding, auth headers, UA pitfalls). |
| `bigdata2211it-web/opencode-free-proxy` + forks (`mmkeeper`, `JohnDoe150489`, `jxhhdx`, `kairoooo-dev`) | Original upstream and lineage of this fork. |

## Refresh checklist when the gate moves again

1. `gh release list -R anomalyco/opencode --limit 3` — new CLI version?
2. Re-pull `12errh/zen-proxy` and check `agent-capture.json` / `agent-preamble.txt` / `agent-tools.json` timestamps; diff against `sidecar/` assets (size of preamble is a quick signal: v2.2.3 was 771 B, v2.6.4 is ~12 KB).
3. Run a direct Bun probe with the fresh assets (see temp helpers below) — expect 200 from our own IP.
4. Re-test one proxy exit through the pinned bridge with the fresh assets before trusting any pool verdict.

## Temp test helpers (in `%TEMP%\opencode\`, not committed; may vanish)

- `probe_v2_bun.mjs` + `v2-assets/` — standalone v2.6.x-shape probe (direct or `proxy`). Direct gave `{"status":200,"kind":"ok"}`.
- `zen-proxy-repo/` — clone of `12errh/zen-proxy` (run `bun zen-proxy.mjs` with `PORT=8787`).
- `fast_sweep_v2.py`, `probe_known_exits.py` — raw SOCKS CONNECT sweep + pinned bridge + v2 probe.
- `probe_exits_bun.mjs`, `probe_exits.py`, `fast_sweep.py`, `http_probe_bun.mjs` — older (v2.2.3-shape) harnesses; don't trust their verdicts for the current gate.
