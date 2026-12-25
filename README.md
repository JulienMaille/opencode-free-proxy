# opencode-free-proxy

Free AI models from [OpenCode](https://opencode.ai) (the Zen API free tier), exposed as standard OpenAI and Anthropic APIs. Works with any tool that speaks those formats: opencode CLI, Cursor, Claude Code, aider, [oh-my-pi](docs/omp.md), raw `curl`, etc.

## Quick start (Windows)

```bat
pip install -r requirements.txt
start.bat
```

A standalone `dist\opencode-free-proxy.exe` (~12 MB) is also provided — port 6446, no Python required. Rebuild it with `pyinstaller --onefile --exclude-module fastapi server.py` (see the full exclude list in git history).

`start.bat` sets `ZEN_SIDECAR_URL=http://127.0.0.1:6456` and runs `python server.py` (SOCKS5 egress on): Zen traffic goes to the Bun sidecar, whose upstream fetches ride a local HTTP CONNECT bridge to the local WARP-backed SOCKS5 tunnel (see below). `start-simple.bat` runs `python server.py --no-proxy-pool` (sidecar egresses directly from this machine's IP; works, but no IP rotation).

`stop.bat` kills the server on port 6446, the Zen sidecar on 6456 and the WARP SOCKS5 tunnel on 25344.

Server is at `http://localhost:6446`.

### Zen sidecar — zen-proxy (Bun)

The Zen free tier only accepts Bun's TLS handshake and the current OpenCode v2.6.x wire shape (endpoint `/inference/openai/v1`, the ~12 KB harness preamble, the full 12-tool manifest, CLI identity + `b3`/`traceparent`). Python/httpx cannot produce that, so `server.py` starts `sidecar/zen-proxy.mjs` (vendored from [12errh/zen-proxy](https://github.com/12errh/zen-proxy), MIT, captured from OpenCode v2.6.4 — see `sidecar/NOTICE.md`) under [Bun](https://bun.sh) on `127.0.0.1:6456` (log: `sidecar/sidecar.log`) and relays Zen-bound `/v1/*` and Ollama requests to it unchanged. `/v1/models` and `/health` stay on this server. zen-proxy auto-picks the current OpenCode release as its User-Agent.

Egress (WARP SOCKS5 exit): with SOCKS5 egress on, `server.py` listens on `127.0.0.1:6457` as an HTTP CONNECT bridge and starts the sidecar with `HTTPS_PROXY=http://127.0.0.1:6457`; Bun keeps doing end-to-end TLS. `warp_egress.py` provides the local SOCKS5 exit: `wgcf` registers a free Cloudflare WARP WireGuard identity and `wireproxy` exposes it on `127.0.0.1:25344` as a SOCKS5 proxy (quota-probed at startup with `sidecar/quota_probe.mjs`). A `429` from that exit clears it, drops its tunnel, and re-registers a new WARP identity until the official-shape probe returns 200. Public proxy-list scraping/verification was removed because every public exit answers `429 FreeUsageLimitError`.

Setup: install Bun (`powershell -c "irm bun.sh/install.ps1 | iex"`; looked up on PATH or `%USERPROFILE%\.bun\bin\bun.exe`; no `bun install` needed - zero dependencies), and place `wgcf.exe` ([ViRb3/wgcf](https://github.com/ViRb3/wgcf/releases)) + `wireproxy.exe` ([windtf/wireproxy](https://github.com/windtf/wireproxy/releases)) in `data\warp\` (not committed; delete `data\warp\wgcf-account.toml` to force a new WARP identity). Env: `ZEN_SIDECAR_AUTOSTART=0` to manage the sidecar yourself, `OPENCODE_WARP_SOCKS5=0` to disable the WARP SOCKS5 exit. Zen runs only through the Bun sidecar: without `ZEN_SIDECAR_URL` (or if the sidecar is unreachable) Zen requests return `503`/`502`.

## CLI arguments

```bash
python server.py                    # default: port 6446 + WARP SOCKS5 egress (start.bat)
python server.py --no-proxy-pool    # direct sidecar egress (start-simple.bat)
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--port` | `6446` | Listen port |
| `--host` | `0.0.0.0` | Listen host |
| `--proxy-pool` | on | Route sidecar traffic through the local WARP SOCKS5 exit via the egress bridge (`--no-proxy-pool` = sidecar egresses directly) |
| `--api-key` | _(none)_ | API key for client auth (see env vars) |

## Environment variables

| Variable | What |
|----------|------|
| `PORT` / `HOST` | Override listen port/host |
| `OPENCODE_PROXY_POOL` | `0`/`false` to disable the SOCKS5 egress bridge via env |
| `OPENCODE_WARP_SOCKS5` | On by default (with SOCKS5 egress): `warp_egress.py` keeps the local WARP-backed SOCKS5 exit on `127.0.0.1:25344`; `0` disables it |
| `OPENCODE_WARP_SOCKS_PORT` | Local wireproxy SOCKS5 port (default `25344`) |
| `OPENCODE_WARP_DIR` | Where `wgcf.exe`/`wireproxy.exe` and the WARP account/config live (default `data\warp`) |
| `LOCAL_KEY` / `API_KEY` | API key for client auth (all routes incl. `/health` and `/v1/models`); if unset, only loopback clients are accepted, other hosts get 401 |
| `OPENCODE_ENABLE_EXA=1` | Enables the `websearch` tool for opencode CLI (set in `start.bat`) |

## Models

The model list is fetched dynamically from the Zen API (`opencode.ai/inference/v1/models`) and enriched with context limits from `models.dev`. All Zen free models are advertised as text-only: the upstream free gateway rejects multimodal input (`400 multimodal processing is not enabled`). It refreshes every 12 hours. Typical free models:

- `space-bunny-free` (text + image, 1M context, 512K output — best specs)
- `mimo-v2.6-flash-free` / `mimo-v2.5-free` (text + image, reasoning)
- `muse-spark-1.3-contributor-free` / `muse-spark-1.2-contributor-free` (text + image, routed to `/inference/v1/responses`)
- `nemotron-3.5-lightning-free` / `nemotron-3-ultra-free` (text, reasoning)
- `big-pickle` (reasoning model, text-only)
- `fledge-alpha-free` (text, 1M context, 131K output)
- `longcat-2.5-preview-free`, `stealth/space-bunny-alpha` (auto-discovered)

> Removed from the curated set (blocked upstream, plus a persistent dead-model denylist in `data/dead-models.json` for retired `-free` ids):
> `deepseek-v4-flash-free` — listed by the Zen API but currently returns
> `Error from provider (Console): Upstream request failed: Model is unavailable.`;
> `north-mini-code-free` — opaque `400 Provider returned error` on multi-turn
> tool calls; `ling-3.0-flash-free` — no longer on the free tier upstream
> (404: "use this slug instead: inclusionai/ling-3.0-flash"); and
> `ling-3.0-flash-fin-free` — FreeTier-gated on the chat path on all exits
> (403). These four ids are filtered from discovery and every
> listing/request path, so clients never see them.

## API

### OpenAI format — `POST /v1/chat/completions`

```bash
curl http://localhost:6446/v1/chat/completions \
  -H "Authorization: Bearer YOUR_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "big-pickle",
    "messages": [{"role": "user", "content": "Hello"}],
    "stream": true
  }'
```

Streaming responses are forwarded as SSE as soon as the upstream emits them.
Use `"stream": true` for long-thinking models; the proxy allows up to 300
seconds of silence between streaming events while keeping the shorter timeout
for buffered requests.

### Anthropic format — `POST /v1/messages`

```bash
curl http://localhost:6446/v1/messages \
  -H "x-api-key: YOUR_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "big-pickle",
    "system": "You are helpful.",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 1024,
    "stream": true
  }'
```

### Ollama format — `POST /api/chat`, `POST /api/generate`

```bash
curl http://localhost:6446/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "big-pickle",
    "messages": [{"role": "user", "content": "Hello"}]
  }'
```

`GET /api/tags` mirrors `/v1/models` in Ollama's shape; `GET /api/version`,
`GET /api/ps`, `POST /api/show`, and `GET /` (`Ollama is running`) are also
served. `stream` defaults to `true` (Ollama convention) with NDJSON chunks;
pass `"stream": false` for a single JSON object. The `think` flag maps to the
muse reasoning effort (`false` disables thinking); `options.num_predict`
maps to `max_tokens`. Structured output via `format` is not translated.


### Other endpoints

| Method | Path | What |
|--------|------|------|
| `GET` | `/v1/models` | List models (includes limits + modalities) |
| `GET` | `/health` | Health + version |
| `GET` | `/api/tags` | List models (Ollama shape) |
| `POST` | `/api/chat` | Chat (Ollama shape, NDJSON stream) |
| `POST` | `/api/generate` | Single-prompt completion (Ollama shape) |

### Auth

Both `Authorization: Bearer KEY` and `x-api-key: KEY` work on all endpoints.

## How it works

```
Your tool (opencode CLI, Cursor, curl, etc.)
        │
        ▼
  opencode-free-proxy        ← translates formats, manages sessions & proxies
        │
        ▼  HTTPS
  opencode.ai/inference/v1/  ← free tier API
```

> **Sessions**: the proxy hashes the message prefix to reuse the upstream session, so multi-turn conversations stay coherent.


## Client configuration

Point any OpenAI/Anthropic-compatible tool at `http://127.0.0.1:6446/v1` (OpenAI)
or `http://127.0.0.1:6446` (Anthropic `/v1/messages`). No auth is required
unless you set an API key (see env vars above).

### opencode

Add a custom provider to `~/.config/opencode/opencode.jsonc` (or a project
`opencode.jsonc`). Use `@ai-sdk/openai-compatible` and declare modalities per
model so opencode knows which accept images — the `capabilities` key is
**not** read by opencode; use `modalities` (+ `attachment: true` for image
models):

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "model": "local-openai/big-pickle",
  "provider": {
    "local-openai": {
      "name": "Local OpenAI",
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://127.0.0.1:6446/v1" },
      "models": {
        "big-pickle": {
          "name": "Big Pickle",
          "id": "big-pickle",
          "reasoning": true,
          "modalities": { "input": ["text"], "output": ["text"] },
          "limit": { "context": 200000, "output": 32000 }
        },
        "mimo-v2.5-free": {
          "name": "Mimo v2.5",
          "id": "mimo-v2.5-free",
          "reasoning": true,
          "attachment": true,
          "modalities": { "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 200000, "output": 32000 }
        }
      }
    }
  }
}
```

Notes:

- The `id` must match the model the proxy serves (Zen free slugs like
  `big-pickle`). The picker key is `local-openai/<id>`.
- `modalities.input` with `"image"` (plus `attachment: true`) is what makes
  opencode allow image attachments; models without it are text-only and opencode
  will refuse images for them.
- Config is read **once at startup** — restart opencode after editing it.
- select the model with `/models`.

Full setup — where the model list lives, how OpenChamber stores its UI state,
and the `/v1/models` limits as source of truth — lives in
[`docs/opencode.md`](docs/opencode.md).

### oh-my-pi (omp)

Full step-by-step config (provider + models in `~/.omp/agent/models.yml`,
per-role thinking levels in `~/.omp/agent/config.yml`, verify commands) lives in
[`docs/omp.md`](docs/omp.md). In short, reference the proxy's models as:

```yaml
providers:
  opencode-local:
    baseUrl: http://127.0.0.1:6446/v1
    auth: none
    api: openai-completions
    # ... compat knobs (see docs/omp.md) ...
    models:
      - id: nemotron-3.5-lightning-free
        reasoning: true
        input: [text]
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }
        contextWindow: 1000000
        maxTokens: 128000
```

then point roles at models with a `:low`/`:high`/`:max`/`:auto` reasoning suffix:

```yaml
modelRoles:
  default: opencode-local/space-bunny-free:auto
  vision: opencode-local/space-bunny-free:auto
```


## License

MIT
