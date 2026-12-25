# Zen sidecar (vendored)

`zen-proxy.mjs`, `agent-preamble.txt`, `agent-tools.json`, `agent-capture.json`,
`models.json`, `package.json`, `scripts/capture-opencode.mjs` and
`LICENSE-zen-proxy` are copied verbatim from
[12errh/zen-proxy](https://github.com/12errh/zen-proxy) (MIT), commit
`31ff44c` (2026-12-20, "auto-update OpenCode v2.6.4 wire capture").

It is a zero-dependency Bun/Node proxy for the OpenCode Zen free models. Under
**Bun** it sends the current OpenCode v2.6.x wire shape (harness preamble, full
tool manifest, `/inference/openai/v1`, CLI headers, tracing) with Bun's TLS
handshake, which the Zen free-tier gate accepts (verified 200 from our IP on
2026-12-21).

`server.py` starts it with `bun zen-proxy.mjs` on `127.0.0.1:6456`
(`PORT`/`HOST` env) when `ZEN_SIDECAR_URL` is set (`start.bat` does) and relays
Zen-bound requests to it unchanged. Egress is direct.

`quota_probe.mjs` is ours: a small Bun helper used by `quota_probe.py`
(proxy-pool admission) that sends the same v2.6.x shape through a local pinned
HTTP CONNECT bridge.

The previous sidecar (hungkevin/opencode-free-proxy @ 77ac2c9, wire shape
v2.2.3) was removed: its short prompt/13 old tools/`/inference/v1` path are
rejected by the current gate with `429 FreeUsageLimitError`.
