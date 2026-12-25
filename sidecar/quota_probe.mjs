// Official-shape quota probe helper (Bun) — OpenCode v2.6.x shape.
// POST /probe {"proxy": "http://127.0.0.1:<port>"} sends one shaped chat
// request through the given HTTP proxy (our local pinned bridge) and answers
// with a JSON verdict: kind = ok | quota | gate403 | other | error.
// Uses the vendored zen-proxy v2.6.4 assets (agent-preamble.txt, agent-tools.json).
import crypto from "node:crypto";
import fs from "node:fs";

const PREAMBLE = fs.readFileSync(new URL("./agent-preamble.txt", import.meta.url), "utf8");
const TOOLS = JSON.parse(fs.readFileSync(new URL("./agent-tools.json", import.meta.url), "utf8")).filter(
  (t) => t && t.type === "function" && t.function && typeof t.function.name === "string"
);
const MODEL = process.env.PROBE_MODEL || "big-pickle";
function defaultUA() {
  try {
    const cfg = JSON.parse(fs.readFileSync(new URL("./zen-proxy.json", import.meta.url), "utf8"));
    if (cfg.ua) return String(cfg.ua);
  } catch {}
  try {
    const v = JSON.parse(fs.readFileSync(new URL("./agent-capture.json", import.meta.url), "utf8")).version;
    if (v) return `opencode/latest/${v}/cli`;
  } catch {}
  return "opencode/latest/2.6.6/cli";
}
const UA = process.env.PROBE_UA || defaultUA();
const TIMEOUT_MS = Number(process.env.PROBE_TIMEOUT_MS || 20000);
const URL_V2 = "https://opencode.ai/inference/openai/v1/chat/completions";
const chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
const traceRoot = crypto.randomBytes(16).toString("hex");

function ses() {
  const n = BigInt(Date.now()) * 0x1000n + BigInt(Math.floor(Math.random() * 15) + 1);
  const v = ~n;
  const hex = Array.from({ length: 6 }, (_, i) => Number((v >> BigInt(40 - 8 * i)) & 0xffn).toString(16).padStart(2, "0")).join("");
  const rnd = crypto.getRandomValues(new Uint8Array(14));
  return "ses_" + hex + Array.from(rnd, (x) => chars[x % 62]).join("");
}

const payload = JSON.stringify({
  model: MODEL,
  messages: [
    { role: "system", content: PREAMBLE },
    { role: "user", content: "Reply with exactly: PROBE OK" },
  ],
  tools: TOOLS,
  stream: true,
  stream_options: { include_usage: true },
  max_completion_tokens: 64,
});

async function probe(proxy) {
  const s = ses();
  const span = crypto.randomBytes(8).toString("hex");
  const parent = crypto.randomBytes(8).toString("hex");
  const started = Date.now();
  try {
    const res = await fetch(URL_V2, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        accept: "*/*",
        authorization: "Bearer public",
        "user-agent": UA,
        "x-opencode-session": s,
        "x-opencode-session-id": s,
        "x-session-affinity": s,
        "x-session-id": s,
        "x-opencode-client": "cli",
        "x-opencode-project": crypto.randomBytes(20).toString("hex"),
        b3: `${traceRoot}-${span}-1-${parent}`,
        traceparent: `00-${traceRoot}-${span}-01`,
      },
      body: payload,
      ...(proxy ? { proxy } : {}),
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
    const text = await res.text();
    const ms = Date.now() - started;
    let kind = "other";
    if (res.status === 200 && text.includes("data:") && !text.includes("FreeUsageLimitError") && !text.includes('"error"')) kind = "ok";
    else if (text.includes("FreeUsageLimitError") || res.status === 429) kind = "quota";
    else if (res.status === 403 || text.includes("FreeTierError")) kind = "gate403";
    return { kind, status: res.status, retryAfter: res.headers.get("retry-after"), ms, detail: text.slice(0, 120) };
  } catch (e) {
    return { kind: "error", status: 0, ms: Date.now() - started, detail: String((e && e.message) || e).slice(0, 160) };
  }
}

const server = Bun.serve({
  hostname: "127.0.0.1",
  port: 0,
  async fetch(req) {
    const url = new URL(req.url);
    if (req.method === "POST" && url.pathname === "/probe") {
      let body;
      try {
        body = await req.json();
      } catch {
        return Response.json({ error: "bad json" }, { status: 400 });
      }
      const verdict = await probe(body && body.proxy ? String(body.proxy) : null);
      return Response.json(verdict);
    }
    if (url.pathname === "/health") return Response.json({ ok: true });
    return new Response("not found", { status: 404 });
  },
});
console.log(`READY ${server.port}`);
