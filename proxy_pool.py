"""Minimal local SOCKS5 exit registry for the Zen sidecar egress bridge.

The only exit that works for Zen is the local Cloudflare WARP SOCKS5 tunnel
(see ``warp_egress.py``). This keeps the single active exit address and the
tiny reporting API the bridge and rotation code need; public proxy-list
scraping/verification was removed because every public exit answers 429.
"""
import asyncio
import time

from quota_probe import quota_prober


def _log(*a):
    print(f"[{time.strftime('%H:%M:%S')}] [egress] " + " ".join(str(x) for x in a), flush=True)


class ProxyPool:
    """Holds the current WARP SOCKS5 exit and reports request outcomes."""

    def __init__(self):
        self.current: dict | None = None
        self.last_address: str | None = None
        self.hot: list[dict] = []

    @property
    def ready(self) -> bool:
        return True

    def add_static_exit(self, addr: str, source: str = "warp", verified: bool = False):
        """Register the active SOCKS5 exit (e.g. the WARP wireproxy port)."""
        if not addr:
            return
        entry = {
            "address": addr,
            "protocol": "socks5",
            "source": source,
            "verified_at": time.time(),
        }
        self.current = entry
        self.last_address = addr
        self.hot = [entry]

    async def select(self, exclude: set[str] | None = None, wait: float = 0.0) -> dict | None:
        # During a WARP rotation `current` is cleared; callers on the bridge
        # wait briefly for the fresh exit instead of failing with 502.
        if not self.current and wait > 0:
            deadline = time.monotonic() + wait
            while not self.current and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
        if not self.current:
            return None
        if exclude and self.current["address"] in exclude:
            return None
        return dict(self.current)

    def report_ratelimit(self, addr: str | None = None, status: int | None = 429):
        target = addr or (self.current and self.current["address"])
        if target and self.current and self.current["address"] == target:
            _log(f"Rate-limited {target}; waiting for WARP identity rotation")
            self.current = None
            self.hot = []

    def get_pool_state(self) -> str:
        return "ready" if self.current else "waiting for exit"

    async def close(self):
        await quota_prober.close()


pool = ProxyPool()
