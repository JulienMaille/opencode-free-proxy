"""Model spec override tests (offline)."""
import sys

_argv = sys.argv
sys.argv = [sys.argv[0]]
import server as srv  # noqa: E402
sys.argv = _argv


def test_spec_overrides_raise_known_zen_limits():
    meta = {
        mid: {"name": mid, "limit": dict(srv._DEFAULT_LIMIT), "modalities": {}}
        for mid in srv._MODEL_SPEC_OVERRIDES
    }
    srv._apply_model_spec_overrides(meta)

    deepseek = meta["deepseek-v4.1-flash-free"]["limit"]
    assert deepseek == {
        "context": 1_048_576,
        "output": 393_216,
        "contextWindow": 1_048_576,
        "maxTokens": 393_216,
    }
    assert meta["nemotron-3-ultra-free"]["limit"]["context"] == 1_000_000
    assert meta["cat-jam-free"]["limit"]["maxTokens"] == 131_072


def test_spec_overrides_leave_unknown_models_alone():
    meta = {"mystery-free": {"limit": dict(srv._DEFAULT_LIMIT)}}
    srv._apply_model_spec_overrides(meta)
    assert meta["mystery-free"]["limit"] == srv._DEFAULT_LIMIT


