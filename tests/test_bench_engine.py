"""Smoke test: the engine bench runs offline against the mocked LLM seam."""

import importlib.util
import socket
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "bench_engine.py"


def _load():
    spec = importlib.util.spec_from_file_location("bench_engine", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_network_guard_blocks_outbound_and_restores():
    bench = _load()
    orig = socket.socket.connect
    with bench.NetworkGuard() as guard:
        s = socket.socket()
        with pytest.raises(OSError, match="network guard"):
            s.connect(("203.0.113.9", 443))
        s.close()
        assert guard.blocked == 1
    assert socket.socket.connect is orig


@pytest.mark.asyncio
async def test_bench_llm_mode_runs_without_network(monkeypatch):
    bench = _load()
    from src.core.researcher_config import load_config_from_env

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-bench-placeholder")
    load_config_from_env()

    class Args:
        latency_ms = 5.0
        jitter_ms = 0.0
        out_tokens = 20

    with bench.NetworkGuard() as guard:
        row = await bench.run_once(3, "llm", 2, Args, guard)

    assert row["agents"] == 3
    assert row["llm_calls"] == 6
    assert row["errors"] == 0
    assert row["network_attempts_blocked"] == 0
    assert row["rss_peak_mb"] >= row["rss_base_mb"]
