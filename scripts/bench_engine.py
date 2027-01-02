#!/usr/bin/env python3
"""Engine-only benchmark: N concurrent agent runs against a mocked LLM.

Measures SparkleForge's *own* overhead (RSS, CPU, event-loop lag, wall time)
without spending a single token. The LLM layer is replaced at
``MultiModelOrchestrator.execute_with_model`` / ``weighted_ensemble`` with a
deterministic fake that sleeps for a realistic latency and returns
task-type-shaped content. Everything above that seam (routing of
``execute_llm_task``, skills block, output validation, security, orchestrator
graph, session/history, job registry) runs for real.

Usage::

    ./.venv/bin/python scripts/bench_engine.py --agents 50 --json out.json
    ./.venv/bin/python scripts/bench_engine.py --agents 1,10,50 --mode sdk

Modes:
  llm  N concurrent ``execute_llm_task`` loops (fastest, isolates LLM seam).
  sdk  N concurrent ``sdk.run`` jobs (full engine path incl. history/session).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import resource
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _rss_mb() -> float:
    """Current RSS in MB from /proc (falls back to peak via getrusage)."""
    try:
        with open("/proc/self/statm") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / 1e6
    except OSError:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _cpu_s() -> float:
    t = os.times()
    return t.user + t.system


class FakeLLM:
    """Deterministic, offline stand-in for the provider seam."""

    def __init__(self, latency_ms: float, jitter_ms: float, out_tokens: int, seed: int = 7):
        self.latency = latency_ms / 1000
        self.jitter = jitter_ms / 1000
        self.out_chars = out_tokens * 4
        self.rng = random.Random(seed)
        self.calls = 0

    async def execute(self, prompt, task_type, model_name=None, system_message=None, **_):
        from src.core.llm_manager.types import ModelResult

        self.calls += 1
        delay = max(0.0, self.latency + self.rng.uniform(-self.jitter, self.jitter))
        await asyncio.sleep(delay)
        kind = getattr(task_type, "value", str(task_type))
        body = (f"[mock:{kind}] " + "lorem ipsum dolor sit amet " * 400)[: self.out_chars]
        return ModelResult(
            content=body,
            model_used="mock/fake-llm",
            execution_time=delay,
            confidence=0.9,
            cost=0.0,
            metadata={"mock": True},
        )


class NetworkGuard:
    """Hard guarantee that the benchmark never spends tokens or hits a provider.

    Any outbound (non-loopback) connect attempt is counted and refused, so a
    code path that bypasses the fake LLM seam shows up as an error instead of
    silently calling a real API.
    """

    def __init__(self):
        self.blocked = 0
        self._orig = None

    def __enter__(self):
        import socket

        self._orig = socket.socket.connect
        guard = self

        def _connect(sock, address, *a, **k):
            host = address[0] if isinstance(address, tuple) else str(address)
            if isinstance(host, str) and host not in ("127.0.0.1", "::1", "localhost") and not host.startswith("/"):
                guard.blocked += 1
                raise OSError(f"bench network guard: blocked connect to {host}")
            return guard._orig(sock, address, *a, **k)

        socket.socket.connect = _connect
        return self

    def __exit__(self, *exc):
        import socket

        socket.socket.connect = self._orig


def _install_fake(fake: FakeLLM):
    from src.core.llm_manager import entry
    from src.core.llm_manager import orchestrator as orch

    async def _cli(prompt, task_type, agent_name, system_message=None, **kw):
        return await fake.execute(prompt, task_type, agent_name, system_message, **kw)

    # Provider "sparkle_llm" (the default) routes through the CLI-agent seam.
    entry._execute_cli_agent_task = _cli

    async def _exec(self, prompt, task_type, model_name=None, system_message=None, **kw):
        return await fake.execute(prompt, task_type, model_name, system_message, **kw)

    orch.MultiModelOrchestrator.execute_with_model = _exec
    orch.MultiModelOrchestrator.weighted_ensemble = _exec


class LoopLag:
    """Samples event-loop scheduling lag (bottleneck indicator).

    The interval keeps a ~3.6 s run well above 100 samples; below that, p99 is
    just the maximum and one spike decides the verdict (#2269).
    """

    def __init__(self, interval: float = 0.005):
        self.interval = interval
        self.samples: list[float] = []
        self._task: asyncio.Task | None = None

    async def _run(self):
        while True:
            t0 = time.perf_counter()
            await asyncio.sleep(self.interval)
            self.samples.append(max(0.0, time.perf_counter() - t0 - self.interval))

    def start(self):
        self._task = asyncio.create_task(self._run())

    async def stop(self):
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    def p(self, q: float) -> float:
        if not self.samples:
            return 0.0
        s = sorted(self.samples)
        return s[min(len(s) - 1, int(len(s) * q))] * 1000


async def _agent_llm(i: int, calls: int, errors: list):
    from src.core.llm_manager.entry import execute_llm_task
    from src.core.llm_manager.types import TaskType

    kinds = [TaskType.PLANNING, TaskType.RESEARCH, TaskType.ANALYSIS, TaskType.SYNTHESIS]
    for k in range(calls):
        try:
            r = await execute_llm_task(
                f"agent {i} step {k}: summarize findings " * 20,
                kinds[k % len(kinds)],
                agent_name=f"bench-agent-{i}",
            )
            assert r.content
        except Exception as e:  # noqa: BLE001
            errors.append(f"{type(e).__name__}: {e}")


async def _agent_sdk(i: int, errors: list):
    from src import sdk

    try:
        await asyncio.wait_for(sdk.run(f"bench query {i}", session_id=f"bench-{i}"), timeout=120)
    except Exception as e:  # noqa: BLE001
        errors.append(f"{type(e).__name__}: {e}")


async def run_once(n: int, mode: str, calls: int, args, guard: NetworkGuard) -> dict:
    fake = FakeLLM(args.latency_ms, args.jitter_ms, args.out_tokens)
    _install_fake(fake)
    blocked0 = guard.blocked
    errors: list[str] = []
    lag = LoopLag()
    base_rss = _rss_mb()
    peak_rss = base_rss
    stop = asyncio.Event()

    async def sampler():
        nonlocal peak_rss
        while not stop.is_set():
            peak_rss = max(peak_rss, _rss_mb())
            await asyncio.sleep(0.05)

    lag.start()
    samp = asyncio.create_task(sampler())
    cpu0, t0 = _cpu_s(), time.perf_counter()
    if mode == "llm":
        await asyncio.gather(*[_agent_llm(i, calls, errors) for i in range(n)])
    else:
        await asyncio.gather(*[_agent_sdk(i, errors) for i in range(n)])
    wall = time.perf_counter() - t0
    cpu = _cpu_s() - cpu0
    stop.set()
    await samp
    await lag.stop()
    end_rss = _rss_mb()
    return {
        "agents": n,
        "mode": mode,
        "llm_calls": fake.calls,
        "wall_s": round(wall, 3),
        "cpu_s": round(cpu, 3),
        "cpu_pct_of_wall": round(100 * cpu / wall, 1) if wall else 0.0,
        "rss_base_mb": round(base_rss, 1),
        "rss_peak_mb": round(peak_rss, 1),
        "rss_end_mb": round(end_rss, 1),
        "rss_delta_mb": round(peak_rss - base_rss, 1),
        "rss_per_agent_mb": round((peak_rss - base_rss) / n, 2),
        "loop_lag_p50_ms": round(lag.p(0.5), 2),
        "loop_lag_p99_ms": round(lag.p(0.99), 2),
        "loop_lag_samples": len(lag.samples),
        "loop_lag_max_ms": round(max(lag.samples, default=0) * 1000, 2),
        "errors": len(errors) + (guard.blocked - blocked0),
        "network_attempts_blocked": guard.blocked - blocked0,
        "error_samples": sorted(set(errors))[:3],
        "threads": __import__("threading").active_count(),
    }


def aggregate_release_metrics(entries: list[dict]) -> dict:
    valid = [e for e in entries if e.get("strict_score") is not None]
    total_attempts = sum(e.get("total_attempts", 0) for e in valid)
    weighted_score_sum = sum((e.get("strict_score", 0.0) or 0.0) * e.get("total_attempts", 0) for e in valid)
    avg_strict_score = weighted_score_sum / total_attempts if total_attempts > 0 else 0.0
    return {
        "valid_entries": len(valid),
        "total_attempts": total_attempts,
        "avg_strict_score": avg_strict_score,
    }


async def main_async(args) -> list[dict]:
    results = []
    with NetworkGuard() as guard:
        for n in [int(x) for x in args.agents.split(",")]:
            results.append(await run_once(n, args.mode, args.calls, args, guard))
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", default="50", help="comma list, e.g. 1,10,50")
    ap.add_argument("--mode", choices=["llm", "sdk"], default="llm")
    ap.add_argument("--calls", type=int, default=10, help="LLM calls per agent (llm mode)")
    ap.add_argument("--latency-ms", type=float, default=300.0)
    ap.add_argument("--jitter-ms", type=float, default=150.0)
    ap.add_argument("--out-tokens", type=int, default=400)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    # Isolate all persistent state; never touch the user's ~/.sparkleforge.
    tmp = tempfile.mkdtemp(prefix="sf-bench-")
    os.environ["SPARKLEFORGE_HISTORY_DB"] = f"{tmp}/history.db"
    os.environ["SESSION_STORAGE_PATH"] = f"{tmp}/sessions"
    os.environ["SPARKLEFORGE_BOARD_UI_STATE"] = f"{tmp}/ui.json"
    os.environ.setdefault("OPENROUTER_API_KEY", "sk-or-bench-placeholder")

    from src.core.researcher_config import load_config_from_env

    load_config_from_env()
    results = asyncio.run(main_async(args))
    for r in results:
        print(json.dumps(r, ensure_ascii=False))
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2, ensure_ascii=False))
    return 0 if all(r["errors"] == 0 for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
