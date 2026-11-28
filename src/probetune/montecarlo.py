"""Seeded Monte Carlo of container starts: bootstrap startup times, bootstrap probe latencies.

`run_batch` advances many independent starts in lock-step, one second per tick, and implements
the same rules as `kubelet.run_attempt`. `simulate` repeats attempts with CrashLoopBackOff delays
to get kill probability, the probability of three consecutive kills and time-to-ready quantiles.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from probetune.kubelet import HORIZON_SECONDS, fires, restart_delay
from probetune.spec import Probe, ProbeSet

BatchLatency = Callable[[str, int], np.ndarray]


@dataclass(frozen=True)
class BatchResult:
    killed: np.ndarray  # bool
    kill_time: np.ndarray  # float, nan when not killed
    ready_time: np.ndarray  # float, nan when not ready


def _ok(app_up: np.ndarray, lat: np.ndarray | None, timeout: int) -> np.ndarray:
    return app_up if lat is None else app_up & (lat <= timeout)


def run_batch(
    probes: ProbeSet,
    startup_times: np.ndarray,
    latency: BatchLatency | None = None,
    horizon: int = HORIZON_SECONDS,
) -> BatchResult:
    """Vectorised `kubelet.run_attempt` over many startup times."""
    m = len(startup_times)
    startup, live, ready = probes.startup, probes.liveness, probes.readiness
    alive = np.ones(m, dtype=bool)
    gate = np.zeros(m, dtype=bool)
    is_ready = np.zeros(m, dtype=bool)
    killed = np.zeros(m, dtype=bool)
    kill_t = np.full(m, np.nan)
    ready_t = np.full(m, np.nan)
    fail_s = np.zeros(m, dtype=np.int64)
    fail_l = np.zeros(m, dtype=np.int64)
    succ_r = np.zeros(m, dtype=np.int64)

    def lat(name: str, probe: Probe, t: int) -> np.ndarray | None:
        return None if latency is None else latency(name, (t - probe.initial_delay) // probe.period)

    def kill(mask: np.ndarray, t: int) -> None:
        nonlocal alive
        killed[mask] = True
        kill_t[mask] = t
        alive = alive & ~mask

    for t in range(horizon + 1):
        if not alive.any():
            break
        up = startup_times <= t
        if startup is not None and fires(startup, t):
            live_mask = alive & ~gate
            ok = _ok(up, lat("startup", startup, t), startup.timeout)
            gate |= live_mask & ok
            fail_s = np.where(live_mask, np.where(ok, 0, fail_s + 1), fail_s)
            kill(live_mask & ~ok & (fail_s >= startup.failure_threshold), t)
        if live is not None and fires(live, t):
            counting = alive & gate if startup is not None else alive
            ok = _ok(up, lat("liveness", live, t), live.timeout)
            fail_l = np.where(counting, np.where(ok, 0, fail_l + 1), fail_l)
            if startup is None:
                gate |= counting & ok
            kill(counting & ~ok & (fail_l >= live.failure_threshold), t)
        if ready is not None:
            if fires(ready, t):
                counting = alive & gate if startup is not None else alive
                ok = _ok(up, lat("readiness", ready, t), ready.timeout)
                succ_r = np.where(counting, np.where(ok, succ_r + 1, 0), succ_r)
                new_ready = counting & ok & (succ_r >= ready.success_threshold) & ~is_ready
            else:
                new_ready = np.zeros(m, dtype=bool)
        elif probes.gate() is None:
            new_ready = alive & ~is_ready
        else:
            new_ready = alive & gate & ~is_ready
        is_ready |= new_ready
        ready_t[new_ready] = t
        alive = alive & ~new_ready
    return BatchResult(killed, kill_t, ready_t)


@dataclass(frozen=True)
class McResult:
    draws: int
    kill_prob: float
    kill_se: float
    crashloop_prob: float
    ttr_p50: float
    ttr_p95: float


def _sampler(rng: np.random.Generator, trace: np.ndarray, m: int) -> BatchLatency:
    def draw(name: str, k: int) -> np.ndarray:
        return trace[rng.integers(0, len(trace), size=m)]

    return draw


def simulate(
    probes: ProbeSet,
    startup_times: np.ndarray,
    latency_trace: np.ndarray | None = None,
    *,
    draws: int = 20_000,
    seed: int = 0,
    max_attempts: int = 12,
) -> McResult:
    """Simulate `draws` pods booting until ready, restarting through CrashLoopBackOff on a kill.

    Startup times are bootstrapped from `startup_times`; every probe response latency is
    bootstrapped from `latency_trace` (seconds, `inf` for an unresponsive second). With no trace the
    latency is zero and the first-attempt kill probability must match `closedform`.
    """
    rng = np.random.default_rng(seed)
    n = len(startup_times)
    ttr = np.zeros(draws)
    active = np.arange(draws)
    kills_first = 0
    streak3 = 0
    for attempt in range(1, max_attempts + 1):
        m = len(active)
        t_start = startup_times[rng.integers(0, n, size=m)]
        sampler = None if latency_trace is None else _sampler(rng, latency_trace, m)
        res = run_batch(probes, t_start, sampler)
        if attempt == 1:
            kills_first = int(res.killed.sum())
        done = ~res.killed & ~np.isnan(res.ready_time)
        stuck = ~res.killed & np.isnan(res.ready_time)
        ttr[active[done]] += res.ready_time[done]
        ttr[active[stuck]] = np.inf
        ttr[active[res.killed]] += res.kill_time[res.killed] + restart_delay(attempt)
        active = active[res.killed]
        if attempt == 3:
            streak3 = len(active)
        if len(active) == 0:
            break
    ttr[active] = np.inf
    p = kills_first / draws
    return McResult(
        draws=draws,
        kill_prob=p,
        kill_se=math.sqrt(p * (1 - p) / draws),
        crashloop_prob=streak3 / draws,
        ttr_p50=float(np.percentile(ttr, 50, method="higher")),
        ttr_p95=float(np.percentile(ttr, 95, method="higher")),
    )
