"""Grid search: shortest safe startup budget, readiness detection vs false-alarm frontier."""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace

import numpy as np
import yaml

from probetune.closedform import KillEstimate, kill_probability, max_kills_within, wilson_upper
from probetune.readiness import ReplayResult, replay_all_phases
from probetune.spec import Probe, ProbeSet, ServiceSpec

STARTUP_PERIODS = (2, 5, 10)
STARTUP_BUDGET_STEP = 10
STARTUP_BUDGET_MAX = 1200
READINESS_PERIODS = (1, 2, 5, 10, 15, 20, 30)
READINESS_TIMEOUTS = (1, 2, 3, 5, 10)
READINESS_FAILURES = (1, 2, 3, 4, 5, 6)
READINESS_SUCCESSES = (1, 2, 3)
DEFAULT_HANDLER = {"httpGet": {"path": "/actuator/health/liveness", "port": 8080}}


class RecommendationError(ValueError):
    """No grid configuration satisfies the requested target."""


def startup_grid(max_budget: int = STARTUP_BUDGET_MAX) -> list[Probe]:
    """startupProbe candidates (initialDelay 0). Budget = (failureThreshold - 1) x period."""
    grid = []
    for budget in range(0, max_budget + 1, STARTUP_BUDGET_STEP):
        for period in STARTUP_PERIODS:
            if budget % period == 0 and (budget > 0 or period == STARTUP_PERIODS[-1]):
                grid.append(Probe("startup", 0, period, 1, 1, budget // period + 1, {}))
    return grid


@dataclass(frozen=True)
class StartupChoice:
    probe: Probe
    estimate: KillEstimate
    current: KillEstimate


def recommend_startup(
    startup_times: np.ndarray, current: ProbeSet, max_kill_prob: float
) -> StartupChoice:
    """Shortest budget whose upper Wilson bound (n = recorded starts) is <= max_kill_prob.

    Ties on budget go to the longest period (fewest probes).
    """
    n = len(startup_times)
    allowed = max_kills_within(n, max_kill_prob)
    if allowed is None:
        raise RecommendationError(
            f"{n} recorded starts cannot support a kill probability bound of {max_kill_prob}: "
            f"even zero kills leave an upper Wilson bound of {wilson_upper(0, n):.4f}"
        )
    best: Probe | None = None
    for probe in startup_grid():
        kills = int(np.count_nonzero(startup_times > _budget(probe)))
        if kills > allowed:
            continue
        if best is None or (_budget(probe), -probe.period) < (_budget(best), -best.period):
            best = probe
    if best is None:
        raise RecommendationError(
            f"no startup budget up to {STARTUP_BUDGET_MAX} s meets kill probability {max_kill_prob}"
        )
    return StartupChoice(
        best, kill_probability(startup_times, best), kill_probability(startup_times, current)
    )


def _budget(probe: Probe) -> int:
    return probe.initial_delay + (probe.failure_threshold - 1) * probe.period


def readiness_grid(current: Probe) -> list[Probe]:
    return [
        replace(current, period=p, timeout=t, failure_threshold=f, success_threshold=s)
        for p in READINESS_PERIODS
        for t in READINESS_TIMEOUTS
        if t <= p
        for f in READINESS_FAILURES
        for s in READINESS_SUCCESSES
    ]


def _cost_key(result: ReplayResult, current: Probe) -> tuple:
    """Cheapest first: fewest false-unready seconds, current config on ties, then fewest probes."""
    p = result.probe
    return (
        result.false_unready_seconds,
        0 if p == current else 1,
        -p.period,
        result.worst_detect_delay(),
        p.failure_threshold,
        p.success_threshold,
        p.timeout,
    )


def readiness_frontier(
    current: Probe, latency: np.ndarray, outages: tuple[tuple[int, int], ...]
) -> list[ReplayResult]:
    """Non-dominated configs over (worst detection delay, false-unready seconds), ascending delay,
    each the worst case over probe phases.

    Configs that miss an outage are excluded. Equal points keep the cheapest config.
    """
    results = [replay_all_phases(p, latency, outages) for p in readiness_grid(current)]
    results = [r for r in results if r.worst_detect_delay() != float("inf")]
    results.sort(
        key=lambda r: (r.worst_detect_delay(), r.false_unready_seconds, _cost_key(r, current))
    )
    frontier: list[ReplayResult] = []
    best_false = None
    for r in results:
        if best_false is None or r.false_unready_seconds < best_false:
            frontier.append(r)
            best_false = r.false_unready_seconds
    return frontier


@dataclass(frozen=True)
class ReadinessChoice:
    result: ReplayResult
    current: ReplayResult


def recommend_readiness(
    current: Probe,
    latency: np.ndarray,
    outages: tuple[tuple[int, int], ...],
    max_detect_seconds: float,
) -> ReadinessChoice:
    """Config with the fewest false-unready seconds that detects every real outage within
    `max_detect_seconds`. Replays are worst case over all probe phases. There is no analytic
    prefilter: failureThreshold x period - 1 + timeoutSeconds only bounds the delay from above, so
    a config above it can still meet the limit on the recorded outages."""
    best: ReplayResult | None = None
    for probe in readiness_grid(current):
        r = replay_all_phases(probe, latency, outages)
        if r.worst_detect_delay() > max_detect_seconds:
            continue
        if best is None or _cost_key(r, current) < _cost_key(best, current):
            best = r
    if best is None:
        raise RecommendationError(
            f"no readiness config detects every outage within {max_detect_seconds} s"
        )
    return ReadinessChoice(best, replay_all_phases(current, latency, outages))


def _probe_dict(probe: Probe, handler: dict, *, keep_delay: bool) -> dict:
    out: dict = copy.deepcopy(dict(handler or DEFAULT_HANDLER))
    if keep_delay and probe.initial_delay:
        out["initialDelaySeconds"] = probe.initial_delay
    out["periodSeconds"] = probe.period
    out["timeoutSeconds"] = probe.timeout
    out["failureThreshold"] = probe.failure_threshold
    if probe.success_threshold != 1:
        out["successThreshold"] = probe.success_threshold
    return out


def patched_yaml(
    spec: ServiceSpec, startup: Probe | None, readiness: Probe | None, header: list[str]
) -> str:
    """Container snippet with the recommended probes, preceded by `#` comment lines."""
    probes = spec.probes
    handler = (
        (probes.startup and probes.startup.handler)
        or (probes.liveness and probes.liveness.handler)
        or (probes.readiness and probes.readiness.handler)
        or {}
    )
    if readiness is not None and probes.readiness is None:
        raise ValueError(f"{spec.name} has no readinessProbe to patch")
    container: dict = {"name": spec.container}
    if startup is not None:
        container["startupProbe"] = _probe_dict(startup, handler, keep_delay=False)
    if probes.liveness is not None:
        live = probes.liveness
        if startup is not None:
            live = replace(live, initial_delay=0)
        container["livenessProbe"] = _probe_dict(live, live.handler, keep_delay=True)
    if readiness is not None:
        container["readinessProbe"] = _probe_dict(
            readiness, probes.readiness.handler, keep_delay=True
        )
    body = yaml.safe_dump({"containers": [container]}, sort_keys=False, default_flow_style=False)
    return "\n".join(f"# {line}" for line in header) + "\n" + body
