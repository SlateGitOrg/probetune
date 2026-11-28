"""Per-service orchestration: analyze the current probes, recommend new ones, print a frontier."""

from __future__ import annotations

from dataclasses import dataclass

from probetune.closedform import KillEstimate, kill_probability
from probetune.data import ServiceData
from probetune.montecarlo import McResult, simulate
from probetune.readiness import ReplayResult, replay
from probetune.recommend import (
    patched_yaml,
    readiness_frontier,
    recommend_readiness,
    recommend_startup,
)
from probetune.spec import ServiceSpec


@dataclass(frozen=True)
class Analysis:
    name: str
    closed: KillEstimate
    mc: McResult
    mc_zero: McResult  # same seed, zero probe latency: the closed-form cross-check
    readiness: ReplayResult | None


def analyze_service(
    spec: ServiceSpec, data: ServiceData, *, draws: int = 20_000, seed: int = 11
) -> Analysis:
    lat = data.effective_latency()
    closed = kill_probability(data.startup_times, spec.probes)
    mc = simulate(spec.probes, data.startup_times, lat, draws=draws, seed=seed)
    mc_zero = simulate(spec.probes, data.startup_times, None, draws=draws, seed=seed)
    ready = spec.probes.readiness
    return Analysis(
        spec.name, closed, mc, mc_zero, None if ready is None else replay(ready, lat, data.outages)
    )


def _fmt_delay(result: ReplayResult) -> str:
    return ", ".join(
        "missed" if o.detect_delay is None else f"{o.detect_delay}s" for o in result.outages
    )


def recommend_service(
    spec: ServiceSpec, data: ServiceData, *, max_kill_prob: float, max_detect_seconds: float
) -> str:
    """Patched probe YAML for one service, with the evidence in leading comment lines."""
    lat = data.effective_latency()
    header = [f"probetune recommendation for {spec.name} (container {spec.container})"]
    startup = recommend_startup(data.startup_times, spec.probes, max_kill_prob)
    sp = startup.probe
    header.append(
        f"startupProbe: periodSeconds {sp.period} x failureThreshold {sp.failure_threshold} "
        f"= {(sp.failure_threshold - 1) * sp.period} s budget"
    )
    cur, new = startup.current, startup.estimate
    header.append(
        f"kill probability now {cur.prob:.4f} [{cur.lower:.4f}, {cur.upper:.4f}] -> "
        f"{new.prob:.4f} [{new.lower:.4f}, {new.upper:.4f}] (95% Wilson, n={new.n} recorded starts)"
    )
    readiness = None
    if spec.probes.readiness is not None:
        choice = recommend_readiness(spec.probes.readiness, lat, data.outages, max_detect_seconds)
        readiness = choice.result.probe
        for label, res in (("now", choice.current), ("new", choice.result)):
            header.append(
                f"readiness {label}: false-unready {res.false_unready_seconds} s, "
                f"{res.flaps} flaps, detection delay {_fmt_delay(res)}"
            )
    return patched_yaml(spec, sp, readiness, header)


def frontier_service(spec: ServiceSpec, data: ServiceData) -> list[ReplayResult]:
    if spec.probes.readiness is None:
        raise ValueError(f"{spec.name} has no readinessProbe")
    return readiness_frontier(spec.probes.readiness, data.effective_latency(), data.outages)
