"""Scalar reference model of the kubelet's probe workers for one container start.

Time is in whole seconds since the container started. A probe at time t succeeds iff the app is
up (startup time T <= t) and its response latency is <= timeoutSeconds. The startupProbe gates
the liveness and readiness probes; failureThreshold consecutive startup or liveness failures
kill the container. `montecarlo.run_batch` is the vectorised twin of `run_attempt`, and the test
suite checks that they agree draw by draw.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from probetune.spec import Probe, ProbeSet

HORIZON_SECONDS = 7200
BACKOFF_BASE_SECONDS = 10
BACKOFF_CAP_SECONDS = 300
BACKOFF_RESET_SECONDS = 600

Latency = Callable[[str, int], float]


def restart_delay(consecutive_kills: int) -> int:
    """CrashLoopBackOff delay after the n-th consecutive kill: 10 s doubling, capped at 300 s."""
    if consecutive_kills < 1:
        raise ValueError("consecutive_kills must be >= 1")
    return min(BACKOFF_BASE_SECONDS * 2 ** (consecutive_kills - 1), BACKOFF_CAP_SECONDS)


class BackoffTracker:
    """Tracks consecutive kills; the counter resets once a container ran healthy for 10 minutes."""

    def __init__(self) -> None:
        self.consecutive_kills = 0

    def on_kill(self, healthy_seconds: float = 0.0) -> int:
        """Record a kill after `healthy_seconds` of healthy running; return the restart delay."""
        if healthy_seconds >= BACKOFF_RESET_SECONDS:
            self.consecutive_kills = 0
        self.consecutive_kills += 1
        return restart_delay(self.consecutive_kills)


def probe_succeeds(app_up: bool, latency: float, timeout: int) -> bool:
    return app_up and latency <= timeout


def fires(probe: Probe, t: int) -> bool:
    return t >= probe.initial_delay and (t - probe.initial_delay) % probe.period == 0


@dataclass(frozen=True)
class Attempt:
    """Outcome of one container start: killed, ready, or neither before the horizon."""

    killed: bool
    kill_time: int | None
    killed_by: str | None
    gate_pass_time: int | None
    ready_time: int | None


def run_attempt(
    probes: ProbeSet,
    startup_time: float,
    latency: Latency | None = None,
    horizon: int = HORIZON_SECONDS,
) -> Attempt:
    """Run the probe workers until the container is killed or first becomes ready.

    `latency(name, k)` is the response latency of the k-th run of probe `name` in this attempt
    (zero when omitted). Without a readiness probe the container is ready when its gate passes;
    with no startup or liveness probe either, it is ready at t = 0.
    """

    def lat(name: str, k: int) -> float:
        return 0.0 if latency is None else latency(name, k)

    gate_pass: int | None = None
    fail_startup = fail_live = succ_ready = 0
    startup, live, ready = probes.startup, probes.liveness, probes.readiness
    for t in range(horizon + 1):
        if startup is not None and gate_pass is None and fires(startup, t):
            k = (t - startup.initial_delay) // startup.period
            if probe_succeeds(startup_time <= t, lat("startup", k), startup.timeout):
                gate_pass = t
            else:
                fail_startup += 1
                if fail_startup >= startup.failure_threshold:
                    return Attempt(True, t, "startup", None, None)
        if live is not None and (startup is None or gate_pass is not None) and fires(live, t):
            k = (t - live.initial_delay) // live.period
            if probe_succeeds(startup_time <= t, lat("liveness", k), live.timeout):
                fail_live = 0
                if startup is None and gate_pass is None:
                    gate_pass = t
            else:
                fail_live += 1
                if fail_live >= live.failure_threshold:
                    return Attempt(True, t, "liveness", gate_pass, None)
        ready_time: int | None = None
        if ready is not None:
            if (startup is None or gate_pass is not None) and fires(ready, t):
                k = (t - ready.initial_delay) // ready.period
                if probe_succeeds(startup_time <= t, lat("readiness", k), ready.timeout):
                    succ_ready += 1
                    if succ_ready >= ready.success_threshold:
                        ready_time = t
                else:
                    succ_ready = 0
        elif probes.gate() is None or gate_pass is not None:
            ready_time = t
        if ready_time is not None:
            return Attempt(False, None, None, gate_pass, ready_time)
    return Attempt(False, None, None, gate_pass, None)
