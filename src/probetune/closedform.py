"""Exact kill probability for the startup / liveness gate when probe latency is zero.

Probes run at t = initialDelaySeconds + k * periodSeconds. With zero latency a probe at time t
succeeds exactly when the app is up (T <= t), so the f-th consecutive failure happens at
initialDelaySeconds + (f - 1) * periodSeconds, and the container is killed iff T is larger than
that threshold. Kill probability is therefore the survival function of the startup time at the
threshold, estimated from the recorded sample and reported with a Wilson interval.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from probetune.spec import Probe, ProbeSet

Z95 = 1.959963984540054


def wilson_interval(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials."""
    if n <= 0:
        raise ValueError("n must be positive")
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lower = 0.0 if k == 0 else max(0.0, centre - half)
    upper = 1.0 if k == n else min(1.0, centre + half)
    return lower, upper


def wilson_upper(k: int, n: int, z: float = Z95) -> float:
    return wilson_interval(k, n, z)[1]


def max_kills_within(n: int, max_prob: float, z: float = Z95) -> int | None:
    """Largest k whose upper Wilson bound is <= max_prob, or None if even k = 0 exceeds it."""
    if wilson_upper(0, n, z) > max_prob:
        return None
    lo, hi = 0, n
    while lo < hi:  # upper bound is increasing in k
        mid = (lo + hi + 1) // 2
        if wilson_upper(mid, n, z) <= max_prob:
            lo = mid
        else:
            hi = mid - 1
    return lo


def kill_threshold(probe: Probe) -> int:
    """Latest startup time (seconds) that still survives the gate."""
    return probe.initial_delay + (probe.failure_threshold - 1) * probe.period


@dataclass(frozen=True)
class KillEstimate:
    threshold: int | None
    kills: int
    n: int
    prob: float
    lower: float
    upper: float


def kill_probability(startup_times: np.ndarray, probes: ProbeSet | Probe | None) -> KillEstimate:
    """Closed-form kill probability of the gate probe, with a Wilson interval on n = sample size."""
    gate = probes.gate() if isinstance(probes, ProbeSet) else probes
    n = len(startup_times)
    if gate is None:
        return KillEstimate(None, 0, n, 0.0, 0.0, wilson_upper(0, n))
    threshold = kill_threshold(gate)
    kills = int(np.count_nonzero(startup_times > threshold))
    lower, upper = wilson_interval(kills, n)
    return KillEstimate(threshold, kills, n, kills / n, lower, upper)
