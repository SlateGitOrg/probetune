"""Replay a 1 s health-latency trace and labelled outages through a readiness probe config.

The pod starts ready. A probe at second t (every `period` seconds from `initial_delay`) passes
iff the response latency at t is within timeoutSeconds. A failed probe is declared failed
timeoutSeconds after it was sent (a real outage is a hung app, not a refused connection), so the
pod turns unready timeoutSeconds after its failureThreshold-th consecutive failing probe, and
ready again at the probe time of its successThreshold-th consecutive pass.
Maximal unready intervals are "episodes". An episode that overlaps a labelled outage is a real
detection; any other episode is a false alarm. The replay works on run lengths of the probe
outcome sequence, so a config costs O(runs) rather than O(seconds).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from probetune.spec import Probe


@dataclass(frozen=True)
class OutageResult:
    start: int
    end: int
    detect_delay: int | None  # seconds from outage start to unready; None when never detected
    recovery_lag: int | None  # seconds the pod stayed unready after the outage ended


@dataclass(frozen=True)
class ReplayResult:
    probe: Probe
    false_unready_seconds: int
    flaps: int
    outages: tuple[OutageResult, ...]
    probe_count: int

    def worst_detect_delay(self) -> float:
        delays = [o.detect_delay for o in self.outages]
        return float("inf") if any(d is None for d in delays) else float(max(delays, default=0))


def _episodes(probe: Probe, latency: np.ndarray) -> list[tuple[int, int]]:
    times = np.arange(probe.initial_delay, len(latency), probe.period)
    if len(times) == 0:
        return []
    ok = latency[times] <= probe.timeout
    edges = np.flatnonzero(ok[1:] != ok[:-1]) + 1
    starts = np.concatenate(([0], edges))
    ends = np.concatenate((edges, [len(ok)]))
    episodes: list[tuple[int, int]] = []
    ready = True
    open_at = 0
    for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
        length = e - s
        if ok[s]:
            if not ready and length >= probe.success_threshold:
                end = int(times[s + probe.success_threshold - 1])
                if end > open_at:  # a probe declared failed at the instant the next one passes
                    episodes.append((open_at, end))
                ready = True
        elif ready and length >= probe.failure_threshold:
            open_at = int(times[s + probe.failure_threshold - 1]) + probe.timeout
            ready = False
    if not ready:
        episodes.append((open_at, len(latency)))
    return episodes


def replay(probe: Probe, latency: np.ndarray, outages: tuple[tuple[int, int], ...]) -> ReplayResult:
    """Replay `latency` (seconds, +inf for a hard failure) through `probe`."""
    episodes = _episodes(probe, latency)

    def overlaps(ep: tuple[int, int], span: tuple[int, int]) -> bool:
        return ep[0] < span[1] and ep[1] > span[0]

    false_eps = [ep for ep in episodes if not any(overlaps(ep, o) for o in outages)]
    results = []
    for span in outages:
        hits = [ep for ep in episodes if overlaps(ep, span)]
        if not hits:
            results.append(OutageResult(span[0], span[1], None, None))
            continue
        first = hits[0]
        results.append(
            OutageResult(
                span[0],
                span[1],
                max(first[0], span[0]) - span[0],
                max(0, max(ep[1] for ep in hits if ep[0] < span[1]) - span[1]),
            )
        )
    count = len(range(probe.initial_delay, len(latency), probe.period))
    return ReplayResult(
        probe=probe,
        false_unready_seconds=sum(e - s for s, e in false_eps),
        flaps=len(false_eps),
        outages=tuple(results),
        probe_count=count,
    )


def replay_all_phases(
    probe: Probe, latency: np.ndarray, outages: tuple[tuple[int, int], ...]
) -> ReplayResult:
    """Worst case of `replay` over every probe phase 0 .. period - 1.

    A pod can become ready at any point of the probe schedule, so a config is judged by its worst
    phase rather than by one lucky alignment with the recorded pauses.
    """
    runs = [
        replay(replace(probe, initial_delay=ph), latency, outages) for ph in range(probe.period)
    ]
    merged = []
    for i, span in enumerate(outages):
        delays = [r.outages[i].detect_delay for r in runs]
        lags = [r.outages[i].recovery_lag or 0 for r in runs]
        merged.append(
            OutageResult(
                span[0],
                span[1],
                None if any(d is None for d in delays) else max(d for d in delays if d is not None),
                max(lags),
            )
        )
    return ReplayResult(
        probe=probe,
        false_unready_seconds=max(r.false_unready_seconds for r in runs),
        flaps=max(r.flaps for r in runs),
        outages=tuple(merged),
        probe_count=runs[0].probe_count,
    )
