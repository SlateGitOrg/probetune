"""Seeded generator for the recorded traces.

Every service gets 1,000 cold-start durations and a 6 hour, 1 s health-latency trace with
labelled real outages. Planted properties the analysis must recover:

* payments-api: lognormal startup (median 52 s) plus a slow tail of exactly 12% of starts that
  take 85 s or more, so the 60 s / 10 s / 3 liveness window (80 s budget) kills about 12%.
* quotes-svc: fast start, 9 GC pauses of 2-6 s and 2 real outages of 45 s. Each pause is placed
  so that it covers one tick of the shipped 10 s readiness schedule, which makes the shipped
  `failureThreshold: 1` flap on every pause.
* ledger-batch: a well-configured control with a generous startupProbe and no GC pauses.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from probetune.data import ServiceData, write_service_data

STARTS = 1000
TRACE_SECONDS = 6 * 3600
BASE_LATENCY_MEDIAN = 0.03
BASE_LATENCY_SIGMA = 0.5
BASE_LATENCY_CAP = 0.4
PAUSE_GRID_SECONDS = 10  # the shipped readiness period the pauses are aligned to


@dataclass(frozen=True)
class Profile:
    name: str
    startup_median: float
    startup_sigma: float
    tail_fraction: float = 0.0
    tail_floor: float = 85.0
    tail_median: float = 35.0
    tail_sigma: float = 0.6
    pauses: int = 0
    outage_seconds: int = 60
    outage_windows: tuple[tuple[int, int], ...] = ((2000, 5000), (12000, 15000))


PROFILES: tuple[Profile, ...] = (
    Profile("payments-api", 52.0, 0.12, tail_fraction=0.12, outage_seconds=60),
    Profile("quotes-svc", 9.0, 0.25, pauses=9, outage_seconds=45),
    Profile("ledger-batch", 38.0, 0.18, outage_seconds=90, outage_windows=((8000, 12000),)),
)


def _startup_times(profile: Profile, rng: np.random.Generator) -> np.ndarray:
    tail_n = round(STARTS * profile.tail_fraction)
    main = rng.lognormal(np.log(profile.startup_median), profile.startup_sigma, STARTS - tail_n)
    tail = profile.tail_floor + rng.lognormal(
        np.log(profile.tail_median), profile.tail_sigma, tail_n
    )
    times = np.concatenate([main, tail])
    rng.shuffle(times)
    return np.round(times, 2)


def _outages(profile: Profile, rng: np.random.Generator) -> tuple[tuple[int, int], ...]:
    spans = []
    for lo, hi in profile.outage_windows:
        start = int(rng.integers(lo, hi))
        spans.append((start, start + profile.outage_seconds))
    return tuple(spans)


def _pause_starts(
    profile: Profile, outages: tuple[tuple[int, int], ...], rng: np.random.Generator
) -> list[tuple[int, int]]:
    """(start second, duration) of each GC pause, one per equal window of the trace."""
    width = (TRACE_SECONDS - 1200) // max(profile.pauses, 1)
    pauses: list[tuple[int, int]] = []
    for i in range(profile.pauses):
        lo = 600 + i * width
        while True:
            tick = int(rng.integers(lo // PAUSE_GRID_SECONDS, (lo + width) // PAUSE_GRID_SECONDS))
            duration = int(rng.integers(2, 7))
            # a pause of d seconds leaves d - 1 failing seconds starting at `start`
            start = tick * PAUSE_GRID_SECONDS - int(rng.integers(0, duration - 1))
            if all(start + 120 < s or start > e + 120 for s, e in outages):
                pauses.append((start, duration))
                break
    return pauses


def _health_trace(profile: Profile, rng: np.random.Generator) -> ServiceData:
    base = rng.lognormal(np.log(BASE_LATENCY_MEDIAN), BASE_LATENCY_SIGMA, TRACE_SECONDS)
    latency = np.minimum(base, BASE_LATENCY_CAP)
    outages = _outages(profile, rng)
    for start, duration in _pause_starts(profile, outages, rng):
        for i in range(duration):  # requests arriving mid-second wait out the rest of the pause
            latency[start + i] = duration - i - 0.5 + base[start + i]
    unresponsive = np.zeros(TRACE_SECONDS, dtype=bool)
    for start, end in outages:
        unresponsive[start:end] = True
        latency[start:end] = 0.0
    startup = _startup_times(profile, rng)
    return ServiceData(startup, np.round(latency, 3), unresponsive, outages)


def generate(seed: int = 11) -> dict[str, ServiceData]:
    """Generate every service's recorded data from one seed."""
    out: dict[str, ServiceData] = {}
    for index, profile in enumerate(PROFILES):
        rng = np.random.default_rng([seed, index])
        out[profile.name] = _health_trace(profile, rng)
    return out


def write_all(seed: int, directory: Path) -> list[Path]:
    paths = []
    for name, data in generate(seed).items():
        write_service_data(directory / name, data)
        paths.append(directory / name)
    return paths
