"""Recorded data for one service: cold-start durations, a 1 s health-latency trace, outages."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STARTUP_FILE = "startup_times.csv"
HEALTH_FILE = "health_latency.csv"
OUTAGE_FILE = "outages.csv"


@dataclass(frozen=True)
class ServiceData:
    startup_times: np.ndarray  # seconds, one per recorded cold start
    latency: np.ndarray  # seconds of health-check response time, one sample per second
    unresponsive: np.ndarray  # bool, True when the app hung that second (real outage)
    outages: tuple[tuple[int, int], ...]  # labelled real outages [start, end) in trace seconds

    def effective_latency(self) -> np.ndarray:
        """Latency with unresponsive seconds as +inf, so `latency <= timeout` is a probe pass."""
        return np.where(self.unresponsive, np.inf, self.latency)


def write_service_data(directory: Path, data: ServiceData) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / STARTUP_FILE).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["startup_seconds"])
        writer.writerows([[f"{v:.2f}"] for v in data.startup_times])
    with (directory / HEALTH_FILE).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["second", "latency_seconds", "unresponsive"])
        for i, (lat, bad) in enumerate(zip(data.latency, data.unresponsive, strict=True)):
            writer.writerow([i, f"{lat:.3f}", int(bad)])
    with (directory / OUTAGE_FILE).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["start_second", "end_second"])
        writer.writerows([[s, e] for s, e in data.outages])


def load_service_data(directory: Path) -> ServiceData:
    def rows(name: str) -> list[dict[str, str]]:
        path = directory / name
        if not path.exists():
            raise FileNotFoundError(f"missing {path}")
        with path.open(newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    startup = np.array([float(r["startup_seconds"]) for r in rows(STARTUP_FILE)])
    health = rows(HEALTH_FILE)
    latency = np.array([float(r["latency_seconds"]) for r in health])
    unresponsive = np.array([r["unresponsive"] == "1" for r in health], dtype=bool)
    outages = tuple((int(r["start_second"]), int(r["end_second"])) for r in rows(OUTAGE_FILE))
    if len(startup) == 0 or len(latency) == 0:
        raise ValueError(f"{directory}: startup and health traces must not be empty")
    return ServiceData(startup, latency, unresponsive, outages)
