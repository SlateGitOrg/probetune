import numpy as np
import pytest

from probetune.closedform import (
    kill_probability,
    kill_threshold,
    max_kills_within,
    wilson_interval,
    wilson_upper,
)
from probetune.spec import Probe, ProbeSet


def test_threshold_for_60_10_3_is_80():
    assert kill_threshold(Probe("liveness", 60, 10, 1, 1, 3)) == 80


def test_wilson_interval_matches_hand_computation():
    lo, hi = wilson_interval(0, 1000)
    assert lo == 0.0
    assert hi == pytest.approx(0.003827, abs=2e-6)
    lo, hi = wilson_interval(120, 1000)
    assert (lo, hi) == pytest.approx((0.10130, 0.14153), abs=2e-4)


def test_one_kill_in_a_thousand_misses_a_half_percent_bound():
    assert wilson_upper(1, 1000) > 0.005 >= wilson_upper(0, 1000)
    assert max_kills_within(1000, 0.005) == 0
    assert max_kills_within(10, 0.005) is None
    assert max_kills_within(1000, 0.05) > 0


def test_kill_probability_counts_strictly_above_threshold():
    times = np.array([79.0, 80.0, 80.0, 80.5, 120.0])
    est = kill_probability(times, ProbeSet(liveness=Probe("liveness", 60, 10, 1, 1, 3)))
    assert (est.threshold, est.kills, est.n) == (80, 2, 5)
    assert est.prob == pytest.approx(0.4)
    assert est.lower < est.prob < est.upper


def test_startup_probe_is_the_gate_when_present():
    probes = ProbeSet(
        startup=Probe("startup", 0, 10, 1, 1, 30), liveness=Probe("liveness", 60, 10, 1, 1, 3)
    )
    est = kill_probability(np.array([250.0, 300.0]), probes)
    assert est.threshold == 290 and est.kills == 1


def test_no_gate_probe_never_kills():
    est = kill_probability(np.array([1.0, 2.0]), ProbeSet())
    assert est.threshold is None and est.kills == 0 and est.prob == 0.0
