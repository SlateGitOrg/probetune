import numpy as np
import pytest

from probetune.readiness import replay, replay_all_phases
from probetune.recommend import readiness_frontier
from probetune.spec import Probe


def naive_replay(probe, latency):
    """Straight second-by-second statement of the rules, used to check the run-length version."""
    ready, fails, succ, since, episodes = True, 0, 0, 0, []
    for t in range(probe.initial_delay, len(latency), probe.period):
        if latency[t] <= probe.timeout:
            fails, succ = 0, succ + 1
            if not ready and succ >= probe.success_threshold:
                if t > since:
                    episodes.append((since, t))
                ready = True
        else:
            succ, fails = 0, fails + 1
            if ready and fails >= probe.failure_threshold:
                ready, since = False, t + probe.timeout
    if not ready:
        episodes.append((since, len(latency)))
    return episodes


def test_hand_computed_trace():
    lat = np.zeros(100)
    lat[20:23] = 3.0  # slow seconds 20..22
    lat[50:70] = np.inf  # outage [50, 70)
    probe = Probe("readiness", 0, 5, 1, 2, 2)
    res = replay(probe, lat, ((50, 70),))
    # probes at 20 fails (declared 21; 1 of 2), 25 passes -> no unready; outage: 50, 55 fail
    # -> unready at 55 + 1 = 56; passes at 70 and 75 -> ready at 75
    assert res.false_unready_seconds == 0 and res.flaps == 0
    assert res.outages[0].detect_delay == 6
    assert res.outages[0].recovery_lag == 5
    assert res.probe_count == 20


def test_false_alarm_is_counted_outside_outages():
    lat = np.zeros(60)
    lat[10:13] = 4.0
    res = replay(Probe("readiness", 0, 5, 1, 1, 1), lat, ())
    # probes at 10 fails (unready from 11), 15 passes (ready at 15)
    assert (res.flaps, res.false_unready_seconds) == (1, 4)


def test_missed_outage_is_reported_as_none():
    lat = np.zeros(100)
    lat[10:14] = np.inf
    res = replay(Probe("readiness", 0, 20, 1, 1, 3), lat, ((10, 14),))
    assert res.outages[0].detect_delay is None
    assert res.worst_detect_delay() == float("inf")


@pytest.mark.parametrize(
    "probe",
    [
        Probe("readiness", 0, 3, 1, 1, 1),
        Probe("readiness", 2, 4, 2, 2, 3),
        Probe("readiness", 1, 10, 3, 1, 2),
        Probe("readiness", 0, 7, 1, 3, 2),
    ],
)
def test_run_length_replay_matches_naive_loop(probe):
    rng = np.random.default_rng(9)
    lat = rng.choice([0.1, 1.5, 2.5, 4.0, np.inf], size=3000, p=[0.5, 0.2, 0.15, 0.1, 0.05])
    res = replay(probe, lat, ())
    assert res.false_unready_seconds == sum(e - s for s, e in naive_replay(probe, lat))
    assert res.flaps == len(naive_replay(probe, lat))


def test_quotes_current_config_flaps_on_all_nine_gc_pauses(data, specs):
    d = data["quotes-svc"]
    res = replay(specs["quotes-svc"].probes.readiness, d.effective_latency(), d.outages)
    assert res.flaps == 9
    assert res.false_unready_seconds > 0
    assert all(o.detect_delay is not None and o.detect_delay <= 10 for o in res.outages)


def test_quiet_services_have_no_false_alarms(data, specs):
    for name in ("payments-api", "ledger-batch"):
        d = data[name]
        res = replay(specs[name].probes.readiness, d.effective_latency(), d.outages)
        assert (res.flaps, res.false_unready_seconds) == (0, 0)


def test_phase_sweep_is_never_better_than_one_phase(data, specs):
    d = data["quotes-svc"]
    probe = specs["quotes-svc"].probes.readiness
    one = replay(probe, d.effective_latency(), d.outages)
    worst = replay_all_phases(probe, d.effective_latency(), d.outages)
    assert worst.false_unready_seconds >= one.false_unready_seconds
    assert worst.flaps >= one.flaps


def test_frontier_is_a_strict_tradeoff_curve(data, specs):
    d = data["quotes-svc"]
    front = readiness_frontier(
        specs["quotes-svc"].probes.readiness, d.effective_latency(), d.outages
    )
    delays = [r.worst_detect_delay() for r in front]
    false = [r.false_unready_seconds for r in front]
    assert delays == sorted(delays) and len(set(delays)) == len(delays)
    assert all(a > b for a, b in zip(false, false[1:], strict=False))
    assert false[-1] == 0 and false[0] > 0
