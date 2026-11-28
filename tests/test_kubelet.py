import pytest

from probetune.kubelet import BackoffTracker, probe_succeeds, restart_delay, run_attempt
from probetune.spec import Probe, ProbeSet

LIVE_60 = ProbeSet(liveness=Probe("liveness", 60, 10, 1, 1, 3))


def test_startup_at_threshold_is_ready_not_killed():
    # probes at 60, 70, 80; the app is up at t = 80 so the third probe passes
    attempt = run_attempt(LIVE_60, 80.0)
    assert not attempt.killed
    assert attempt.gate_pass_time == 80 and attempt.ready_time == 80


def test_startup_just_past_threshold_is_killed_at_80():
    attempt = run_attempt(LIVE_60, 80.5)
    assert attempt.killed and attempt.kill_time == 80 and attempt.killed_by == "liveness"


def test_startup_probe_protects_a_250_second_start():
    with_startup = ProbeSet(startup=Probe("startup", 0, 10, 1, 1, 30), liveness=LIVE_60.liveness)
    assert run_attempt(LIVE_60, 250.0).killed
    attempt = run_attempt(with_startup, 250.0)
    assert not attempt.killed and attempt.gate_pass_time == 250


def test_startup_probe_kills_after_its_own_budget():
    probes = ProbeSet(startup=Probe("startup", 0, 10, 1, 1, 30))
    attempt = run_attempt(probes, 291.0)  # budget is 0 + 29 * 10 = 290
    assert attempt.killed and attempt.kill_time == 290 and attempt.killed_by == "startup"


def test_latency_above_timeout_counts_as_failure():
    assert not probe_succeeds(True, 1.2, 1)
    assert probe_succeeds(True, 1.0, 1)
    assert not probe_succeeds(False, 0.0, 1)
    probes = ProbeSet(liveness=Probe("liveness", 0, 10, 1, 1, 2))
    attempt = run_attempt(probes, 0.0, latency=lambda name, k: 1.2)
    assert attempt.killed and attempt.kill_time == 10


def test_restart_delays_for_seven_consecutive_kills():
    assert [restart_delay(n) for n in range(1, 8)] == [10, 20, 40, 80, 160, 300, 300]
    with pytest.raises(ValueError):
        restart_delay(0)


def test_backoff_resets_after_ten_healthy_minutes():
    tracker = BackoffTracker()
    assert [tracker.on_kill() for _ in range(3)] == [10, 20, 40]
    assert tracker.on_kill(healthy_seconds=599) == 80
    assert tracker.on_kill(healthy_seconds=600) == 10
    assert tracker.on_kill() == 20


def test_readiness_needs_success_threshold_consecutive_passes():
    probes = ProbeSet(readiness=Probe("readiness", 0, 5, 1, 3, 3))
    attempt = run_attempt(probes, 12.0)  # up from t = 15; passes at 15, 20, 25
    assert attempt.ready_time == 25
    flaky = run_attempt(probes, 0.0, latency=lambda n, k: 2.0 if k == 1 else 0.0)
    assert flaky.ready_time == 20  # k = 0 pass, k = 1 fails and resets, then 10, 15, 20


def test_startup_gates_readiness_and_liveness():
    probes = ProbeSet(
        startup=Probe("startup", 0, 10, 1, 1, 30),
        liveness=Probe("liveness", 0, 1, 1, 1, 1),
        readiness=Probe("readiness", 0, 5, 1, 1, 1),
    )
    attempt = run_attempt(probes, 100.0)
    # liveness (failureThreshold 1) never ran before the startup probe passed at t = 100
    assert not attempt.killed and attempt.gate_pass_time == 100 and attempt.ready_time == 100


def test_liveness_can_kill_after_the_gate_passes_before_ready():
    probes = ProbeSet(
        liveness=Probe("liveness", 0, 10, 1, 1, 2),
        readiness=Probe("readiness", 0, 10, 1, 1, 1),
    )
    # liveness answers slowly from its second probe on; readiness has not passed yet
    attempt = run_attempt(
        probes, 0.0, latency=lambda n, k: 0.0 if n == "readiness" and k > 5 else 5.0
    )
    assert attempt.killed and attempt.killed_by == "liveness"


def test_no_probes_means_ready_immediately():
    attempt = run_attempt(ProbeSet(), 500.0)
    assert not attempt.killed and attempt.ready_time == 0
