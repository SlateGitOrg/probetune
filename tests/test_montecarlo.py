import math

import numpy as np
import pytest

from probetune.closedform import kill_probability
from probetune.kubelet import run_attempt
from probetune.montecarlo import run_batch, simulate
from probetune.recommend import startup_grid
from probetune.spec import Probe, ProbeSet

CONFIGS = [
    ProbeSet(liveness=Probe("liveness", 20, 5, 1, 1, 3)),
    ProbeSet(startup=Probe("startup", 0, 5, 1, 1, 8), liveness=Probe("liveness", 0, 2, 1, 1, 2)),
    ProbeSet(
        liveness=Probe("liveness", 10, 7, 2, 1, 2),
        readiness=Probe("readiness", 0, 3, 1, 3, 2),
    ),
    ProbeSet(
        startup=Probe("startup", 5, 4, 1, 1, 6),
        readiness=Probe("readiness", 2, 5, 1, 2, 1),
    ),
    ProbeSet(readiness=Probe("readiness", 0, 6, 2, 2, 3)),
    ProbeSet(startup=Probe("startup", 0, 10, 1, 1, 5)),
    ProbeSet(),
]


@pytest.mark.parametrize("probes", CONFIGS)
def test_vectorised_batch_matches_scalar_reference_draw_by_draw(probes):
    rng = np.random.default_rng(5)
    m = 300
    startup_times = rng.uniform(0, 90, m)
    table = {
        name: rng.choice(
            [0.2, 0.9, 1.5, 2.5, 5.0, np.inf], size=(2000, m), p=[0.5, 0.2, 0.1, 0.1, 0.05, 0.05]
        )
        for name in ("startup", "liveness", "readiness")
    }
    batch = run_batch(probes, startup_times, lambda name, k: table[name][k])
    for i in range(m):
        ref = run_attempt(probes, startup_times[i], lambda name, k, i=i: table[name][k][i])
        assert batch.killed[i] == ref.killed, i
        if ref.killed:
            assert batch.kill_time[i] == ref.kill_time
        elif ref.ready_time is not None:
            assert batch.ready_time[i] == ref.ready_time
        else:
            assert math.isnan(batch.ready_time[i])


@pytest.mark.parametrize("service", ["payments-api", "quotes-svc", "ledger-batch"])
def test_monte_carlo_matches_closed_form_for_current_config_and_grid(service, data, specs):
    times = data[service].startup_times
    n_draws = 20_000
    configs = [specs[service].probes.gate()] + startup_grid()
    for gate in configs:
        probes = ProbeSet(startup=gate) if gate.kind == "startup" else ProbeSet(liveness=gate)
        exact = kill_probability(times, probes).prob
        mc = simulate(probes, times, None, draws=n_draws, seed=7, max_attempts=1)
        se = math.sqrt(exact * (1 - exact) / n_draws)
        assert abs(mc.kill_prob - exact) <= 4 * se + 1e-12, (service, gate, exact, mc.kill_prob)


def test_planted_payments_service_kills_about_twelve_percent_in_simulation(data, specs):
    mc = simulate(specs["payments-api"].probes, data["payments-api"].startup_times, None, seed=3)
    assert 0.11 < mc.kill_prob < 0.13


def test_crashloop_probability_is_kill_probability_cubed(data):
    probes = ProbeSet(liveness=Probe("liveness", 60, 10, 1, 1, 3))
    times = data["payments-api"].startup_times
    p = kill_probability(times, probes).prob
    mc = simulate(probes, times, None, draws=100_000, seed=1)
    assert mc.crashloop_prob == pytest.approx(p**3, abs=4 * math.sqrt(p**3 / 100_000) + 1e-4)


def test_time_to_ready_includes_restart_backoff():
    probes = ProbeSet(
        liveness=Probe("liveness", 0, 10, 1, 1, 2), readiness=Probe("readiness", 0, 10, 1, 1, 1)
    )
    # a 15 s start is killed at the t = 10 probe every time, so the pod never becomes ready
    always = simulate(probes, np.array([15.0]), None, draws=10, seed=0, max_attempts=3)
    assert always.kill_prob == 1.0 and always.crashloop_prob == 1.0
    assert always.ttr_p50 == math.inf
    ok = simulate(probes, np.array([5.0]), None, draws=10, seed=0)
    assert ok.kill_prob == 0.0 and ok.ttr_p50 == ok.ttr_p95 == 10.0


def test_time_to_ready_sums_kills_backoffs_and_the_final_start():
    probes = ProbeSet(
        liveness=Probe("liveness", 60, 10, 1, 1, 3), readiness=Probe("readiness", 0, 10, 1, 1, 3)
    )
    # 3 of 4 recorded starts take 30 s (ready at the t = 30 probe); one takes 81 s and is killed
    # at t = 80. Pods hitting it twice wait 80 + 10, then 80 + 20, then are ready 30 s later.
    mc = simulate(probes, np.array([30.0, 30.0, 30.0, 81.0]), None, draws=20_000, seed=2)
    assert mc.kill_prob == pytest.approx(0.25, abs=0.015)
    assert mc.ttr_p50 == 30.0
    assert mc.ttr_p95 == 80 + 10 + 80 + 20 + 30


def test_same_seed_gives_identical_results(data, specs):
    args = (specs["payments-api"].probes, data["payments-api"].startup_times)
    lat = data["payments-api"].effective_latency()
    assert simulate(*args, lat, draws=2000, seed=4) == simulate(*args, lat, draws=2000, seed=4)
    assert simulate(*args, lat, draws=2000, seed=4) != simulate(*args, lat, draws=2000, seed=5)


def test_analysis_reports_zero_latency_mc_matching_the_closed_form(data, specs):
    from probetune.analysis import analyze_service

    a = analyze_service(specs["payments-api"], data["payments-api"])
    assert abs(a.mc_zero.kill_prob - a.closed.prob) <= 2 * a.mc_zero.kill_se
