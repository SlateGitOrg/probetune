from dataclasses import replace

import numpy as np
import pytest
import yaml

from probetune.analysis import recommend_service
from probetune.closedform import kill_probability, wilson_upper
from probetune.readiness import replay_all_phases
from probetune.recommend import (
    RecommendationError,
    patched_yaml,
    recommend_readiness,
    recommend_startup,
    startup_grid,
)
from probetune.spec import ProbeSet


def test_payments_current_config_kill_probability_is_planted_twelve_percent(data, specs):
    est = kill_probability(data["payments-api"].startup_times, specs["payments-api"].probes)
    assert est.threshold == 80
    assert 0.10 <= est.prob <= 0.14


def test_payments_recommendation_covers_the_largest_recorded_start(data, specs):
    times = data["payments-api"].startup_times
    choice = recommend_startup(times, specs["payments-api"].probes, 0.005)
    budget = (choice.probe.failure_threshold - 1) * choice.probe.period
    assert budget >= times.max()
    assert choice.estimate.upper <= 0.005
    assert wilson_upper(choice.estimate.kills, len(times)) <= 0.005


def test_recommended_budget_is_the_shortest_in_the_grid(data, specs):
    times = data["payments-api"].startup_times
    choice = recommend_startup(times, specs["payments-api"].probes, 0.005)
    budget = (choice.probe.failure_threshold - 1) * choice.probe.period
    shorter = [p for p in startup_grid() if (p.failure_threshold - 1) * p.period < budget]
    assert shorter and all(kill_probability(times, p).kills > 0 for p in shorter)


def test_looser_target_allows_a_shorter_budget(data, specs):
    times = data["payments-api"].startup_times
    tight = recommend_startup(times, specs["payments-api"].probes, 0.005).probe
    loose = recommend_startup(times, specs["payments-api"].probes, 0.05).probe
    assert (loose.failure_threshold - 1) * loose.period < (
        tight.failure_threshold - 1
    ) * tight.period


def test_bound_is_computed_on_recorded_sample_size_not_draws():
    times = np.linspace(5.0, 50.0, 100)  # n = 100: zero kills still leave an upper bound of 0.037
    with pytest.raises(RecommendationError, match="100 recorded starts"):
        recommend_startup(times, ProbeSet(), 0.005)


def test_quotes_recommendation_removes_false_alarms_and_detects_outages(data, specs):
    d = data["quotes-svc"]
    lat = d.effective_latency()
    choice = recommend_readiness(specs["quotes-svc"].probes.readiness, lat, d.outages, 30.0)
    assert choice.current.flaps == 9
    assert choice.result.false_unready_seconds == 0 and choice.result.flaps == 0
    assert all(o.detect_delay is not None and o.detect_delay <= 30 for o in choice.result.outages)
    worst = replay_all_phases(choice.result.probe, lat, d.outages)
    assert worst.false_unready_seconds == 0


def test_config_meeting_the_detect_limit_is_not_rejected_by_a_bound(data, specs):
    # payments-api readiness (period 10, timeout 1, fail 3): worst detect is exactly 30 s on the
    # trace although fail x period + timeout = 31; it must stay a candidate for --max-detect 30.
    d = data["payments-api"]
    cur = specs["payments-api"].probes.readiness
    lat = d.effective_latency()
    worst = replay_all_phases(cur, lat, d.outages)
    assert worst.worst_detect_delay() == 30.0 and worst.false_unready_seconds == 0
    choice = recommend_readiness(cur, lat, d.outages, 30.0)
    assert (choice.result.probe.period, choice.result.probe.failure_threshold) == (10, 3)


def test_tight_detection_budget_without_a_feasible_config_is_an_error(data, specs):
    d = data["quotes-svc"]
    with pytest.raises(RecommendationError):
        recommend_readiness(
            specs["quotes-svc"].probes.readiness, d.effective_latency(), d.outages, 0.5
        )


def test_recommendation_yaml_is_byte_identical_for_the_same_inputs(specs):
    from probetune.synth import generate

    def render():
        data = generate(11)
        return recommend_service(
            specs["payments-api"], data["payments-api"], max_kill_prob=0.005, max_detect_seconds=30
        )

    first = render()
    assert first == render()
    body = yaml.safe_load(first)["containers"][0]
    assert body["startupProbe"]["httpGet"] == {"path": "/actuator/health/liveness", "port": 8080}
    assert body["livenessProbe"]["periodSeconds"] == 10
    assert "initialDelaySeconds" not in body["livenessProbe"]  # the startupProbe now gates it
    assert "&id" not in first


def test_current_readiness_is_scored_at_its_worst_phase_like_the_recommendation(data, specs):
    d = data["quotes-svc"]
    lat = d.effective_latency()
    current = specs["quotes-svc"].probes.readiness
    choice = recommend_readiness(current, lat, d.outages, 30.0)
    assert choice.current == replay_all_phases(current, lat, d.outages)


def test_patching_readiness_for_a_service_without_one_is_an_error(specs):
    spec = specs["payments-api"]
    bare = ProbeSet(startup=spec.probes.startup, liveness=spec.probes.liveness)
    no_ready = replace(spec, probes=bare)
    with pytest.raises(ValueError, match="no readinessProbe"):
        patched_yaml(no_ready, None, spec.probes.readiness, [])
