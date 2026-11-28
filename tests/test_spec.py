import pytest

from probetune.spec import SpecError, parse_deployments

TEMPLATE = """
apiVersion: apps/v1
kind: Deployment
metadata: {{name: demo}}
spec:
  template:
    spec:
      containers:
        - name: app
{probes}
"""


def parse(probes: str):
    indented = "\n".join("          " + line for line in probes.strip().splitlines())
    return parse_deployments(TEMPLATE.format(probes=indented))[0]


def test_kubernetes_defaults_are_applied():
    spec = parse("livenessProbe:\n  httpGet: {path: /h, port: 80}")
    live = spec.probes.liveness
    assert (live.initial_delay, live.period, live.timeout) == (0, 10, 1)
    assert (live.success_threshold, live.failure_threshold) == (1, 3)
    assert live.handler == {"httpGet": {"path": "/h", "port": 80}}
    assert spec.probes.startup is None and spec.probes.readiness is None


def test_all_three_probes_are_parsed_with_explicit_values():
    spec = parse(
        "startupProbe: {periodSeconds: 5, failureThreshold: 30}\n"
        "livenessProbe: {initialDelaySeconds: 60, timeoutSeconds: 2}\n"
        "readinessProbe: {successThreshold: 2, periodSeconds: 3}"
    )
    assert spec.probes.startup.period == 5 and spec.probes.startup.failure_threshold == 30
    assert spec.probes.liveness.initial_delay == 60 and spec.probes.liveness.timeout == 2
    assert spec.probes.readiness.success_threshold == 2
    assert spec.probes.gate() is spec.probes.startup


def test_liveness_success_threshold_must_be_one_with_field_path():
    with pytest.raises(SpecError) as err:
        parse("livenessProbe: {successThreshold: 2}")
    assert err.value.path == "spec.template.spec.containers[0].livenessProbe.successThreshold"
    assert "must be 1" in err.value.message


def test_startup_success_threshold_must_be_one():
    with pytest.raises(SpecError, match="startupProbe.successThreshold"):
        parse("startupProbe: {successThreshold: 3}")


def test_readiness_may_use_success_threshold_above_one():
    assert parse("readinessProbe: {successThreshold: 3}").probes.readiness.success_threshold == 3


@pytest.mark.parametrize("field", ["periodSeconds", "timeoutSeconds", "failureThreshold"])
def test_zero_values_are_rejected(field):
    with pytest.raises(SpecError, match=f"readinessProbe.{field}"):
        parse(f"readinessProbe: {{{field}: 0}}")


def test_negative_initial_delay_and_non_integers_are_rejected():
    with pytest.raises(SpecError, match="initialDelaySeconds"):
        parse("livenessProbe: {initialDelaySeconds: -1}")
    with pytest.raises(SpecError, match="must be an integer"):
        parse("livenessProbe: {periodSeconds: '10'}")


def test_only_deployments_are_parsed(specs):
    assert sorted(specs) == ["ledger-batch", "payments-api", "quotes-svc"]
    assert specs["payments-api"].probes.liveness.initial_delay == 60
    assert specs["ledger-batch"].probes.startup.failure_threshold == 30
    assert specs["quotes-svc"].probes.readiness.failure_threshold == 1


def test_null_pod_spec_is_a_spec_error_not_an_attribute_error():
    text = "kind: Deployment\nmetadata: {name: demo}\nspec:\n  template:\n    spec: null\n"
    with pytest.raises(SpecError, match="must list at least one container"):
        parse_deployments(text)


def test_only_the_first_container_is_read_and_sidecars_are_ignored():
    text = TEMPLATE.format(probes="          readinessProbe: {periodSeconds: 5}") + (
        "        - name: sidecar\n          livenessProbe: {periodSeconds: 99}\n"
    )
    spec = parse_deployments(text)[0]
    assert spec.container == "app"
    assert spec.probes.liveness is None and spec.probes.readiness.period == 5
