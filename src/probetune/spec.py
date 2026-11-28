"""Parse probes from Deployment YAML, applying Kubernetes defaults and API validation.

Only the first container of each Deployment is read; sidecar containers are ignored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, int] = {
    "initialDelaySeconds": 0,
    "periodSeconds": 10,
    "timeoutSeconds": 1,
    "successThreshold": 1,
    "failureThreshold": 3,
}
PROBE_FIELDS = (
    ("startupProbe", "startup"),
    ("livenessProbe", "liveness"),
    ("readinessProbe", "readiness"),
)
HANDLER_KEYS = ("httpGet", "tcpSocket", "exec", "grpc")


class SpecError(ValueError):
    """A Deployment field that the Kubernetes API would reject."""

    def __init__(self, deployment: str, path: str, message: str) -> None:
        super().__init__(f"{deployment}: {path}: {message}")
        self.deployment = deployment
        self.path = path
        self.message = message


@dataclass(frozen=True)
class Probe:
    """One probe with every field resolved. Times are whole seconds, as in the API."""

    kind: str = "liveness"
    initial_delay: int = 0
    period: int = 10
    timeout: int = 1
    success_threshold: int = 1
    failure_threshold: int = 3
    handler: dict[str, Any] = field(default_factory=dict, compare=False)

    def label(self) -> str:
        return (
            f"delay={self.initial_delay} period={self.period} timeout={self.timeout} "
            f"fail={self.failure_threshold} ok={self.success_threshold}"
        )


@dataclass(frozen=True)
class ProbeSet:
    startup: Probe | None = None
    liveness: Probe | None = None
    readiness: Probe | None = None

    def gate(self) -> Probe | None:
        """The probe whose failures kill a container that is still booting."""
        return self.startup or self.liveness


@dataclass(frozen=True)
class ServiceSpec:
    name: str
    namespace: str
    container: str
    probes: ProbeSet


def _parse_probe(raw: Any, kind: str, deployment: str, path: str) -> Probe:
    if not isinstance(raw, dict):
        raise SpecError(deployment, path, "must be a mapping")
    values: dict[str, int] = {}
    for key, default in DEFAULTS.items():
        value = raw.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int):
            raise SpecError(deployment, f"{path}.{key}", f"must be an integer (got {value!r})")
        values[key] = value
    if values["initialDelaySeconds"] < 0:
        raise SpecError(deployment, f"{path}.initialDelaySeconds", "must be >= 0")
    for key in ("periodSeconds", "timeoutSeconds", "successThreshold", "failureThreshold"):
        if values[key] < 1:
            raise SpecError(deployment, f"{path}.{key}", f"must be >= 1 (got {values[key]})")
    if kind in ("liveness", "startup") and values["successThreshold"] != 1:
        raise SpecError(
            deployment,
            f"{path}.successThreshold",
            f"must be 1 for a {kind} probe (got {values['successThreshold']})",
        )
    return Probe(
        kind=kind,
        initial_delay=values["initialDelaySeconds"],
        period=values["periodSeconds"],
        timeout=values["timeoutSeconds"],
        success_threshold=values["successThreshold"],
        failure_threshold=values["failureThreshold"],
        handler={k: raw[k] for k in HANDLER_KEYS if k in raw},
    )


def _parse_deployment(doc: dict[str, Any]) -> ServiceSpec:
    meta = doc.get("metadata") or {}
    name = meta.get("name")
    if not isinstance(name, str) or not name:
        raise SpecError("<unnamed>", "metadata.name", "is required")
    base = "spec.template.spec.containers"
    template = (doc.get("spec") or {}).get("template") or {}
    containers = (template.get("spec") or {}).get("containers")
    if not isinstance(containers, list) or not containers:
        raise SpecError(name, base, "must list at least one container")
    container = containers[0]
    if not isinstance(container, dict):
        raise SpecError(name, f"{base}[0]", "must be a mapping")
    parsed: dict[str, Probe | None] = {}
    for api_key, kind in PROBE_FIELDS:
        raw = container.get(api_key)
        parsed[kind] = (
            None if raw is None else _parse_probe(raw, kind, name, f"{base}[0].{api_key}")
        )
    return ServiceSpec(
        name=name,
        namespace=str(meta.get("namespace", "default")),
        container=str(container.get("name", "app")),
        probes=ProbeSet(**parsed),
    )


def parse_deployments(text: str) -> list[ServiceSpec]:
    """Parse every Deployment in a multi-document YAML string (other kinds are skipped)."""
    try:
        docs = list(yaml.safe_load_all(text))
    except yaml.YAMLError as exc:
        raise SpecError("<yaml>", "document", f"not valid YAML: {exc}") from exc
    return [
        _parse_deployment(doc)
        for doc in docs
        if isinstance(doc, dict) and doc.get("kind") == "Deployment"
    ]


def load_deployments(path: str | Path) -> list[ServiceSpec]:
    return parse_deployments(Path(path).read_text(encoding="utf-8"))
