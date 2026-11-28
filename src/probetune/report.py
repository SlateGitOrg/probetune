"""Plain-text tables for the CLI."""

from __future__ import annotations

from collections.abc import Sequence

from probetune.analysis import Analysis
from probetune.readiness import ReplayResult


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    line = "  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True))
    rule = "  ".join("-" * w for w in widths)
    body = ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)) for r in rows]
    return "\n".join([line, rule, *body]).rstrip()


def _seconds(value: float) -> str:
    return "never" if value == float("inf") else f"{value:.0f}"


def analysis_tables(rows: Sequence[Analysis], draws: int) -> str:
    kill_rows = []
    for a in rows:
        c = a.closed
        gate = "none" if c.threshold is None else f"{c.threshold} s"
        kill_rows.append(
            [
                a.name,
                gate,
                f"{c.prob:.4f}",
                f"[{c.lower:.4f}, {c.upper:.4f}]",
                f"{a.mc_zero.kill_prob:.4f}",
                f"{a.mc.kill_prob:.4f}",
                f"{a.mc.crashloop_prob:.4f}",
                _seconds(a.mc.ttr_p50),
                _seconds(a.mc.ttr_p95),
            ]
        )
    ready_rows = []
    for a in rows:
        r = a.readiness
        if r is None:
            ready_rows.append([a.name, "no readinessProbe", "-", "-", "-"])
            continue
        p = r.probe
        delays = ", ".join(
            "missed" if o.detect_delay is None else f"{o.detect_delay}" for o in r.outages
        )
        ready_rows.append(
            [
                a.name,
                f"period {p.period} timeout {p.timeout} fail {p.failure_threshold}",
                str(r.false_unready_seconds),
                str(r.flaps),
                delays,
            ]
        )
    first = _table(
        [
            "service",
            "kill budget",
            "kill prob",
            "95% Wilson",
            f"MC zero-lat ({draws})",
            f"MC recorded-lat ({draws})",
            "CrashLoop",
            "ready p50 s",
            "ready p95 s",
        ],
        kill_rows,
    )
    second = _table(
        ["service", "readiness", "false-unready s", "flaps", "detect delay s per outage"],
        ready_rows,
    )
    return (
        "Startup / liveness gate (kill prob: closed form, MC at zero and at recorded latency)\n"
        f"{first}\n\nReadiness replay on the 6 h trace\n{second}"
    )


def frontier_table(name: str, results: Sequence[ReplayResult]) -> str:
    rows = []
    for r in results:
        p = r.probe
        rows.append(
            [
                f"{r.worst_detect_delay():.0f}",
                str(r.false_unready_seconds),
                str(r.flaps),
                str(p.period),
                str(p.timeout),
                str(p.failure_threshold),
                str(p.success_threshold),
                str(r.probe_count),
            ]
        )
    table = _table(
        ["worst detect s", "false-unready s", "flaps", "period", "timeout", "fail", "ok", "probes"],
        rows,
    )
    return f"Readiness frontier for {name} (non-dominated configs)\n{table}"
