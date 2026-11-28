"""Command line interface: analyze, recommend, frontier, synth."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from probetune import synth
from probetune.analysis import analyze_service, frontier_service, recommend_service
from probetune.data import ServiceData, load_service_data
from probetune.recommend import RecommendationError
from probetune.report import analysis_tables, frontier_table
from probetune.spec import ServiceSpec, SpecError, load_deployments

DEFAULT_DATA = ".tmp/data"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="probetune", description="Tune kubelet probes against recorded startup and latency."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--deployments", required=True, help="Deployment YAML (multi-document ok)")
        p.add_argument(
            "--data", default=DEFAULT_DATA, help=f"data directory (default {DEFAULT_DATA})"
        )

    analyze = sub.add_parser("analyze", help="kill probability and readiness replay, all services")
    common(analyze)
    analyze.add_argument("--draws", type=int, default=20_000)
    analyze.add_argument("--seed", type=int, default=11)

    rec = sub.add_parser("recommend", help="patched probe YAML for one service")
    rec.add_argument("service")
    common(rec)
    rec.add_argument("--max-kill-prob", type=float, default=0.005)
    rec.add_argument("--max-detect-seconds", type=float, default=30.0)

    front = sub.add_parser("frontier", help="readiness detection delay vs false-unready frontier")
    front.add_argument("service")
    common(front)

    gen = sub.add_parser("synth", help="write seeded synthetic traces")
    gen.add_argument("--seed", type=int, default=11)
    gen.add_argument("--out", default=DEFAULT_DATA)
    return parser


def _load(args: argparse.Namespace) -> list[tuple[ServiceSpec, ServiceData]]:
    specs = load_deployments(args.deployments)
    wanted = getattr(args, "service", None)
    if wanted is not None:
        specs = [s for s in specs if s.name == wanted]
        if not specs:
            raise LookupError(f"no Deployment named {wanted!r} in {args.deployments}")
    return [(s, load_service_data(Path(args.data) / s.name)) for s in specs]


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "synth":
            for path in synth.write_all(args.seed, Path(args.out)):
                print(f"wrote {path}")
            return 0
        loaded = _load(args)
        if args.command == "analyze":
            rows = [analyze_service(s, d, draws=args.draws, seed=args.seed) for s, d in loaded]
            print(analysis_tables(rows, args.draws))
        elif args.command == "recommend":
            spec, data = loaded[0]
            print(
                recommend_service(
                    spec,
                    data,
                    max_kill_prob=args.max_kill_prob,
                    max_detect_seconds=args.max_detect_seconds,
                ),
                end="",
            )
        else:
            spec, data = loaded[0]
            print(frontier_table(spec.name, frontier_service(spec, data)))
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (RecommendationError, LookupError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0
