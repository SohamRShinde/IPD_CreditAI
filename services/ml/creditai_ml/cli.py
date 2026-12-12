"""Command line entry point: ``python -m creditai_ml.cli <command>``."""

from __future__ import annotations

import argparse
import json
import sys

from . import registry
from .config import DATA_DIR, load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="creditai-ml", description="CreditAI ML pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="generate the synthetic applicant dataset")
    g.add_argument("--config")

    t = sub.add_parser("train", help="run the 8-stage training pipeline")
    t.add_argument("--config")
    t.add_argument("--run-id")
    t.add_argument("--graph", choices=["graphsage", "pca"])
    t.add_argument("--trials", type=int)
    t.add_argument("--quiet", action="store_true")

    p = sub.add_parser("promote", help="promote a run to production")
    p.add_argument("run_id")

    sub.add_parser("list", help="list registered runs")

    a = ap.parse_args(argv)
    if a.cmd == "generate":
        from .data.loader import load_or_generate  # noqa: PLC0415

        df, src = load_or_generate(load_config(a.config), DATA_DIR)
        print(f"{src}: {len(df):,} rows, default rate {df['TARGET'].mean():.4f}")
    elif a.cmd == "train":
        from .pipeline import run_pipeline  # noqa: PLC0415

        rid = run_pipeline(a.config, a.run_id, a.graph, a.trials, echo=not a.quiet)
        print(rid)
    elif a.cmd == "promote":
        registry.promote(a.run_id, by="cli")
        print(f"{a.run_id} promoted to production")
    elif a.cmd == "list":
        print(json.dumps(registry.read(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
