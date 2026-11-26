"""Train the demo regression on a feature table and report grouped-CV metrics.

    uv run python examples/train_regression.py --features out/demo/features.parquet \
        --scenario scenarios/tovertafel_demo.yaml [--level participant]

Same as `sdg train out/demo`. Model inputs exclude metadata, `label`, `stage` and every `truth__*` column
(leakage guard, see sdg.ml). Session-level CV is GroupKFold(5) by participant_id. Writes pred_vs_true.png and
metrics.json next to the features.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True, type=Path)
    ap.add_argument("--scenario", required=True, type=Path)
    ap.add_argument("--level", choices=["session", "participant"], default="session")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    from sdg import Scenario
    from sdg.ml import format_report, train_and_save

    sc = Scenario.from_yaml(args.scenario)
    res = train_and_save(args.features, sc.compiled.stages, level=args.level, folds=args.folds, plot=not args.no_plot)
    print(format_report(res))
    print("\nwrote " + " and ".join(res["written"]))


if __name__ == "__main__":
    main()
