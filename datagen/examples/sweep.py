"""Noise / effect sweep: how much signal survives?

    uv run python examples/sweep.py --scenario scenarios/tovertafel_demo.yaml --out out/sweep

Grid over noise x effect (and optionally individual) with a smaller population; trains the grouped-CV
regression at each point; writes sweep.csv and a heatmap of R² and stage balanced accuracy.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("out/sweep"))
    ap.add_argument("--noise", type=_floats, default=[0.5, 1, 2, 4])
    ap.add_argument("--effect", type=_floats, default=[0.5, 1, 1.5])
    ap.add_argument("--individual", type=_floats, default=[1.0])
    ap.add_argument("--participants", type=int, default=120)
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()

    from sdg import Scenario, simulate
    from sdg.ml import train_evaluate

    base = Scenario.from_yaml(args.scenario)
    rows = []
    for ind in args.individual:
        for eff in args.effect:
            for noi in args.noise:
                prm = {k: v for k, v in {"noise": noi, "effect": eff, "individual": ind}.items() if k in base.params}
                sc = base.with_params(**prm)
                df = simulate(sc, args.participants, args.sessions, seed=args.seed, jobs=args.jobs)
                res = train_evaluate(df, sc.compiled.stages)
                m = res["metrics"]["ridge"]
                rows.append({"noise": noi, "effect": eff, "individual": ind, "r2": m["r2_mean"], "r2_sd": m["r2_sd"],
                             "balanced_accuracy": m["balanced_accuracy"], "mae": m["mae_mean"]})
                print(f"individual={ind:<4} effect={eff:<4} noise={noi:<4} R²={m['r2_mean']:.3f}  bal.acc={m['balanced_accuracy']:.3f}", flush=True)
    table = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "sweep.csv", index=False)
    heatmap(table, args.out / "sweep.png")
    print(f"\nwrote {args.out / 'sweep.csv'} and sweep.png\n")
    print("R² (rows: individual, effect; columns: noise)")
    print(table.pivot_table(index=["individual", "effect"], columns="noise", values="r2").round(3).to_string())


def heatmap(table: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    levels = sorted(table["individual"].unique())
    fig, axes = plt.subplots(len(levels), 2, figsize=(10, 3.8 * len(levels)), squeeze=False)
    cells = []
    for row, ind in enumerate(levels):
        t = table[table["individual"] == ind]
        cells += [(axes[row, 0], t, "r2", f"R² (grouped CV), individual = {ind:g}"),
                  (axes[row, 1], t, "balanced_accuracy", f"stage balanced accuracy, individual = {ind:g}")]
    for ax, t, col, title in cells:
        pv = t.pivot_table(index="effect", columns="noise", values=col)
        im = ax.imshow(pv.values, cmap="viridis", vmin=0, vmax=1, origin="lower", aspect="auto")
        ax.set_xticks(range(len(pv.columns)), [f"{x:g}" for x in pv.columns])
        ax.set_yticks(range(len(pv.index)), [f"{x:g}" for x in pv.index])
        ax.set_xlabel("noise")
        ax.set_ylabel("effect")
        ax.set_title(title)
        for (r, c), v in pd.DataFrame(pv.values).stack().items():
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", color="w" if v < 0.6 else "k", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
