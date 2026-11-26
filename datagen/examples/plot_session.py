"""Plot one session: every frame channel (observed and clean), hidden categorical blocks as bands, events.

From a saved raw session (``sdg run ... --save-raw K``):
    uv run python examples/plot_session.py --raw out/demo/raw --participant 0 --session 0 \
        --scenario scenarios/tovertafel_demo.yaml
Or simulate one on the fly:
    uv run python examples/plot_session.py --scenario scenarios/tovertafel_demo.yaml --seed 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", required=True, type=Path)
    ap.add_argument("--raw", type=Path, help="raw/ directory of a run (otherwise simulate)")
    ap.add_argument("--participant", type=int, default=0)
    ap.add_argument("--session", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--minutes", type=float, default=None, help="only plot the first N minutes")
    ap.add_argument("--out", type=Path, default=None, help="output PNG (default: session.png next to raw or cwd)")
    args = ap.parse_args()

    from sdg import Scenario, simulate_session
    from sdg.io import load_raw_session

    sc = Scenario.from_yaml(args.scenario)
    cs = sc.compiled
    if args.raw:
        frames, events = load_raw_session(args.raw, args.participant, args.session)
    else:
        s = simulate_session(sc, seed=args.seed, participant=args.participant, session=args.session)
        frames = s.raw_frames_table()
        events = {n: s.raw_events_table(n) for n in s.obs_events}
    if args.minutes:
        frames = frames[frames["t"] <= args.minutes * 60]
        events = {k: v[v["t"] <= args.minutes * 60] for k, v in events.items()}
    out = args.out or ((args.raw or Path(".")) / f"session_p{args.participant:04d}_s{args.session:02d}.png")
    plot(cs, frames, events, out)
    print(f"wrote {out}")


def _bands(ax, t, cat: pd.Series, alpha=0.35):
    codes = cat.cat.codes.to_numpy()
    cats = list(cat.cat.categories)
    change = np.flatnonzero(np.diff(codes) != 0) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(codes)]))
    for a, b in zip(starts, ends, strict=True):
        c = codes[a]
        if c >= 0:
            ax.axvspan(t[a], t[min(b, len(t) - 1)], color=f"C{c}", alpha=alpha, lw=0)
    handles = [plt_patch(f"C{i}", s) for i, s in enumerate(cats)]
    ax.legend(handles=handles, loc="upper right", fontsize=7, ncol=len(cats))


def plt_patch(color, label):
    from matplotlib.patches import Patch

    return Patch(color=color, alpha=0.5, label=label)


def plot(cs, frames: pd.DataFrame, events: dict[str, pd.DataFrame], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = frames["t"].to_numpy() / 60.0
    hidden = [c for c in frames if c.startswith("hidden__")]
    chans = [c for c in frames if c in cs.nodes and cs.nodes[c].observed]
    ev_rows = sum(max(1, len([c for c in df if c not in ("frame", "t") and not c.startswith("clean__")])) for df in events.values())
    n = len(hidden) + len(chans) + ev_rows
    fig, axes = plt.subplots(n, 1, figsize=(12, 1.6 * n + 0.5), sharex=True, squeeze=False)
    axes = axes[:, 0]
    i = 0
    for h in hidden:
        ax = axes[i]
        i += 1
        name = h[len("hidden__"):]
        if isinstance(frames[h].dtype, pd.CategoricalDtype):
            _bands(ax, t, frames[h])
            ax.set_yticks([])
        else:
            ax.plot(t, frames[h], lw=0.8, color="k")
        ax.set_ylabel(f"{name}\n(hidden)", fontsize=8)
    for c in chans:
        ax = axes[i]
        i += 1
        if isinstance(frames[c].dtype, pd.CategoricalDtype):
            _bands(ax, t, frames[c])
            clean = frames[f"clean__{c}"].cat.codes.to_numpy().astype(float)
            ax.plot(t, clean, lw=0.4, color="k", alpha=0.6, label="clean code")
            ax.set_yticks(range(len(frames[c].cat.categories)))
            ax.set_yticklabels(frames[c].cat.categories, fontsize=7)
        else:
            ax.plot(t, frames[f"clean__{c}"], lw=0.6, color="0.6", label="clean")
            ax.plot(t, frames[c], lw=0.5, color="C0", alpha=0.8, label="observed")
            ax.legend(loc="upper right", fontsize=7)
        ax.set_ylabel(c, fontsize=8)
    for name, df in events.items():
        fields = [c for c in df if c not in ("frame", "t") and not c.startswith("clean__")] or [None]
        for f in fields:
            ax = axes[i]
            i += 1
            te = df["t"].to_numpy() / 60.0
            if f is None:
                ax.vlines(te, 0, 1, lw=0.6)
                ax.set_ylabel(name, fontsize=8)
            else:
                ax.scatter(te, df[f], s=6, color="C3")
                ax.set_ylabel(f"{name}\n{f}", fontsize=8)
    axes[-1].set_xlabel("minutes")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
