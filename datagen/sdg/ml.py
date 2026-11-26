"""Train and evaluate the demo regression on a feature table (needs the ``ml`` extra: scikit-learn).

Leakage guard: model inputs are every column EXCEPT the metadata columns (``participant_id``, ``session_index``,
``days``, ``duration_min``, ``label``, ``stage``) and every ``truth__*`` column. Session-level CV is grouped by
participant, so one person's sessions never appear in both train and test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .io import META_COLUMNS

EXCLUDED_META = set(META_COLUMNS)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Model inputs: drops metadata, label, stage and ``truth__*`` (the leakage trap)."""
    return [c for c in df.columns if c not in EXCLUDED_META and not c.startswith("truth__")]


def to_participant_level(df: pd.DataFrame) -> pd.DataFrame:
    """Average features and label over each participant's sessions."""
    cols = feature_columns(df)
    agg = df.groupby("participant_id", sort=True)[[*cols, "label"]].mean().reset_index()
    return agg


def assign_stages(values: np.ndarray, stages: list[tuple[str, float]]) -> np.ndarray:
    """Stage = first stage whose ``max`` is >= value (``max`` is inclusive); above the last max -> last stage."""
    maxes = np.array([m for _, m in stages])
    names = np.array([n for n, _ in stages], dtype=object)
    idx = np.searchsorted(maxes, np.asarray(values, dtype=float), side="left")
    return names[np.clip(idx, 0, len(stages) - 1)]


def _models(seed: int):
    from sklearn.dummy import DummyRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LinearRegression, RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "linear": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression()),
        "ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "baseline_mean": make_pipeline(SimpleImputer(strategy="median"), DummyRegressor(strategy="mean")),
    }


def score_band(r2: float) -> tuple[str, str]:
    """Map an R² score to ``(phrase, band_key)`` using shared thresholds for CLI and GUI.

    Thresholds: ``< 0`` (``"poor"``), ``< 0.3`` (``"weak"``), ``< 0.6`` (``"moderate"``),
    ``< 0.85`` (``"good"``), ``>= 0.85`` (``"very_high"``). Non-finite values map to ``"poor"``.
    """
    if not np.isfinite(r2) or r2 < 0:
        return "no better than guessing the average", "poor"
    if r2 < 0.3:
        return "weakly", "weak"
    if r2 < 0.6:
        return "moderately well", "moderate"
    if r2 < 0.85:
        return "well", "good"
    return "very well", "very_high"


def train_evaluate(
    df: pd.DataFrame,
    stages: list[tuple[str, float]],
    level: str = "session",
    n_splits: int = 5,
    seed: int = 0,
    top_k: int | None = 15,
) -> dict:
    """Cross-validated evaluation. Returns metrics, out-of-fold predictions, stage confusion and coefficients."""
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, mean_absolute_error, r2_score
    from sklearn.model_selection import GroupKFold, KFold

    if level not in ("session", "participant"):
        raise ValueError("level must be 'session' or 'participant'")
    data = df if level == "session" else to_participant_level(df)
    cols = feature_columns(data)
    X = data[cols].astype(float)
    keep = [c for c in cols if X[c].notna().any() and X[c].nunique(dropna=True) > 1]
    dropped = sorted(set(cols) - set(keep))
    if not keep:
        raise ValueError("no usable feature columns (all are empty or constant)")
    X = X[keep].to_numpy()
    y = data["label"].to_numpy(dtype=float)
    groups = data["participant_id"].to_numpy()
    n_units = len(np.unique(groups))
    k = min(n_splits, n_units)
    if k < 2:
        raise ValueError("need at least 2 participants for cross-validation")
    if level == "session":
        splits = list(GroupKFold(n_splits=k).split(X, y, groups))
    else:
        splits = list(KFold(n_splits=k, shuffle=True, random_state=seed).split(X, y))

    models = _models(seed)
    oof = {m: np.full(len(y), np.nan) for m in models}
    fold_metrics: dict[str, list[dict]] = {m: [] for m in models}
    for tr, te in splits:
        for name, model in _models(seed).items():
            model.fit(X[tr], y[tr])
            p = model.predict(X[te])
            oof[name][te] = p
            fold_metrics[name].append({
                "r2": r2_score(y[te], p) if len(te) > 1 else np.nan,
                "mae": mean_absolute_error(y[te], p),
                "rmse": float(np.sqrt(np.mean((y[te] - p) ** 2))),
            })

    metrics = {}
    names = [s for s, _ in stages]
    true_stage = assign_stages(y, stages)
    confusion = {}
    for name in models:
        fm = pd.DataFrame(fold_metrics[name])
        pred_stage = assign_stages(oof[name], stages)
        metrics[name] = {
            **{f"{c}_mean": float(fm[c].mean()) for c in fm},
            **{f"{c}_sd": float(fm[c].std(ddof=1)) if len(fm) > 1 else 0.0 for c in fm},
            "balanced_accuracy": float(balanced_accuracy_score(true_stage, pred_stage)),
        }
        confusion[name] = confusion_matrix(true_stage, pred_stage, labels=names).tolist()

    # standardised coefficients from a fit on all data
    coefs: dict = {}
    all_features: dict[str, list[tuple[str, float]]] = {}
    for name in ("linear", "ridge"):
        model = models[name].fit(X, y)
        c = model[-1].coef_
        order = np.argsort(-np.abs(c))
        full = [(keep[i], float(c[i])) for i in order]
        all_features[name] = full
        coefs[name] = full if top_k is None else full[:top_k]
        if name == "ridge":
            coefs["ridge_alpha"] = float(model[-1].alpha_)

    pred = pd.DataFrame({"participant_id": groups, "label": y, "stage": true_stage})
    if level == "session":
        pred.insert(1, "session_index", data["session_index"].to_numpy())
    for name in models:
        pred[f"pred_{name}"] = oof[name]
    return {
        "level": level,
        "cv": f"GroupKFold({k}) by participant_id" if level == "session" else f"KFold({k}, shuffled)",
        "n_rows": int(len(y)),
        "n_participants": int(n_units),
        "n_features": len(keep),
        "dropped_features": dropped,
        "stages": names,
        "metrics": metrics,
        "confusion": confusion,
        "coefficients": coefs,
        "all_features": all_features,
        "predictions": pred,
    }


def format_report(res: dict) -> str:
    lines = [
        headline(res),
        "",
        "Details. Rows: ridge = the main model; linear = plain regression (can overfit badly on small data);",
        "baseline_mean = always guesses the average (any useful model must beat it).",
        f"level: {res['level']}   cv: {res['cv']}   rows: {res['n_rows']}   participants: {res['n_participants']}   "
        f"features used: {res['n_features']}",
        "",
        f"{'model':<15}{'R2':>16}{'MAE':>16}{'RMSE':>16}{'bal.acc':>10}",
    ]
    for name, m in res["metrics"].items():
        lines.append(
            f"{name:<15}{m['r2_mean']:>9.3f} ±{m['r2_sd']:.3f}{m['mae_mean']:>9.3f} ±{m['mae_sd']:.3f}"
            f"{m['rmse_mean']:>9.3f} ±{m['rmse_sd']:.3f}{m['balanced_accuracy']:>10.3f}"
        )
    if res["dropped_features"]:
        lines.append(
            f"({len(res['dropped_features'])} feature(s) skipped because they never vary in this data: "
            + ", ".join(res["dropped_features"]) + ")"
        )
    lines += ["", "stage confusion (ridge; rows = true stage, columns = predicted stage):"]
    st = res["stages"]
    w = max(len(s) for s in st) + 2
    lines.append(" " * w + "".join(f"{s:>{w}}" for s in st))
    for s, row in zip(st, res["confusion"]["ridge"], strict=True):
        if sum(row) == 0:
            lines.append(f"{s:<{w}}  (no sessions in this stage)")
        else:
            lines.append(f"{s:<{w}}" + "".join(f"{v:>{w}}" for v in row))
    lines += ["", f"top standardised coefficients (ridge, alpha={res['coefficients']['ridge_alpha']:.3g}):"]
    for n, c in res["coefficients"]["ridge"]:
        lines.append(f"  {c:+8.4f}  {n}")
    return "\n".join(lines)


def headline(res: dict) -> str:
    """One plain sentence about how well the target was recovered, using the ridge model (the main model)."""
    m = res["metrics"]["ridge"]
    r2, bal = m["r2_mean"], m["balanced_accuracy"]
    n = res["n_participants"]
    if n < 10:
        return (
            f"Too little data to judge: only {n} participants. With so few, the scores below are meaningless "
            f"(R² can be hugely negative). Use at least 30, ideally 50+ (e.g. --participants 40)."
        )
    word, band = score_band(r2)
    if band == "very_high":
        word = f"{word} (on synthetic data this usually means the scenario's rules are easy to learn)"
    small = (
        f" Only {res['n_participants']} participants: results this small are unreliable; aim for 50+."
        if res["n_participants"] < 30 else ""
    )
    return (
        f"The main model (ridge regression) predicts the target {word}: R² = {r2:.2f} "
        f"(0 = no better than guessing the average, 1 = perfect). "
        f"It puts {bal:.0%} of {'sessions' if res['level'] == 'session' else 'participants'} in the right stage "
        f"(balanced accuracy; guessing would give {1 / len(res['stages']):.0%}).{small}"
    )


def plot_pred_vs_true(res: dict, stages: list[tuple[str, float]], path) -> None:
    """Scatter of out-of-fold ridge predictions against the true target, with stage cut-offs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pred = res["predictions"]
    m = res["metrics"]["ridge"]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for i, name in enumerate(res["stages"]):
        sel = pred["stage"] == name
        ax.scatter(pred.loc[sel, "label"], pred.loc[sel, "pred_ridge"], s=8, alpha=0.5, label=name, color=f"C{i}")
    lo = min(pred["label"].min(), pred["pred_ridge"].min())
    hi = max(pred["label"].max(), pred["pred_ridge"].max())
    ax.plot([lo, hi], [lo, hi], color="k", lw=1)
    for _, mx in stages[:-1]:
        ax.axvline(mx, color="grey", lw=0.6, ls="--")
        ax.axhline(mx, color="grey", lw=0.6, ls="--")
    ax.set_xlabel("true target")
    ax.set_ylabel("predicted (ridge, out of fold)")
    ax.set_title(f"{res['level']} level: R² {m['r2_mean']:.2f} ± {m['r2_sd']:.2f}, bal. acc {m['balanced_accuracy']:.2f}")
    ax.legend(title="true stage", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def train_and_save(features_path, stages, level: str = "session", folds: int = 5, plot: bool = True) -> dict:
    """Train/evaluate on a features file and write ``metrics[_participant].json`` (+ plot) next to it."""
    import json
    from pathlib import Path

    features_path = Path(features_path)
    df = pd.read_parquet(features_path) if features_path.suffix == ".parquet" else pd.read_csv(features_path)
    if df["label"].isna().all():
        raise ValueError("this feature table has no target values (column 'label' is empty), so nothing can be trained")
    df = df[df["label"].notna()]
    res = train_evaluate(df, stages, level=level, n_splits=folds)
    suffix = "" if level == "session" else "_participant"
    out_dir = features_path.parent
    metrics = {k: v for k, v in res.items() if k != "predictions"}
    metrics["headline"] = headline(res)
    (out_dir / f"metrics{suffix}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    res["written"] = [str(out_dir / f"metrics{suffix}.json")]
    if plot:
        png = out_dir / f"pred_vs_true{suffix}.png"
        plot_pred_vs_true(res, stages, png)
        res["written"].append(str(png))
    return res
