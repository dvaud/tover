"""Participants x sessions runner: deterministic seeds, joblib parallelism, outputs and manifest.

Workers receive the raw scenario dict (picklable), compile it once per process, simulate a chunk of participants,
extract features and return only the small feature rows. Raw arrays are discarded unless ``save_raw`` asks for them.
"""

from __future__ import annotations

import math
import os
import platform
import time
from collections import Counter
from collections.abc import Callable
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from . import dists
from .io import META_COLUMNS, clear_raw_sessions, write_json, write_raw_session, write_table
from .session import draw_participant, participant_seed, run_session, session_seed
from .spec import Scenario

_CACHE: dict[str, Scenario] = {}

ProgressFn = Callable[[int, int], None]


def _compiled(raw: dict, spec_hash: str):
    sc = _CACHE.get(spec_hash)
    if sc is None:
        sc = Scenario.from_dict(raw)
        _CACHE.clear()
        _CACHE[spec_hash] = sc
    return sc.compiled


def _truth_value(cs, name, v):
    node = cs.nodes[name]
    return node.states[int(v)] if node.categorical else float(v)


def _run_chunk(raw, spec_hash, p_ids, n_sessions, seed, raw_dir, save_raw):
    """Worker entry point (top-level so it pickles on Windows/macOS spawn)."""
    cs = _compiled(raw, spec_hash)
    dists.WARNINGS.clear()
    rows, prows = [], []
    for p in p_ids:
        pvals = draw_participant(cs, participant_seed(seed, p))
        prow = {"participant_id": p}
        for n in cs.order["participant"]:
            if not cs.nodes[n].observed:
                prow[n] = _truth_value(cs, n, pvals[n])
        prows.append(prow)
        for s in range(n_sessions):
            res = run_session(cs, pvals, p, s, session_seed(seed, p, s))
            row = {
                "participant_id": p,
                "session_index": s,
                "days": res.days,
                "duration_min": res.duration_min,
                "label": res.label,
                "stage": res.stage,
            }
            for n in cs.truth_blocks:
                v = pvals.get(n, res.session_values.get(n))
                row[f"truth__{n}"] = _truth_value(cs, n, v)
            row.update(res.features)
            rows.append(row)
            if raw_dir is not None and p * n_sessions + s < save_raw:
                write_raw_session(res, Path(raw_dir))
    return rows, prows, dict(dists.WARNINGS)


def resolve_jobs(jobs: int) -> int:
    """``jobs < 0`` means ``cpu_count + jobs`` (so the default -1 leaves one core free); 0 means 1."""
    n = os.cpu_count() or 1
    if not jobs:
        return 1
    return max(1, n + jobs) if jobs < 0 else jobs


def _chunks(n: int, jobs: int) -> list[list[int]]:
    size = max(1, math.ceil(n / (jobs * 4))) if jobs > 1 else max(1, math.ceil(n / 20))
    return [list(range(i, min(n, i + size))) for i in range(0, n, size)]


def feature_frame(rows: list[dict], cs) -> pd.DataFrame:
    cols = META_COLUMNS + [f"truth__{n}" for n in cs.truth_blocks] + cs.feature_names()
    df = pd.DataFrame(rows, columns=cols)
    df = df.sort_values(["participant_id", "session_index"], kind="stable").reset_index(drop=True)
    df["participant_id"] = df["participant_id"].astype("int64")
    df["session_index"] = df["session_index"].astype("int64")
    df["stage"] = pd.Categorical(df["stage"], categories=[s for s, _ in cs.stages])
    for n in cs.truth_blocks:
        if cs.nodes[n].categorical:
            df[f"truth__{n}"] = pd.Categorical(df[f"truth__{n}"], categories=cs.nodes[n].states)
    return df


def simulate(
    sc: Scenario,
    participants: int | None = None,
    sessions: int | None = None,
    seed: int = 42,
    jobs: int = -1,
    out: str | Path | None = None,
    save_raw: int = 0,
    csv: bool = False,
    progress: ProgressFn | None = None,
) -> pd.DataFrame:
    """Simulate ``participants`` x ``sessions`` and return the feature table (one row per session).

    With ``out`` set, also writes ``features.parquet``, ``participants.parquet``, ``manifest.json``,
    ``scenario.resolved.yaml`` and (with ``save_raw=K``) the first K raw sessions. ``progress(done, total)`` is
    called with the number of participants finished.
    """
    t0 = time.perf_counter()
    sc = sc.with_population(participants, sessions)
    cs = sc.compiled
    n_p = sc.spec.population.participants
    n_s = sc.spec.population.sessions_per_participant
    n_jobs = resolve_jobs(jobs)
    out_dir = Path(out) if out is not None else None
    raw_dir = str(out_dir / "raw") if (out_dir is not None and save_raw > 0) else None
    if out_dir is not None:
        clear_raw_sessions(out_dir / "raw")  # never mix raw sessions from an earlier run with this one
    t_compile = time.perf_counter() - t0

    chunks = _chunks(n_p, n_jobs)
    args = [(sc.raw, sc.spec_hash, c, n_s, seed, raw_dir, save_raw) for c in chunks]
    rows: list[dict] = []
    prows: list[dict] = []
    warnings: Counter[str] = Counter()
    done = 0
    if progress:
        progress(0, n_p)
    t1 = time.perf_counter()
    if n_jobs == 1 or len(chunks) == 1:
        results = (_run_chunk(*a) for a in args)
    else:
        from joblib import Parallel, delayed

        results = Parallel(n_jobs=n_jobs, backend="loky", return_as="generator")(delayed(_run_chunk)(*a) for a in args)
    for (r, pr, w), c in zip(results, chunks, strict=True):
        rows += r
        prows += pr
        warnings.update(w)
        done += len(c)
        if progress:
            progress(done, n_p)
    t_sim = time.perf_counter() - t1

    df = feature_frame(rows, cs)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        write_table(df, out_dir / "features.parquet", csv=csv)
        pdf = pd.DataFrame(prows).sort_values("participant_id", kind="stable").reset_index(drop=True)
        for n in pdf.columns[1:]:
            if cs.nodes[n].categorical:
                pdf[n] = pd.Categorical(pdf[n], categories=cs.nodes[n].states)
        write_table(pdf, out_dir / "participants.parquet", csv=csv)
        (out_dir / "scenario.resolved.yaml").write_text(sc.to_yaml(), encoding="utf-8")
        n_frames = int(round(df["duration_min"].sum() * 60 * cs.clock_hz))
        manifest = {
            "scenario": sc.name,
            "source": sc.source,
            "spec_hash": sc.spec_hash,
            "seed": seed,
            "params": sc.params,
            "participants": n_p,
            "sessions_per_participant": n_s,
            "rows": len(df),
            "frames_simulated": n_frames,
            "n_features": len(cs.feature_names()),
            "label_node": cs.label_node,
            "stages": [{"name": n, "max": m} for n, m in cs.stages],
            "jobs": n_jobs,
            "save_raw": save_raw,
            "timings_s": {
                "compile": round(t_compile, 4),
                "simulate": round(t_sim, 3),
                "total": round(time.perf_counter() - t0, 3),
            },
            "warnings": dict(sorted(warnings.items())),
            "versions": _versions(),
            "machine": {"platform": platform.platform(), "python": platform.python_version(), "cpus": os.cpu_count()},
        }
        write_json(manifest, out_dir / "manifest.json")
    if warnings:
        df.attrs["warnings"] = dict(warnings)
    return df


def _versions() -> dict[str, str]:
    out = {}
    for pkg in ["sdg", "numpy", "scipy", "pandas", "pyarrow", "pydantic", "joblib"]:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "?"
    return out


def simulate_session(sc: Scenario, seed: int = 42, participant: int = 0, session: int = 0):
    """Simulate one session exactly as ``simulate(sc, seed=seed)`` would for that participant and session."""
    cs = sc.compiled
    pvals = draw_participant(cs, participant_seed(seed, participant))
    return run_session(cs, pvals, participant, session, session_seed(seed, participant, session))


def bench(sc: Scenario, sessions: int = 20, seed: int = 0, jobs: int = -1) -> dict:
    """Single-core timing of ``sessions`` sessions, plus an estimate for the scenario's default population."""
    cs = sc.compiled
    n_s = sc.spec.population.sessions_per_participant
    simulate_session(sc, seed=seed)  # warm-up
    t = []
    frames = 0
    durations = []
    for i in range(sessions):
        p, s = divmod(i, n_s)
        t0 = time.perf_counter()
        res = simulate_session(sc, seed=seed, participant=p, session=s)
        t.append(time.perf_counter() - t0)
        frames += res.n_frames
        durations.append(res.duration_min)
    total = float(np.sum(t))
    fps = frames / total
    pop = sc.spec.population
    n_jobs = resolve_jobs(jobs)
    est_frames = pop.participants * pop.sessions_per_participant * float(np.mean(durations)) * 60 * cs.clock_hz
    eff = max(1.0, 0.8 * n_jobs)  # parallel efficiency guess
    return {
        "sessions": sessions,
        "sec_per_session": total / sessions,
        "sec_per_30min_session": 54000 * (cs.clock_hz / 30) / fps,
        "frames_per_sec": fps,
        "mean_session_min": float(np.mean(durations)),
        "population": f"{pop.participants} x {pop.sessions_per_participant}",
        "est_frames": est_frames,
        "jobs": n_jobs,
        "est_seconds_parallel": est_frames / fps / eff,
    }
