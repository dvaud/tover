"""Bring real recordings into the same pipeline as the synthetic data.

Real data goes in as plain tables, described by one **sessions table** (CSV or Parquet), one row per session:

=================  =========  ===============================================================================
column             required   meaning
=================  =========  ===============================================================================
participant_id     yes        any id (text or number); sessions of one person share it
session_index      no         0, 1, 2, ... per participant (default: order of rows)
label              no         the known target value (e.g. a clinical score); needed to train
days               no         days since the participant's first session
duration_min       no         session length; default: worked out from the frames file
frames             if any     path to this session's frames file (relative to the sessions table)
                   frame
                   channels
events_<channel>   per event  path to this session's events file for that event channel; empty = no events
                   channel
=================  =========  ===============================================================================

**Frames file**: one row per sample. Column ``t`` (seconds, optional; default: the scenario's clock) and one
column per frame channel, named as in the scenario. Continuous channels hold numbers; state channels hold state
names (e.g. ``moving``). Empty cells mean "missing" (a sensor gap).

**Events file**: one row per event. Column ``t`` (seconds) and one column per event field, named as in the
scenario. Empty cells mean the field was not recorded for that event.

The scenario file is still needed: it says which channels exist, what kind each is (numbers or states, which
states), which features to compute and how the target is cut into stages. Building blocks, formulas and noise are
ignored for real data.

:func:`export_example` writes simulated sessions in exactly this layout, so there is always a working example to
copy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import features
from .io import write_json, write_table
from .noise import EventTable
from .spec import Scenario


class RealDataError(ValueError):
    """Problems with the input tables. ``problems`` lists every one found."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__(f"{len(problems)} problem(s) with the input data:\n" + "\n".join(f"  - {p}" for p in problems))


def _read(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _rel(path: Path, base: Path) -> str:
    """A path as the user wrote it in sessions.csv (relative to it) when possible."""
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def _resolve(base: Path, value) -> Path | None:
    if value is None or (isinstance(value, float) and np.isnan(value)) or str(value).strip() == "":
        return None
    p = Path(str(value))
    return p if p.is_absolute() else base / p


def features_from_recordings(
    sc: Scenario, sessions_table: str | Path, out: str | Path | None = None, csv: bool = False
) -> pd.DataFrame:
    """Compute the feature table for real recordings described by ``sessions_table`` (see module docs).

    The result has the same columns as a synthetic run's ``features.parquet`` (minus ``truth__*``), so the same
    training code works on it. With ``out`` set, writes ``features.parquet``, ``scenario.resolved.yaml`` and
    ``manifest.json`` there, ready for ``sdg train <out>``.
    """
    cs = sc.compiled
    table_path = Path(sessions_table)
    if not table_path.exists():
        raise RealDataError([f"sessions table not found: {table_path}"])
    base = table_path.parent
    sessions = _read(table_path)
    problems: list[str] = []

    frame_chs = [c for c in cs.channels if cs.nodes[c].scope == "frame"]
    event_chs = [c for c in cs.channels if cs.nodes[c].scope == "event"]
    needed = ["participant_id"] + (["frames"] if frame_chs else []) + [f"events_{e}" for e in event_chs]
    missing_cols = [c for c in needed if c not in sessions.columns]
    if missing_cols:
        raise RealDataError([
            f"sessions table is missing column(s): {', '.join(missing_cols)} "
            f"(it has: {', '.join(map(str, sessions.columns))})"
        ])
    if "session_index" not in sessions.columns:
        sessions["session_index"] = sessions.groupby("participant_id", sort=False).cumcount()

    has_label = "label" in sessions.columns
    rows = []
    for i, srow in sessions.iterrows():
        where = f"sessions table row {i + 2}"  # +2: header line and 1-based numbering
        frames: dict[str, np.ndarray] = {}
        n_problems = len(problems)
        t = None
        hz = cs.clock_hz
        if frame_chs:
            fpath = _resolve(base, srow["frames"])
            if fpath is None or not fpath.exists():
                problems.append(f"{where}: frames file not found: {srow['frames']}")
                continue
            fdf = _read(fpath)
            miss = [c for c in frame_chs if c not in fdf.columns]
            if miss:
                problems.append(f"{_rel(fpath, base)}: missing channel column(s) {', '.join(miss)} (expected: t, {', '.join(frame_chs)})")
                continue
            if "t" in fdf.columns:
                t = fdf["t"].to_numpy(dtype=np.float64)
                if len(t) > 1 and t[-1] > t[0]:
                    hz = (len(t) - 1) / float(t[-1] - t[0])  # average sample rate over the whole recording
            else:
                t = np.arange(len(fdf)) / cs.clock_hz
            for ch in frame_chs:
                node = cs.nodes[ch]
                col = fdf[ch]
                if node.categorical:
                    names = col.astype("string")
                    bad = sorted(set(names.dropna().str.strip()) - set(node.states))
                    if bad:
                        problems.append(
                            f"{_rel(fpath, base)}: column {ch} has unknown state(s) {', '.join(bad[:5])} "
                            f"(valid: {', '.join(node.states)}; leave cells empty for missing)"
                        )
                        continue
                    codes = pd.Categorical(names.str.strip(), categories=node.states).codes.astype(np.int8)
                    frames[ch] = codes  # -1 = missing
                else:
                    frames[ch] = pd.to_numeric(col, errors="coerce").to_numpy(dtype=np.float64)
        events: dict[str, EventTable] = {}
        for ev in event_chs:
            fields = [f.name for f in cs.nodes[ev].fields]
            epath = _resolve(base, srow[f"events_{ev}"])
            if epath is None:
                events[ev] = EventTable(np.zeros(0, np.int64), np.zeros(0), {f: np.zeros(0) for f in fields})
                continue
            if not epath.exists():
                problems.append(f"{where}: events file for {ev} not found: {srow[f'events_{ev}']}")
                continue
            edf = _read(epath)
            miss = [c for c in ["t", *fields] if c not in edf.columns]
            if miss:
                problems.append(f"{_rel(epath, base)}: missing column(s) {', '.join(miss)} (expected: t, {', '.join(fields)})")
                continue
            et = edf["t"].to_numpy(dtype=np.float64)
            events[ev] = EventTable(
                np.round(et * hz).astype(np.int64), et,
                {f: pd.to_numeric(edf[f], errors="coerce").to_numpy(dtype=np.float64) for f in fields},
            )
        if len(problems) > n_problems:
            continue  # this session has problems; they are all reported together at the end
        if "duration_min" in sessions.columns and pd.notna(srow["duration_min"]):
            dur = float(srow["duration_min"])
        elif t is not None and len(t):
            dur = (float(t[-1] - t[0]) + 1.0 / hz) / 60.0
        else:
            ends = [float(e.t.max()) for e in events.values() if len(e)]
            dur = max(ends) / 60.0 if ends else float("nan")
        if t is None:
            t = np.zeros(0)
        states = {c: cs.nodes[c].states for c in frame_chs if cs.nodes[c].categorical}
        feats = features.extract(cs.features, frames, events, states, (t - (t[0] if len(t) else 0)) / 60.0, hz, dur)
        label = float(srow["label"]) if has_label and pd.notna(srow["label"]) else float("nan")
        rows.append({
            "participant_id": srow["participant_id"],
            "session_index": int(srow["session_index"]),
            "days": float(srow["days"]) if "days" in sessions.columns and pd.notna(srow["days"]) else float("nan"),
            "duration_min": dur,
            "label": label,
            "stage": _stage(cs.stages, label),
            **feats,
        })
    if problems:
        raise RealDataError(problems)

    cols = ["participant_id", "session_index", "days", "duration_min", "label", "stage", *cs.feature_names()]
    df = pd.DataFrame(rows, columns=cols)
    df["stage"] = pd.Categorical(df["stage"], categories=[s for s, _ in cs.stages])
    if out is not None:
        out_dir = Path(out)
        out_dir.mkdir(parents=True, exist_ok=True)
        write_table(df, out_dir / "features.parquet", csv=csv)
        (out_dir / "scenario.resolved.yaml").write_text(sc.to_yaml(), encoding="utf-8")
        write_json({
            "source": "real recordings",
            "sessions_table": str(table_path),
            "scenario": sc.name,
            "rows": len(df),
            "participants": int(df["participant_id"].nunique()),
            "has_label": bool(has_label and df["label"].notna().any()),
            "label_node": cs.label_node,
            "stages": [{"name": n, "max": m} for n, m in cs.stages],
        }, out_dir / "manifest.json")
    return df


def _stage(stages, value: float):
    if not np.isfinite(value):
        return None
    for name, mx in stages:
        if value <= mx:
            return name
    return stages[-1][0]


def export_example(sc: Scenario, out: str | Path, participants: int = 40, sessions: int = 2, seed: int = 42) -> Path:
    """Write simulated sessions in the real-data layout (observed values only) and return the sessions table path.

    Use it as a template: replace the files with real recordings in the same shape.
    """
    from .runner import simulate_session  # local import: runner imports io, io is light

    cs = sc.compiled
    out_dir = Path(out)
    (out_dir / "sessions").mkdir(parents=True, exist_ok=True)
    frame_chs = [c for c in cs.channels if cs.nodes[c].scope == "frame"]
    event_chs = [c for c in cs.channels if cs.nodes[c].scope == "event"]
    table = []
    for p in range(participants):
        for s in range(sessions):
            res = simulate_session(sc, seed=seed, participant=p, session=s)
            stem = f"P{p + 1:03d}_s{s}"
            row = {"participant_id": f"P{p + 1:03d}", "session_index": s, "label": round(res.label, 4), "days": res.days}
            if frame_chs:
                fdf = res.frames[["t", *frame_chs]].copy()
                fdf["t"] = fdf["t"].round(4)
                fdf.to_csv(out_dir / "sessions" / f"{stem}_frames.csv", index=False, float_format="%.6g")
                row["frames"] = f"sessions/{stem}_frames.csv"
            for ev in event_chs:
                edf = res.events[ev].drop(columns=["frame"])
                edf["t"] = edf["t"].round(4)
                edf.to_csv(out_dir / "sessions" / f"{stem}_events_{ev}.csv", index=False, float_format="%.6g")
                row[f"events_{ev}"] = f"sessions/{stem}_events_{ev}.csv"
            table.append(row)
    path = out_dir / "sessions.csv"
    pd.DataFrame(table).to_csv(path, index=False)
    (out_dir / "README.txt").write_text(
        "Example of the input layout for real recordings (these files are simulated).\n"
        "sessions.csv: one row per session; 'label' is the known target (leave out if unknown).\n"
        "sessions/*_frames.csv: one row per sample: t (seconds) + one column per measured channel.\n"
        "sessions/*_events_<name>.csv: one row per event: t (seconds) + one column per event field.\n"
        f"Compute features with:  sdg features {path} --scenario <scenario.yaml> --out <dir>\n",
        encoding="utf-8",
    )
    return path
