"""Parquet / CSV writers and readers."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

META_COLUMNS = ["participant_id", "session_index", "days", "duration_min", "label", "stage"]


def write_table(df: pd.DataFrame, path: Path, csv: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, engine="pyarrow")
    if csv:
        df.to_csv(path.with_suffix(".csv"), index=False)


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def raw_stem(participant_id: int, session_index: int) -> str:
    return f"p{participant_id:04d}_s{session_index:02d}"


def write_raw_session(res, raw_dir: Path) -> list[str]:
    """Write ``<stem>_frames.parquet`` and one ``<stem>_events_<name>.parquet`` per event channel."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    stem = raw_stem(res.participant_id, res.session_index)
    written = []
    p = raw_dir / f"{stem}_frames.parquet"
    res.raw_frames_table().to_parquet(p, index=False)
    written.append(p.name)
    for name in res.obs_events:
        p = raw_dir / f"{stem}_events_{name}.parquet"
        res.raw_events_table(name).to_parquet(p, index=False)
        written.append(p.name)
    return written


def clear_raw_sessions(raw_dir: Path) -> None:
    """Delete raw session files written by an earlier run (only files matching ``p*_s*_*.parquet``)."""
    if not raw_dir.is_dir():
        return
    for p in raw_dir.glob("p*_s*_*.parquet"):
        p.unlink()
    if not any(raw_dir.iterdir()):
        raw_dir.rmdir()


def load_raw_session(raw_dir: str | Path, participant_id: int = 0, session_index: int = 0):
    """Return ``(frames_df, {event_name: events_df})`` for a saved raw session."""
    raw_dir = Path(raw_dir)
    stem = raw_stem(participant_id, session_index)
    frames = pd.read_parquet(raw_dir / f"{stem}_frames.parquet")
    events = {}
    for p in sorted(raw_dir.glob(f"{stem}_events_*.parquet")):
        events[p.stem[len(stem) + len("_events_"):]] = pd.read_parquet(p)
    return frames, events


def list_raw_sessions(raw_dir: str | Path) -> list[tuple[int, int]]:
    out = []
    for p in sorted(Path(raw_dir).glob("p*_s*_frames.parquet")):
        a, b = p.stem.split("_")[:2]
        out.append((int(a[1:]), int(b[1:])))
    return out
