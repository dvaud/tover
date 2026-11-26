"""Simulate one participant's draws and one session.

Seeds: every random stream is derived from a :class:`numpy.random.SeedSequence` with a stable spawn key, so a
session's output depends only on ``(seed, participant, session)`` and never on ``--jobs`` or chunking:

- participant ``p`` draws: ``SeedSequence(seed, spawn_key=(p, 0))``
- session ``s`` of participant ``p``: ``SeedSequence(seed, spawn_key=(p, 1 + s))``

Within those, each node / noise layer / dropout has its own stream keyed by its name, so editing one channel's
noise does not reshuffle the random numbers of the others.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import dists, features
from .nodes import RUNNERS, SimContext
from .noise import EventTable, NoiseContext, dropout_mask
from .validate import CNode, CompiledScenario


def _key(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")


def sub_rng(ss: np.random.SeedSequence, name: str) -> np.random.Generator:
    child = np.random.SeedSequence(ss.entropy, spawn_key=(*ss.spawn_key, _key(name)))
    return np.random.default_rng(child)


def participant_seed(seed: int, p: int) -> np.random.SeedSequence:
    return np.random.SeedSequence(seed, spawn_key=(p, 0))


def session_seed(seed: int, p: int, s: int) -> np.random.SeedSequence:
    return np.random.SeedSequence(seed, spawn_key=(p, 1 + s))


# ---------------------------------------------------------------------------------------------------------------
@dataclass
class SessionResult:
    """One simulated session. Arrays are numpy; use the DataFrame properties for convenience."""

    scenario: CompiledScenario
    participant_id: int
    session_index: int
    days: float
    duration_min: float
    n_frames: int
    participant_values: dict[str, float]
    session_values: dict[str, float]
    clean_frames: dict[str, np.ndarray]        # every frame node (blocks + channels), clean
    clean_events: dict[str, EventTable]
    obs_frames: dict[str, np.ndarray]          # channels after noise
    obs_events: dict[str, EventTable]
    label: float
    stage: str
    features: dict[str, float] = field(default_factory=dict)

    # ---- convenience views ----------------------------------------------------------------------------------
    @property
    def t(self) -> np.ndarray:
        return np.arange(self.n_frames) / self.scenario.clock_hz

    def _col(self, name: str, arr: np.ndarray):
        node = self.scenario.nodes[name]
        if node.categorical:
            codes = arr.astype(np.int16)
            return pd.Categorical.from_codes(np.where(codes < 0, -1, codes), categories=node.states)
        return arr

    @property
    def frames(self) -> pd.DataFrame:
        """Observed frame channels (after noise)."""
        cols = {"frame": np.arange(self.n_frames), "t": self.t}
        cols.update({n: self._col(n, a) for n, a in self.obs_frames.items()})
        return pd.DataFrame(cols)

    @property
    def clean(self) -> pd.DataFrame:
        """Clean (noise-free) values of the frame channels."""
        cols = {"frame": np.arange(self.n_frames), "t": self.t}
        cols.update({n: self._col(n, self.clean_frames[n]) for n in self.obs_frames})
        return pd.DataFrame(cols)

    @property
    def hidden(self) -> pd.DataFrame:
        """Frame-scope building blocks (never observed)."""
        cols = {"frame": np.arange(self.n_frames), "t": self.t}
        for n, a in self.clean_frames.items():
            if not self.scenario.nodes[n].observed:
                cols[n] = self._col(n, a)
        return pd.DataFrame(cols)

    @property
    def events(self) -> dict[str, pd.DataFrame]:
        """Observed events per event channel."""
        return {n: _event_df(ev) for n, ev in self.obs_events.items()}

    @property
    def clean_events_df(self) -> dict[str, pd.DataFrame]:
        return {n: _event_df(ev) for n, ev in self.clean_events.items()}

    @property
    def truth(self) -> dict[str, object]:
        """Participant/session building blocks, label and stage."""
        out: dict[str, object] = {}
        for n in self.scenario.truth_blocks:
            v = self.participant_values.get(n, self.session_values.get(n))
            node = self.scenario.nodes[n]
            out[n] = node.states[int(v)] if node.categorical else v
        out["label"] = self.label
        out["stage"] = self.stage
        return out

    def raw_frames_table(self) -> pd.DataFrame:
        """``frame, t, <channel>, clean__<channel>, hidden__<frame block>`` (the raw/ output format)."""
        cols: dict[str, object] = {"frame": np.arange(self.n_frames), "t": self.t}
        for n, a in self.obs_frames.items():
            cols[n] = self._col(n, a)
        for n in self.obs_frames:
            cols[f"clean__{n}"] = self._col(n, self.clean_frames[n])
        for n, a in self.clean_frames.items():
            if not self.scenario.nodes[n].observed:
                cols[f"hidden__{n}"] = self._col(n, a)
        return pd.DataFrame(cols)

    def raw_events_table(self, name: str) -> pd.DataFrame:
        """Observed events with ``clean__<field>`` columns (matched by original event frame before noise)."""
        obs, clean = self.obs_events[name], self.clean_events[name]
        df = _event_df(obs)
        idx = obs.src if obs.src is not None else np.arange(len(obs))
        for f, v in clean.fields.items():
            df[f"clean__{f}"] = v[idx]
        return df


def _event_df(ev: EventTable) -> pd.DataFrame:
    return pd.DataFrame({"frame": ev.frame, "t": ev.t, **ev.fields})


# ---------------------------------------------------------------------------------------------------------------
def draw_participant(cs: CompiledScenario, ss: np.random.SeedSequence) -> dict[str, float]:
    env: dict[str, object] = dict(cs.params)
    vals: dict[str, float] = {}
    ctx = SimContext(0, cs.clock_hz)
    for name in cs.order["participant"]:
        node = cs.nodes[name]
        v = RUNNERS[node.type](node, env, sub_rng(ss, name), ctx)
        env[name] = v
        vals[name] = v
    return vals


def _stage(cs: CompiledScenario, value: float) -> str:
    if not np.isfinite(value):
        return ""
    for name, mx in cs.stages:
        if value <= mx:
            return name
    dists.WARNINGS["label above last stage max (last stage used)"] += 1
    return cs.stages[-1][0]


def run_session(
    cs: CompiledScenario,
    participant_values: dict[str, float],
    participant_id: int,
    session_index: int,
    ss: np.random.SeedSequence,
    with_features: bool = True,
) -> SessionResult:
    pop = cs.spec.population
    days = session_index * float(pop.days_between_sessions)
    env: dict[str, object] = dict(cs.params)
    env.update(participant_values)
    env.update(days=days, session_index=float(session_index))
    dur = float(np.asarray(cs.session_minutes.sample(sub_rng(ss, "__duration__"), env, None)))
    if not np.isfinite(dur) or dur <= 0:
        dists.WARNINGS["session_minutes <= 0 (1 frame used)"] += 1
        dur = 1.0 / 60.0 / cs.clock_hz
    n = max(1, int(round(dur * 60.0 * cs.clock_hz)))
    env["duration_min"] = dur
    ctx = SimContext(n, cs.clock_hz)

    # session nodes
    svals: dict[str, float] = {}
    for name in cs.order["session"]:
        node = cs.nodes[name]
        v = RUNNERS[node.type](node, env, sub_rng(ss, name), ctx)
        env[name] = v
        svals[name] = v
    scalar_env = dict(env)  # params + participant + session values + session builtins (for noise params)

    # frame nodes
    frame_idx = np.arange(n)
    t = frame_idx / cs.clock_hz
    env.update(t=t, t_min=t / 60.0, dt=1.0 / cs.clock_hz, frame=frame_idx.astype(np.float64))
    clean_frames: dict[str, np.ndarray] = {}
    for name in cs.order["frame"]:
        node = cs.nodes[name]
        v = RUNNERS[node.type](node, env, sub_rng(ss, name), ctx)
        env[name] = v
        clean_frames[name] = v
    clean_events: dict[str, EventTable] = {}
    for name in cs.order["event"]:
        node = cs.nodes[name]
        clean_events[name] = RUNNERS[node.type](node, env, sub_rng(ss, name), ctx)

    # noise (connections never see it)
    shared = {}
    for dname, (starts, dur_dist) in cs.dropouts.items():
        rng = sub_rng(ss, f"dropout:{dname}")
        s = float(np.asarray(starts(scalar_env)))
        shared[dname] = dropout_mask(rng, n, cs.clock_hz, s, lambda k, rng=rng, d=dur_dist: d.sample(rng, scalar_env, k))
    obs_frames: dict[str, np.ndarray] = {}
    obs_events: dict[str, EventTable] = {}
    for name in cs.channels:
        node = cs.nodes[name]
        rng = sub_rng(ss, f"noise:{name}")
        if node.scope == "frame":
            obs_frames[name] = _noisy_frame(node, clean_frames[name], rng, scalar_env, ctx, shared)
        else:
            obs_events[name] = _noisy_events(node, clean_events[name], rng, scalar_env, ctx)

    label_val = float(env[cs.label_node])
    res = SessionResult(
        cs, participant_id, session_index, days, dur, n, participant_values, svals, clean_frames, clean_events,
        obs_frames, obs_events, label_val, _stage(cs, label_val),
    )
    if with_features:
        states = {n_: cs.nodes[n_].states for n_ in cs.channels if cs.nodes[n_].categorical}
        res.features = features.extract(cs.features, obs_frames, obs_events, states, t / 60.0, cs.clock_hz, dur)
    return res


def _eval_noise_params(z, env, rng):
    prm = {k: float(np.asarray(e(env))) for k, e in z.params.items()}
    for k, d in z.dists.items():
        prm[k] = lambda m, d=d: d.sample(rng, env, m)
    for k, v in z.type.optional.items():
        prm.setdefault(k, v)
    if z.shared is not None:
        prm["shared"] = z.shared
    return prm


def _noisy_frame(node: CNode, clean: np.ndarray, rng, env, ctx, shared) -> np.ndarray:
    x = clean.copy()
    nctx = NoiseContext(ctx.clock_hz, ctx.n_frames, len(node.states or []), shared)
    for z in node.noise:
        x = z.type.fn(rng, x, _eval_noise_params(z, env, rng), nctx)
    if node.clip is not None and x.dtype.kind == "f":
        np.clip(x, node.clip[0], node.clip[1], out=x)
    return x


def _noisy_events(node: CNode, clean: EventTable, rng, env, ctx) -> EventTable:
    ev = clean.copy()
    ev.src = np.arange(len(ev))  # original row, to pair observed rows with clean ones in raw output
    nctx = NoiseContext(ctx.clock_hz, ctx.n_frames)
    for z in node.noise:
        prm = _eval_noise_params(z, env, rng)
        if z.field is None:
            ev = z.type.fn(rng, ev, prm, nctx)
        else:
            ev.fields[z.field] = z.type.fn(rng, ev.fields[z.field].copy(), prm, nctx)
    for f in node.fields:
        if f.clip is not None:
            ev.fields[f.name] = np.clip(ev.fields[f.name], f.clip[0], f.clip[1])
    return ev
