# Design notes (for maintainers)

Why the engine works the way it does, how fast it is, what the demo results were, and how to extend it. Users of the
tool don't need this page.

## Design decisions

Choices the brief left open:

- **Distribution form**: always the mapping `{dist: name, ...params}`. Event fields *are* such a mapping (plus `when`
  and `clip`); random nodes put it under `dist:`.
- **Stage `max` is inclusive.** Above the last max → last stage (+ warning counter).
- **Seeds**: participant `p` draws from `SeedSequence(seed, spawn_key=(p, 0))`, its session `s` from
  `SeedSequence(seed, spawn_key=(p, 1+s))` (the same streams `SeedSequence.spawn` would produce). Within those,
  every node, noise layer and dropout process has its own stream keyed by a hash of its name. Consequences: results
  are independent of `--jobs` and chunking; `simulate_session(seed, p, s)` reproduces that exact session of a run;
  and editing one channel's noise does not reshuffle the others.
- **Participant ids and session indices start at 0**; raw files are `p0000_s00_...`.
- **Channels must be frame or event scope.** Participant/session nodes are always building blocks; their values are
  reported as `truth__*` columns.
- **Event nodes must be channels** (`observed: true`): nothing may reference an event node, so a hidden one would do
  nothing. An event field may not be called `events` (reserved for whole-event stats in `features`).
- **`choice` is only allowed in random nodes** (it makes the node categorical). Event fields are numeric.
- **`clip` on an event node is not allowed**; put `clip` on individual fields.
- **Noise parameters and dropout processes are evaluated per session** (scalars), not per frame.
- **Feature stats for event fields** also accept `p10` (the brief's list plus `p10`, the same set as continuous).
- **Categorical entries/transitions** do not count changes across a dropout gap (see the catalogue).
- **`sd` uses ddof = 1**; `cv = sd / |mean|`.
- **`days` and `duration_min` are excluded from model inputs** along with the other metadata.
- **`time_jitter`** re-sorts events by the jittered time and recomputes `frame`; observed events keep a link to their
  clean row so raw output can show `clean__<field>` side by side.
- **Session length** `N = max(1, round(duration_min·60·clock_hz))`; invalid durations are clipped and counted.
- **Cross features** (`features.cross`) are a stretch goal and not implemented; the validator says so.
- **Demo tuning**: to land R² in the 0.6–0.85 band and let `individual` matter, the demo gained two participant
  traits (`motor_pace`, `alertness`), wider `baseline_speed`/`day_form` spread and slightly weaker severity effects on
  hand speed and RT. Adding the two traits is a change to the scenario's structure (two new building blocks), not
  just to its numbers, and is waiting for the user's approval. The backbone (severity → attention → channels), the four
  channels and their noise are unchanged.
- **GUI**: the brief put a GUI out of scope; it was added later on request as an optional Streamlit extra in `gui/`,
  so the engine stays GUI-free.

---

### Real recordings (`sdg/realdata.py`)

- Input is plain tables listed in a `sessions.csv` with explicit file paths: no naming conventions to learn, and
  ids can be any text.
- Only the scenario's channels, their kinds/states, `features:` and the label stages are used; hidden nodes,
  formulas and noise are ignored. The same `features.extract` runs on real and simulated data, so the columns match.
- The sample rate comes from the frames file's `t` column as `(n - 1) / (t_last - t_first)` (robust to rounded
  timestamps); without `t`, the scenario's `clock_hz` is used.
- All input problems (missing files, columns, unknown states) are collected and reported together.
- Rows without a `label` are kept in the feature table but dropped by `sdg train`.

### Editing without YAML (`sdg/edit.py`, GUI Step 1 → Build)

- The scenario format stays the single source of truth: the builder writes ordinary YAML, so anything made in the
  browser can be read, diffed and hand-edited, and vice versa. No second "builder format" exists.
- Every operation is `text -> text` and validates its result (`EditError` lists `(where, message)`), so a broken
  scenario can't be produced and Undo is just the previous text. Round-trip YAML (`ruamel.yaml`) keeps comments,
  which matters because knob descriptions are read from comments under `params:`.
- A **connection** is a term in the target's formula. `aspects()` says where a term can go per node type (level of a
  smooth signal; time in a state; chance of switching to a state; event rate; an event field's typical value or
  chance; a random value's typical value). Each has a unit kind: `add` (own units), `log` (percent, on a log
  parameter such as `mean_log`), `mul` (percent, written `base * exp(c*S)`) and `prob` (percentage points, kept in
  `clip(…, 0, 1)`). `sources()` allows only the same or a coarser time scale, and never a descendant of the
  target (no loops).
- Removing a connection deletes pure terms (`c * knob * S`, `c * (S == 'x')`, `log(S)`) and opens up products,
  `clip` and `where` branches. If `S` decides a `where` condition, or sits in a denominator or another function,
  removal is refused with the formula shown, rather than guessing.
- `connections_into()` reads hand-written formulas back into sentences when they have the builder's shapes, and
  says "used in the formula" otherwise. So both shipped scenarios read well without rewriting them.
- Effect amounts are per +1 of the source. The form shows the source's and target's typical 10th to 90th
  percentile from a few short simulated sessions (`typical_ranges`), so a per-unit number can be judged.

## Performance

Measured on an Apple-silicon MacBook (10 cores, `--jobs -1` = 9 workers), Python 3.12:

| | budget | measured |
|---|---|---|
| default demo run, 300 × 4 sessions of 10–30 min (≈ 44 M frames), `--save-raw 3` | < ~3 min, < ~2 GB | ≈ 4 s wall; main process peak RSS ≈ 0.23 GB (worker processes not measured separately) |
| one 30-minute session (54,000 frames), one core | < 1 s | ≈ 0.015 s |

The hot path is pure numpy: markov loops over *visits* using pre-computed parameter arrays, smooth uses
`scipy.signal.lfilter`, sessions are simulated, reduced to features and discarded (streaming). `numba` was not needed.

---

## Demo results and findings

`uv run sdg run scenarios/tovertafel_demo.yaml --out out/demo` then `train_regression.py` (seed 42):

| level | model | R² (mean ± sd over 5 folds) | MAE | stage balanced accuracy |
|---|---|---|---|---|
| session (GroupKFold) | linear | 0.83 ± 0.02 | 0.066 | 0.78 |
| session (GroupKFold) | ridge | 0.83 ± 0.02 | 0.066 | 0.78 |
| session | mean baseline | −0.01 | 0.166 | 0.33 |
| participant (KFold) | ridge | 0.92 ± 0.02 | 0.044 | 0.87 |

`machine_wear` (120 machines × 3 runs, same script): ridge R² 0.80 ± 0.06, balanced accuracy 0.78.

Sweep (`examples/sweep.py --individual 0.5,1,2`, 120 participants × 3 sessions, ridge R²):

| individual | effect | noise 0.5 | noise 1 | noise 2 | noise 4 |
|---|---|---|---|---|---|
| 0.5 | 0.5 | 0.72 | 0.71 | 0.70 | 0.67 |
| 0.5 | 1.0 | 0.89 | 0.85 | 0.82 | 0.82 |
| 0.5 | 1.5 | 0.94 | 0.93 | 0.91 | 0.89 |
| 1 | 0.5 | 0.67 | 0.60 | 0.56 | 0.41 |
| 1 | 1.0 | 0.84 | 0.79 | 0.74 | 0.67 |
| 1 | 1.5 | 0.90 | 0.87 | 0.83 | 0.79 |
| 2 | 0.5 | 0.44 | 0.37 | 0.34 | 0.23 |
| 2 | 1.0 | 0.72 | 0.68 | 0.56 | 0.47 |
| 2 | 1.5 | 0.83 | 0.79 | 0.75 | 0.69 |

Findings:

- **`effect` matters most**: R² rises steadily with effect size, as it should.
- **`individual` and `noise` matter about equally** over the ranges tried (each costs ≈ 0.15–0.2 R² at effect 1).
  `noise` matters more than pure measurement jitter would suggest, because in this scenario it also scales tracker
  dropouts, state flips, RT outliers and dropped events. Gaussian **jitter on its own largely averages out** over a
  session of thousands of frames.
- Averaging a participant's sessions (participant level) lifts R² from 0.83 to 0.92: between-day variability
  (`day_form`) is a large part of the session-level error.
- Before tuning, `individual` barely moved R², because nothing scaled by it touched the strongest channels. The
  tuned demo adds two severity-independent personal traits (`motor_pace`, `alertness`) so that between-person
  differences can mimic or mask severity, which is the realistic hard part.

---

## Extending the engine

- Distributions: `sdg.dists.register("name", fn, params=("a", "b"))` with `fn(rng, params, size)`.
- Noise layers: `sdg.noise.register("name", fn, kinds={"continuous"}, required=("p",))` with
  `fn(rng, x, params, ctx)`.
- Feature stats: `sdg.features.register_stat("continuous", "iqr", fn)`.
- Node types: `sdg.nodes.RUNNERS` maps a type to `run(node, env, rng, ctx)` (the YAML schema and validator would
  also need to learn about a new type).

Register plugins before loading a scenario, in every process (e.g. at import time of a module your script imports).
