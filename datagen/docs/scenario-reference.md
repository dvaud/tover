# Scenario reference

Everything a scenario file can contain. If you are new, start with [the tutorial](tutorial.md) or run
`sdg new my_scenario.yaml`, which writes a small, fully commented example to copy from.

**Contents:** [Recipes](#recipes) · [Scenario format](#scenario-format) · [Expression language](#expression-language) ·
[Scope rules](#scope-rules) · [Noise layers](#noise-layers) · [Feature catalogue](#feature-catalogue) ·
[Label and stages](#label-and-stages) · [Outputs](#outputs) · [CLI and Python API](#cli-and-python-api)

## Recipes

| I want… | Write |
|---|---|
| a fixed trait per person (hidden) | `{scope: participant, type: random, dist: {dist: normal, mean: 0, sd: 1}}` |
| a value worked out from others | `{scope: session, type: formula, expr: "severity + 0.1*days/30"}` |
| a hidden or measured state that switches over time | `type: markov` with `states`, `initial`, `dwell_s`, `next` (see below) |
| a continuous measured signal | `{scope: frame, type: smooth, observed: true, mean: "…", reversion_s: 0.5, sd: 0.05}` |
| irregular events with values | `{scope: event, type: event, observed: true, rate_per_min: 6, fields: {…}}` |
| to make a measurement noisy | add `noise: [{type: jitter, sd: 0.01}]` to a node with `observed: true` |
| to change which value the model predicts | `label: {node: <hidden node>, stages: [...]}` |
| a knob I can turn without editing formulas | add it under `params:` with a `# comment` saying what it does, and use its name in formulas |

### Adding a measurement, step by step

Say you want to add **grip pressure**, measured at 30 Hz, that drops with severity and fatigue and is noisier when
the person is not focused.

1. **Decide what it is.** It's measured, so it is a **channel** (`observed: true`). It varies smoothly within a
   session, so `scope: frame`, `type: smooth`.
2. **Write its connections** as an expression of existing names. Every name you use becomes an arrow:
   ```yaml
   grip:
     scope: frame
     type: smooth
     observed: true
     description: grip pressure (arbitrary units)
     mean: "1.0 - 0.3*effect*severity_now - 0.2*fatigue - 0.1*(attention != 'focused')"
     reversion_s: 1.0
     sd: 0.05
     clip: [0, null]
   ```
3. **Add measurement noise** (optional):
   ```yaml
     noise:
       - {type: jitter, sd: "0.02 * noise"}
       - {type: dropout, shared: tracker}     # blanks together with the other tracker channels
   ```
4. **Validate** with `uv run sdg validate scenarios/tovertafel_demo.yaml`. You'll see `grip <- severity_now, fatigue,
   attention` under Connections, or an error with the YAML path and a hint.
5. **Look at it** with `uv run sdg graph ...` or `uv run python examples/plot_session.py --scenario ...`.
6. **Features come for free** with `features: auto` (`grip__mean`, `grip__sd`, ...). To pick stats, list them under
   `features:` (see the [catalogue](#feature-catalogue)).
7. **Run and train** as usual. No engine code changes.

To add a **building block**, do the same with `observed: false` (and no noise or features). To remove a channel,
delete it and any references to it; validation tells you where it was still used.

---

## Scenario format

```yaml
name: str
description: str
clock_hz: 30                      # frames per second
params: {name: number, ...}       # named constants usable in any expression; overridable from CLI/API
population:
  participants: int
  sessions_per_participant: int
  session_minutes: <dist>         # drawn per session
  days_between_sessions: number   # sets builtin `days` (default 0)
sensor_dropouts:                  # optional shared dropout processes (see Noise)
  <name>: {starts_per_min: <expr>, duration_s: <dist>}
nodes:
  <name>: <node>
features: auto | <feature spec>   # default auto
label:
  node: <node name>               # participant- or session-scope, numeric
  stages:                         # ordered upper bounds (inclusive)
    - {name: mild, max: 0.33}
    - {name: moderate, max: 0.66}
    - {name: severe, max: 1.0}
```

### Common node fields

```yaml
<name>:
  scope: participant | session | frame | event
  type: random | formula | markov | smooth | event
  observed: false          # true = channel
  clip: [min, max]         # optional; either side may be null. Applied to clean values and again after noise.
  noise: [<noise>...]      # channels only
  description: str         # optional; shown in tools
```

### Distributions

A distribution is always a mapping `{dist: <name>, <param>: <number | expression>, ...}`. That one form is used
everywhere: under `dist:` in a random node, per state in `dwell_s`, as each event field, for `session_minutes` and
for dropout `duration_s`.

| dist | params |
|---|---|
| `constant` | `value` |
| `normal` | `mean`, `sd` |
| `lognormal` | `mean_log`, `sd_log` |
| `uniform` | `low`, `high` |
| `beta` | `a`, `b` |
| `gamma` | `shape`, `scale` |
| `bernoulli` | `p` (stored as float 0/1) |
| `poisson` | `lam` (stored as float) |
| `choice` | `weights: {label: w, ...}` (random nodes only; makes the node categorical) |

Parameters may be expressions and may be arrays (sampling broadcasts). Invalid values at runtime (p outside [0, 1],
negative sd, all-zero weights, ...) are **clipped to the valid range** and counted in the manifest's `warnings`;
they never crash a run.

### Node types

**`random`**: one draw per unit of its scope (per participant, per session, or i.i.d. per frame).

```yaml
severity: {scope: participant, type: random, dist: {dist: beta, a: 2, b: 2.5}}
```

**`formula`**: a deterministic expression.

```yaml
fatigue: {scope: frame, type: formula, expr: "clip(fatigue_rate * t_min, 0, 1)"}
```

**`markov`** (frame scope): a semi-Markov categorical process, i.e. a sequence of visits, each lasting a sampled
dwell time.

```yaml
attention:
  scope: frame
  type: markov
  states: [focused, drifting, absent]
  initial: {focused: 0.8, drifting: 0.15, absent: 0.05}      # weights (expressions, evaluated at frame 0)
  dwell_s:                                                   # per state: a distribution in seconds
    focused:  {dist: lognormal, mean_log: "log(40) - 1.0*severity_now", sd_log: 0.5}
    drifting: {dist: lognormal, mean_log: "log(6)", sd_log: 0.5}
    absent:   {dist: lognormal, mean_log: "log(3)", sd_log: 0.6}
  next:                                                      # per state: weights of the NEXT state (no self)
    focused:  {drifting: "0.85", absent: "0.15 * (1 + 2*severity_now)"}
    drifting: {focused: 0.7, absent: 0.3}
    absent:   {focused: 0.4, drifting: 0.6}
```

At each visit's entry frame the dwell parameters are evaluated and a dwell `d` is drawn; the visit lasts
`max(1, round(d·clock_hz))` frames (cut at the session end). At its exit frame the `next` weights are evaluated,
normalised and the next state is drawn. Stored as `int8` codes.

**`smooth`** (frame scope): an AR(1) / Ornstein–Uhlenbeck signal tracking a time-varying mean. With
`a = exp(-dt/τ)`: `x[0] ~ N(mean[0], sd)`, `x[i] = a·x[i-1] + (1-a)·mean[i] + sd·√(1-a²)·z[i]`.

```yaml
hand_speed:
  scope: frame
  type: smooth
  mean: "where(hesitation == 'moving', baseline_speed, 0.0)"   # may vary per frame
  reversion_s: 0.3     # time constant τ; must resolve to a scalar (constant / participant / session scope)
  sd: 0.03             # stationary SD; must resolve to a scalar
```

**`event`** (event scope): irregular events with value fields.

```yaml
stimulus:
  scope: event
  type: event
  observed: true
  rate_per_min: "8"           # expression; may vary per frame
  min_gap_s: 1.5              # optional refractory gap
  fields:                     # evaluated in order; later fields may reference earlier ones
    responded: {dist: bernoulli, p: "where(attention == 'absent', 0.15, 0.95)"}
    rt_ms:     {dist: lognormal, mean_log: "log(650)", sd_log: 0.2, when: responded}
    correct:   {dist: bernoulli, p: 0.9, when: responded, clip: [0, 1]}
```

Event frames are a per-frame Bernoulli with `p = clip(rate_per_min/60·dt, 0, 1)`; `min_gap_s` is then enforced in a
single pass (so the realised rate is about `λ/(1+λ·gap)`). In fields, frame-scope values are sampled at the event's
frame. Where `when` is false the field is missing (`NaN`).

---

## Expression language

Python-like syntax, parsed with `ast` and **compiled once per scenario** into closures over numpy arrays. Raw strings
are never passed to `eval`; anything outside the whitelist is a validation error.

- Numbers, names, `+ - * / ** %`, unary `-`, parentheses.
- Comparisons `== != < <= > >=` (chained comparisons work).
- `and`, `or`, `not` (element-wise on arrays).
- String literals only in comparisons with a **categorical** node (`attention == 'drifting'`) or in `isin`. An
  unknown state is a validation error that lists the valid states.
- Booleans act as 0/1 in arithmetic: `0.3*(attention == 'absent')`.
- Functions: `where(c, a, b)`, `clip(x, lo, hi)`, `exp`, `log`, `log1p`, `sqrt`, `abs`, `minimum(a, b)`,
  `maximum(a, b)`, `sigmoid`, `isin(cat_node, 'a', 'b', ...)`.
- Not allowed: attribute access, subscripts, lambdas, comprehensions, keyword arguments, other functions.
- Builtins: `t` (seconds since session start), `t_min`, `dt`, `frame`, `days`, `session_index`, `duration_min`,
  plus every name in `params`. A node or param name that collides with a builtin is an error.

---

## Scope rules

| a node of scope… | may reference |
|---|---|
| `participant` | params, other participant nodes |
| `session` | the above + session nodes, `days`, `session_index`, `duration_min` |
| `frame` | the above + frame nodes, `t`, `t_min`, `dt`, `frame` |
| `event` (fields) | everything above (frame values sampled at the event frame) + earlier fields of the same event |

- Frame nodes may **not** reference event nodes (count events per window in features instead); events may not
  reference other events.
- `smooth.reversion_s` and `smooth.sd`, noise parameters and `sensor_dropouts` are evaluated per session: they may use
  params, participant and session nodes.
- `population.session_minutes` may use params, participant nodes, `days` and `session_index`.
- Markov and smooth nodes must be frame scope; channels must be frame or event scope.

Errors name the path, e.g. `nodes.attention.dwell_s.focused.mean_log: references 'stimulus' (scope event) but frame
nodes cannot reference events`.

---

## Noise layers

Applied to channels only, in the order listed, after all clean values exist. Raw output keeps the clean values as
`clean__<name>`. Parameters are expressions (params, participant and session nodes).

| type | applies to | params | effect |
|---|---|---|---|
| `jitter` | continuous frame, event field | `sd`, `p` (default 1) | adds N(0, sd) to a fraction p of samples |
| `outlier` | continuous, event field | `p`, and `scale` **or** `add` | multiplies (or shifts) affected values |
| `quantize` | continuous, event field | `step` | rounds to sensor resolution |
| `flip` | categorical frame | `p` | per frame, replaces the state with a uniformly random other state |
| `dropout` | any frame channel | `starts_per_min` + `duration_s`, **or** `shared: <name>` | bursts set to missing (NaN / categorical missing) |
| `drop_event` | event | `p` | removes whole events |
| `time_jitter` | event | `sd_ms` | shifts event timestamps (values unchanged) |

For event fields add `field: <name>`. **Shared dropouts**: `sensor_dropouts.<name>` defines one burst mask per
session, and every channel with `{type: dropout, shared: <name>}` gets the identical mask (the tracker losing the
hand blanks hesitation and hand speed together).

---

## Feature catalogue

One row per session. Names: `<channel>__<stat>` or `<channel>__<field>__<stat>`; per-state stats add `_<state>`
(`hesitation__occupancy_full_stop`). Everything is NaN-aware, computed in float64, from the **observed** (noisy)
values. Fewer than 2 valid points gives NaN.

| channel kind | stats |
|---|---|
| continuous frame | `mean`, `sd`, `median`, `p10`, `p90`, `cv`, `slope_per_min` (least squares vs `t_min`), `missing_frac` |
| categorical frame | `occupancy` (share of valid frames per state), `mean_dwell_s` (per state, runs in the observed series), `entries_per_min` (per state), `transitions_per_min`, `missing_frac` |
| event (whole) | `count`, `rate_per_min` |
| event field | `mean`, `sd`, `median`, `p10`, `p90`, `cv`, `slope_per_min` (vs event time), `missing_frac` |

Definitions for categorical channels: runs are split by missing frames; a *transition* is a change between two
consecutive valid runs (a dropout gap does not count as a transition and the run after it is not an *entry*);
`entries_per_min_<s>` counts transitions into `s`, so they sum to `transitions_per_min`.

```yaml
features:                       # or: features: auto
  hesitation: [occupancy, mean_dwell_s, transitions_per_min, missing_frac]
  hand_speed: [mean, sd, p90, slope_per_min]
  stimulus:
    events: [count, rate_per_min]
    rt_ms: [mean, median, sd, cv, p90, slope_per_min, missing_frac]
    responded: [mean]
```

Each row also has metadata: `participant_id`, `session_index`, `days`, `duration_min`, `label`, `stage`, and
**truth columns** `truth__<block>` for every participant/session building block.

---

## Label and stages

`label.node` must be a numeric participant- or session-scope node. Stages are ordered upper bounds and **`max` is
inclusive**: a value equal to `max` belongs to that stage. A value above the last `max` gets the last stage (and is
counted in `warnings`). If the label node has a `clip`, the last `max` must cover its upper bound.

---

## Outputs

```
<out>/
  manifest.json          scenario name, spec hash (sha256 of the resolved spec), seed, params after overrides,
                         population, package/dependency versions, timings, warning counters, machine info
  scenario.resolved.yaml exact spec used, overrides applied
  features.parquet       one row per session (+ features.csv with --csv)
  participants.parquet   one row per participant: participant-scope truth
  raw/                   only with --save-raw K (first K sessions in run order)
    p0000_s00_frames.parquet           frame, t, <channels>, clean__<channel>, hidden__<frame block>
    p0000_s00_events_<event>.parquet   frame, t, <fields> (observed), clean__<field>
```

Running again into the same `--out` replaces the outputs, including any raw session files from the earlier run.
Participant ids and session indices start at 0. Categorical values are stored as pandas `Categorical` with state
names; missing values are `<NA>`. Runs are **reproducible**: same scenario + params + seed gives byte-identical
`features.parquet` whatever `--jobs` is.

---

## CLI and Python API

```
sdg new PATH                               # write a small, fully commented starter scenario
sdg explain SCENARIO                       # describe a scenario in plain English
sdg validate SCENARIO [--json]             # check for mistakes; --json for scripts and agents
sdg graph SCENARIO [--format mermaid|dot]  # the connection graph (paste Mermaid into https://mermaid.live)
sdg run SCENARIO --out DIR [--participants N] [--sessions N] [--seed 42] [--jobs -1]
                 [--param noise=2 --param effect=0.5] [--save-raw 5] [--csv]
sdg train DIR [--level session|participant] [--folds 5] [--no-plot]   # DIR from `run` or `features`
sdg export SCENARIO --out DIR              # simulated sessions as CSV, in the real-data layout
sdg features SESSIONS.csv --scenario SCENARIO --out DIR              # features from REAL recordings
sdg schema                                 # JSON Schema of the scenario format
sdg bench SCENARIO [--sessions 20]         # timing: seconds per session, frames per second
```

`--jobs -1` (default) uses all cores but one; negative values mean `cpu_count + jobs`. Every command has `--help`.

```python
from sdg import Scenario, simulate, simulate_session

sc = Scenario.from_yaml("scenarios/tovertafel_demo.yaml").with_params(noise=2.0)
df = simulate(sc, participants=100, seed=1, jobs=-1)          # pandas DataFrame of feature rows
s = simulate_session(sc, seed=1, participant=0, session=0)    # exactly that session of the run above
s.frames, s.clean, s.hidden, s.events, s.truth, s.features

from sdg.ml import train_evaluate, format_report
print(format_report(train_evaluate(df, sc.compiled.stages)))

from sdg.realdata import features_from_recordings
real = features_from_recordings(sc, "my_data/sessions.csv")   # same columns as `df`, from real recordings
```

`simulate(..., out="dir", save_raw=K, csv=True, progress=callback)` writes the outputs above;
`progress(done, total)` is called as participants finish.
