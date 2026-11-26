# Using real recordings

The synthetic data exists so the analysis pipeline is ready before real data arrives. This page shows how to run
that same pipeline (features → model → stages) on real recordings, and how to adapt the scenario to the
measurements you actually have.

## The short version

```bash
uv run sdg export scenarios/tovertafel_demo.yaml --out example_data   # 1. look at the example layout
# 2. put your recordings in the same layout (see below)
uv run sdg features my_data/sessions.csv --scenario my_scenario.yaml --out out/real   # 3. features
uv run sdg train out/real                                              # 4. train and evaluate
```

## 1. What the input looks like

Run `sdg export` once and open the folder it writes (40 simulated participants × 2 sessions by default). It contains:

```
example_data/
  sessions.csv                      one row per session
  sessions/P001_s0_frames.csv       continuous measurements of that session
  sessions/P001_s0_events_stimulus.csv   events of that session (one file per kind of event)
  ...
```

**`sessions.csv`**, one row per recorded session:

| column | required? | meaning |
|---|---|---|
| `participant_id` | yes | any id; all sessions of one person share it |
| `session_index` | no | 0, 1, 2, … per person (default: the order of the rows) |
| `label` | to train | the known target value for that session, e.g. a clinical score |
| `days` | no | days since the person's first session |
| `duration_min` | no | session length (default: worked out from the frames file) |
| `frames` | yes, if there are continuous measurements | path to the frames file, relative to `sessions.csv` |
| `events_<name>` | one per kind of event | path to that session's events file; leave empty if there were none |

**Frames file** (`frames`): one row per sample.

| column | meaning |
|---|---|
| `t` | time in seconds since the start (optional; the sample rate is worked out from it) |
| one column per measurement | numbers, or state names for state measurements (e.g. `moving`, `full_stop`); leave a cell empty when the sensor had no reading |

**Events file** (`events_<name>`): one row per event: `t` (seconds) and one column per event field. Empty cells
mean "not recorded" (e.g. no reaction time when the person didn't respond).

CSV or Parquet both work.

## 2. Make the scenario match your measurements

`sdg features` reads only a few things from the scenario:

- which **measurements** exist (nodes with `observed: true`), their names, and their kind: numbers (`smooth`), states
  (`markov`, and its `states:` list) or events (`event`, and its `fields:`),
- which **features** to compute (`features:`; `auto` means all standard ones),
- the **stages** under `label:`, used to turn predictions into groups.

Hidden factors, formulas and noise are ignored for real data. So, to adapt:

1. **Rename** each measurement node to the column name in your files (or rename your columns).
2. **Remove** measurements you don't have; **add** ones you do (copy a similar node and change its name). A new
   measurement needs at least `scope`, `type`, `observed: true` and the fields its type requires; its formulas only
   matter for simulation.
3. For **state** measurements, list exactly the state names that appear in your files.
4. Set **`clock_hz`** to your sample rate (used when a frames file has no `t` column).
5. Set the **stages** to your real cut-offs.
6. Run `uv run sdg validate my_scenario.yaml`, then `sdg features`. Problems are listed all at once, with the file
   and column, e.g. `P007_s1_frames.csv: column hesitation has unknown state(s) paused (valid: moving, brief_pause, full_stop)`.

Keeping the hidden factors and formulas in the same file is still useful: once the measurements match, you can
simulate data that looks like your real data and use it to test the pipeline, estimate how many participants you
need, or check robustness to noise.

## 3. Train and read the results

```bash
uv run sdg train out/real                     # one row per session
uv run sdg train out/real --level participant # average each person's sessions first
```

The first line of the output says in plain words how well the target is predicted, e.g. *"The main model (ridge
regression) predicts the target well: R² = 0.74 … It puts 71 % of sessions in the right stage."* Details, a confusion matrix and the most
important features follow; `metrics.json` and `pred_vs_true.png` are saved in `out/real`.

In the browser (`uv run streamlit run gui/app.py`): Step 5 → **Load saved dataset from disk**, then pick or type
`out/real`. It shows the same headline with charts. Sessions without a `label` are left out, here and in
`sdg train`.

Two rules are built in and should not be bypassed:

- **No leakage:** the model never sees `label`, `stage`, `days`, `duration_min`, ids or any `truth__*` column.
- **Grouped by person:** one person's sessions are never split between training and testing. Otherwise the model
  can recognise people instead of learning the target, and the numbers look far better than they are.

With fewer than about 30 participants the results are unreliable, and the output says so.

## 4. Comparing real and synthetic data

The real feature table has the same columns as a simulated `features.parquet`, so you can put them side by side
(e.g. in a notebook) and adjust the scenario's numbers until the simulated distributions look like the real ones.
`sdg` does not fit the scenario to data automatically.
