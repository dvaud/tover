# Tutorial

About 20 minutes. You'll run the demo, read the results, change a knob, add a measurement of your own, and run the
pipeline on "real" recordings. Run all commands from the project folder after installing (see the README).

## 1. The idea

```
hidden factors  ──►  measurements  ──►  features per session  ──►  model  ──►  predicted target
(not measured)       (+ sensor noise)    (one row per session)
```

A **scenario** file (YAML) describes all of it. In the file, hidden factors are nodes with `observed: false` (the
default) and measurements are nodes with `observed: true`. Any name used inside another node's formula is a
**connection**: "this affects that".

Each node also says how often it changes (its **scope**): once per person (`participant`), once per session
(`session`), continuously, many times a second (`frame`), or at irregular moments (`event`).

## 2. Look at the demo scenario

```bash
uv run sdg explain scenarios/tovertafel_demo.yaml
```

This prints, in plain English, what is hidden, what is measured, what affects what, and which knobs (`params`)
exist. The demo models people playing a game projected on a table, tracked by a hand sensor 30 times a second.
A hidden `severity_now` affects attention, which in turn affects how much they hesitate, how fast they move, and
how quickly they react to prompts. The model will try to predict `severity_now`.

To see it as a picture: `uv run sdg graph scenarios/tovertafel_demo.yaml`, and paste the output into
<https://mermaid.live>. Or use the browser interface (step 7).

## 3. Simulate and train

```bash
uv run sdg run scenarios/tovertafel_demo.yaml --out out/demo
uv run sdg train out/demo
```

`run` simulates 300 people × 4 sessions and writes `out/demo/features.parquet` (one row per session). `train`
prints a plain-English first line such as:

> The main model (ridge regression) predicts the target well: R² = 0.83 (0 = no better than guessing the average, 1 = perfect). It puts
> 78% of sessions in the right stage.

…followed by the details: results per model (with a "guess the average" baseline for comparison), how often each
stage was confused with another, and which features mattered most. `out/demo/pred_vs_true.png` shows predicted
against true values.

## 4. Turn a knob

The demo has three knobs, explained in `sdg explain`:

| knob | what it does |
|---|---|
| `noise` | scales all measurement noise |
| `effect` | scales how strongly severity changes behaviour |
| `individual` | scales how different people (and days) are from each other |

```bash
uv run sdg run scenarios/tovertafel_demo.yaml --out out/hard --param effect=0.5 --param individual=2
uv run sdg train out/hard
```

The score drops. This is how you check how much signal survives before real data exists. To try many settings
at once: `uv run python examples/sweep.py --scenario scenarios/tovertafel_demo.yaml`.

**How many participants do I need?** Run with `--participants 30`, `60`, `120`, `300` and train each time. Watch
where the score stops improving.

## 5. Add a measurement

Say you also record **grip pressure** 30 times a second, and it drops with severity and fatigue.

**In the browser (easiest):** Step 1 → **Build**.

1. Click **Add measurement**. Enter the name `grip` and choose *A continuous signal* with a typical level of 1.0.
   Leave the noise options as they are, and pick *Same gaps as the 'tracker' sensor*.
2. Then click **Add an input to grip** (or **Add connection**). Pick *What affects it: severity_now*, direction
   *Decreases it*, *by how much: 0.3*. Do the same for `fatigue` with 0.2.
   To scale a value instead of shifting it, pick *Multiplies it* and enter a factor (1.5 = 50 % more, 0.5 = half).
3. Each form says in words what it will do before you click. **Undo** takes a step back. **Save** writes
   `scenarios/my_tovertafel_demo.yaml` and leaves the shipped demo unchanged.

**In the YAML file:** first make your own copy, so the shipped demo stays unchanged:

```bash
cp scenarios/tovertafel_demo.yaml my_demo.yaml
```

Open `my_demo.yaml` and add under `nodes:` (keep the two-space indent):

```yaml
  grip:
    scope: frame                 # recorded continuously
    type: smooth                 # a smoothly varying signal
    observed: true               # it is measured, so it gets noise and features
    description: grip pressure (arbitrary units)
    mean: "1.0 - 0.3*effect*severity_now - 0.2*fatigue"   # these names are its connections
    reversion_s: 1.0             # how quickly it follows changes (seconds)
    sd: 0.05                     # how much it wobbles on its own
    clip: [0, null]              # never below zero
    noise:
      - {type: jitter, sd: "0.02 * noise"}
```

Then:

```bash
uv run sdg validate my_demo.yaml   # shows "grip <- severity_now, fatigue"
uv run sdg run my_demo.yaml --out out/grip && uv run sdg train out/grip
```

Features such as `grip__mean` and `grip__sd` appear automatically. If you make a mistake, `validate` says where,
e.g. `nodes.grip.mean: unknown name 'fatige' (did you mean 'fatigue'?)`. If you forget `observed: true`, grip
becomes a hidden factor that nothing uses; `validate` warns about that, and no grip features are made.

To start a scenario from scratch, click **New** in the browser's sidebar, or run
`uv run sdg new my_scenario.yaml`. Either way you get a small file with every line explained.
[scenario-reference.md](scenario-reference.md) lists everything a scenario can contain.

## 6. Run the pipeline on recordings

```bash
uv run sdg export scenarios/tovertafel_demo.yaml --out example_data
uv run sdg features example_data/sessions.csv --scenario scenarios/tovertafel_demo.yaml --out out/recorded
uv run sdg train out/recorded
```

`export` writes simulated sessions as ordinary CSV files, in the layout real recordings should have. `features`
reads them exactly as it would read real data. Replace the files with your recordings and the rest stays the same.
See [real-data.md](real-data.md).

## 7. The browser interface

```bash
uv run streamlit run gui/app.py
```

Click **Run quick demo** for a small dataset in one click, or go through the steps to see the scenario as a
picture, change knobs, look inside one simulated session (clean against noisy values), and generate and export a
dataset. The browser app makes the data only; test your model on the exported dataset (or with `sdg train`). See [gui/README.md](../gui/README.md).

## 8. Three things not to get wrong

1. **Leakage:** never use `label`, `stage`, `days` or `truth__*` columns as model inputs, and never split one
   person's sessions between training and testing. `sdg train` already does this correctly.
2. **It learns back your rules:** good results on synthetic data prove the pipeline works, not that real data
   will behave the same way.
3. **Running again into the same `--out` replaces it.** Use a new folder to keep a run.
