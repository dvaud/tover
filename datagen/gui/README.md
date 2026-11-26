# `sdg` GUI

A simple web interface for exploring synthetic time-series scenarios, generating datasets, and checking how well a
model can predict the hidden target.

## Launch

From the project root:

```bash
uv run streamlit run gui/app.py
```

## One-click quick demo

Open the app and click **Run quick demo** on Step 1. It simulates a compact population (up to 100 participants × 3
sessions) using the selected scenario and your knob settings from Step 2, trains a model, and jumps straight to the
results with a plain-English summary.

## The five steps

The clickable five-step bar at the top of the page moves between steps and shows live status cues (unsaved changes,
changed knobs, or an out-of-date dataset). The sidebar holds the scenario picker (with unsaved-change protection when
switching, reloading, or creating a scenario), the active dataset summary, and a quick glossary.

1. **Scenario**: three modes — **Overview** shows how hidden factors drive measurements and feed the model (pick any
   item to highlight its connections and inspect what it does side by side); **Build** changes the scenario through
   guided forms without writing YAML (see below); **YAML** edits the raw file directly with line-aware validation
   errors and unsaved-change checks.
2. **Parameters**: turn the scenario's knobs (such as noise or effect strength; each knob's description is shown
   with its slider), and set the population size and the random seed.
3. **Preview session**: one simulated session, opening on the first 60 seconds, organised into **Measurements**,
   **Hidden factors**, and **Summary features** tabs under a shared time window. Every chart compares clean values
   against noisy sensor recordings (including shaded sensor gaps, categorical clean-vs-recorded difference bands,
   missed events and outlier highlights). Use **Knobs** to tune on the spot, **Pin knobs as baseline** to compare
   changes, or switch to a noise-only view.
4. **Generate dataset**: save the full population (with runtime/size estimates, live ETA, overwrite protection and
   **Keep previous run** timestamped subfolders; population, seed and export options stay in sync with Step 2), then
   review **Distributions**, **Feature check** (missing %, constant flags, Spearman ρ with the target and per-stage
   feature distributions), and **Data & export** (table preview and CSV download).
5. **Train & evaluate**: cross-validated regression on the active session dataset or any saved one from disk (with
   manifest-enriched picker labels and a **Use this dataset** sync button). The headline uses the same R² bands and
   small-data warnings as `sdg train`, reports error reduction versus the average-only baseline, adjusts chance stage
   accuracy for populated stages, suggests next steps, and updates all charts (including **Most influential features**)
   for the inspected model. Click **Pin result** to build a **Compare runs** table across knob, model or scenario
   changes.

### Your own recordings

Step 5 → **Load saved dataset from disk** accepts any folder that contains a `features.parquet`, including one made
from real recordings with `sdg features` (see [docs/real-data.md](../docs/real-data.md)). When `manifest.json` marks
the source as real recordings, Step 5 shows real-data caveats instead of the synthetic-rules disclaimer. If
`scenario.resolved.yaml` is missing alongside a saved dataset, Step 5 warns that stage cut-offs were borrowed from
the currently open scenario. Sessions without a target (`label` column) value are left out of training, as in
`sdg train`, and unlabelled feature tables explain how to add `label` in `sessions.csv`.

### When something goes wrong

Problems are shown in plain words. Scenario mistakes list where they are (e.g. `nodes.grip.mean`) in Step 1. An
unexpected error shows a short message, with the technical details folded away under **Technical details** for a
bug report; your scenario and settings are kept.

## Building and changing a scenario (Step 1 → Build)

Everything you can add or change, without touching YAML:

| button | what it asks | example |
|---|---|---|
| **Add hidden factor** | a name, how often it changes (per person, per session, continuously) and what kind of value it is (a random amount, calculated, yes/no, categories, a smoothly drifting level, states) | *motivation*: once per person, around 0 ± 1 |
| **Add measurement** | a name and the kind (continuous signal, switching states, events with values), plus sensor noise in plain options (wobble, wild readings, rounding, gaps, missed events) | *grip_force*: continuous, typically 1.0, shares the tracker's gaps |
| **Add connection** | which item is affected, what about it changes, what affects it, the direction and by how much | *each +1 in severity: grip_force's level goes down by 0.3* |

- Every form shows **what it will add in plain words** before you click, plus the YAML it writes (if you want to look).
- The connection form only lists things that can be connected: no loops, and nothing that changes more often than
  what it affects. It shows the typical range of both sides so you can judge the size of an effect.
- Click any item in the list to edit it:
  - **Inputs** lists what affects it, in words (e.g. *"while attention is 'absent': time spent in 'full_stop' 123%
    longer"*), with **Remove**. You see the formula change before it happens. Removal is refused, with an
    explanation, when an input is tangled in a bigger rule.
  - **Settings** covers the name (renaming updates every formula), description, limits, making it the target and
    the target's stages, and deleting it.
  - **Noise** (measurements only) changes the sensor noise.
  - **Formulas** shows the exact rules, for the rare change the forms don't cover.
- **Undo / Redo** cover every change. Changes apply to all steps immediately. **Save** writes a file to
  `scenarios/` (the two example scenarios are kept intact unless you tick overwrite). **New** in the
  sidebar lets you start either from a **Blank scenario** (completely empty, with no default variables, knobs or
  target) or from the small commented **Starter template**. Use the **Knobs (params)** section in Build to add or
  remove named sliders without editing YAML.
- Comments and layout in the YAML file are kept when you edit through the forms.

> **Keep in mind:** a model trained on synthetic data learns back the rules written in the scenario. It tests the
> analysis pipeline rather than real-world clinical or industrial performance.
