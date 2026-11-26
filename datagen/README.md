# sdg: synthetic data generator

`sdg` makes realistic, made-up sensor data so you can build and test an analysis pipeline before real data
exists, then run the same pipeline on real recordings.

You describe the world in one YAML file (a **scenario**):

- **hidden factors** that nobody measures (e.g. how impaired someone is, whether they are paying attention),
- **measurements** the sensors record (e.g. hand speed, reaction times), and how the hidden factors affect them,
- **noise** on the measurements (sensor gaps, jitter, outliers),
- the **target**: the hidden factor a model should predict.

`sdg` then simulates people and sessions, turns each session into one row of **features**, and trains a model
that tries to recover the target from the measurements alone.

> **Important:** a model trained on synthetic data only learns back the rules written in the scenario. Good
> results prove the pipeline works; they say nothing about real data. The demo numbers are illustrative, not
> clinical.

## Install

**Easiest:** double-click `Start datagen.command` (macOS), `Start datagen.bat` (Windows) or run `./start.sh`
(Linux). It installs everything on the first run and opens the app in your browser. Update later with
**Update to latest version** in the app's sidebar.

**By hand:** you need Python 3.11+ and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync --extra ml --extra gui
```

(Without uv: `python -m venv .venv`, activate it, `pip install -e ".[ml,gui]"`, and drop `uv run` below.)

## Try it

**In the browser:** `uv run streamlit run gui/app.py`, then click **Run quick demo**.

**On the command line:**

```bash
uv run sdg explain scenarios/tovertafel_demo.yaml             # what the scenario describes, in plain English
uv run sdg run scenarios/tovertafel_demo.yaml --out out/demo  # simulate 300 people x 4 sessions (~5 s)
uv run sdg train out/demo                                     # train and evaluate the model
```

## Use your own data

Put your recordings in plain CSV tables (one row per sample, one column per measurement) and list them in a
`sessions.csv`. Then:

```bash
uv run sdg features my_data/sessions.csv --scenario my_scenario.yaml --out out/real
uv run sdg train out/real
```

`uv run sdg export scenarios/tovertafel_demo.yaml --out example_data` writes a complete example in that layout.
In the browser, Step 5 → **Load saved dataset from disk** opens the `out/real` folder too.
See **[docs/real-data.md](docs/real-data.md)**.

## Change the rules

**In the browser:** Step 1 → **Build**. You can add hidden factors, measurements and connections through guided
forms, see each change in words and in the diagram, undo it, and save to a new file. No YAML is needed. See
[gui/README.md](gui/README.md).

**On the command line:**

```bash
uv run sdg new my_scenario.yaml        # a small, fully commented scenario to edit
uv run sdg validate my_scenario.yaml   # mistakes are reported with where they are (e.g. nodes.grip.mean) and a hint
```

## Documentation

| read this | when you want to |
|---|---|
| [docs/tutorial.md](docs/tutorial.md) | learn the tool step by step (about 20 minutes) |
| [docs/real-data.md](docs/real-data.md) | adapt it to real recordings |
| [docs/scenario-reference.md](docs/scenario-reference.md) | look up anything a scenario file can contain |
| [gui/README.md](gui/README.md) | use the browser interface |
| [docs/design.md](docs/design.md) | maintain or extend the engine (design decisions, performance, results) |
| [AGENTS.md](AGENTS.md) | let an AI coding agent work on this project |

## What's in the folder

```
scenarios/   example scenarios: tovertafel_demo.yaml (hand tracking), machine_wear.yaml (machines)
sdg/         the engine and the `sdg` command
gui/         the browser interface
examples/    scripts: training, plotting a session, a noise/effect sweep
docs/        documentation
tests/       automated tests (run: uv sync --group dev --extra ml --extra gui; uv run pytest)
```
