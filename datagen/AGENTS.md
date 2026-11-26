# Notes for AI coding agents

Read `README.md` first, then this file. User docs live in `docs/`; maintainer notes in `docs/design.md`.

## Commands

```bash
uv sync --group dev --extra ml --extra gui   # install everything (name every extra; plain `uv sync` removes them)
uv run pytest -q                             # all tests, ~10 s; GUI tests skip without the gui extra
uv run ruff check .                          # lint (must be clean)
uv run sdg validate SCENARIO --json          # machine-readable validation: {"valid", "issues": [{path, message}]}
uv run sdg schema                            # JSON Schema of the scenario format
uv run sdg explain SCENARIO                  # plain-English description
```

## Map

| path | what |
|---|---|
| `sdg/spec.py` | pydantic models of the YAML; `Scenario` (load, `with_params`, `compiled`) |
| `sdg/validate.py` | semantic checks + compilation into `CompiledScenario`; every error is `(yaml_path, message)` |
| `sdg/expr.py` | safe expression compiler (AST whitelist → numpy closures) |
| `sdg/graph.py` | topological order, cycle detection, Mermaid/DOT export |
| `sdg/dists.py` | distribution registry (`register`) |
| `sdg/nodes/` | one module per node type: `run(node, env, rng, ctx)` |
| `sdg/noise.py` | noise layers (`register`), shared dropout masks |
| `sdg/session.py` | simulate one participant / session; seed derivation |
| `sdg/features.py` | per-session feature extraction (`register_stat`) |
| `sdg/runner.py` | participants × sessions, joblib, outputs, manifest; `simulate`, `simulate_session`, `bench` |
| `sdg/realdata.py` | real recordings → feature table (`features_from_recordings`); `export_example` |
| `sdg/ml.py` | training/evaluation (`train_evaluate`, `train_and_save`, `headline`), leakage guard |
| `sdg/edit.py` | text-in/text-out scenario edits used by the GUI's Build view: add/rename/delete nodes, add/remove connections (`aspects`, `sources`, `connections_into`), noise, target. Round-trip YAML (ruamel) keeps comments; every result is validated (`EditError`) |
| `sdg/describe.py` | plain-English descriptions used by the GUI and `sdg explain` |
| `sdg/cli.py` | the `sdg` command (typer) |
| `sdg/templates/starter.yaml` | what `sdg new` writes |
| `gui/` | Streamlit app; `gui/state.py` holds session-state helpers (incl. `apply_edit`, undo/redo, save, `show_error` for friendly errors), `gui/components/` one module per step; `tab_build.py` + `build_dialogs.py` are Step 1 → Build; `gui/charts.py` the Altair charts (size band charts with `alt.Step`, not small fixed heights) |
| `scenarios/` | the two shipped scenarios; both must always validate and run |
| `tests/` | pytest; `conftest.py` has `make_dict()` (a minimal scenario to mutate) |

## Rules that must not break

- **The engine knows nothing about the domain.** No channel, node or dementia-specific names in `sdg/` or `gui/`;
  everything domain-specific lives in scenario YAML. Both scenarios must keep working unchanged.
- **Never use `eval`/`exec` on scenario text.** Expressions go through `sdg/expr.py`'s whitelist.
- **Reproducibility:** same scenario + params + seed gives byte-identical `features.parquet` for any `--jobs`.
  Random streams come from `SeedSequence(seed, spawn_key=(participant, 0 | 1+session))` plus a per-name key
  (`session.sub_rng`); never share a generator between participants, sessions or nodes.
- **Leakage guard:** model inputs come only from `sdg.ml.feature_columns()` (drops metadata, `label`, `stage`,
  `truth__*`); session-level CV is grouped by `participant_id`.
- **Connections see clean values**; noise is applied afterwards and never feeds back.
- **Hot path stays numpy**: no per-frame Python loops (markov loops over visits; smooth uses `lfilter`).
- Validation errors carry the YAML path and a hint; keep that style for new checks.
- **Build view edits go through `sdg/edit.py`**, never by string-editing YAML in the GUI; keep it text in, text
  out, validated, so Undo is just the previous text.
- UK English in user-facing text.

## Before you finish

Run `uv run pytest -q` and `uv run ruff check .`. If you changed simulation behaviour, re-run
`uv run sdg run scenarios/tovertafel_demo.yaml --out out/demo && uv run sdg train out/demo` and update the numbers
in `docs/design.md` if they moved. Don't leave `streamlit` or other processes running.
