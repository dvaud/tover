"""Command line interface: ``sdg new | validate | explain | graph | run | train | export | features | bench``."""

from __future__ import annotations

import sys
import time
from enum import StrEnum
from pathlib import Path

import typer

from .spec import Scenario, ScenarioError

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help=(
        "Rules-based synthetic time-series generator.\n\n"
        "Typical use:  sdg explain SCENARIO  ->  sdg run SCENARIO --out DIR  ->  sdg train DIR\n\n"
        "Real recordings:  sdg export SCENARIO --out DIR (example layout)  ->  "
        "sdg features sessions.csv --scenario SCENARIO --out DIR  ->  sdg train DIR\n\n"
        "Start a new scenario:  sdg new my_scenario.yaml"
    ),
)


class GraphFormat(StrEnum):
    mermaid = "mermaid"
    dot = "dot"


def _load(path: Path, params: list[str] | None = None) -> Scenario:
    try:
        sc = Scenario.from_yaml(path)
        if params:
            sc = sc.with_params(**_parse_params(params))
        for path, msg in sc.compiled.warnings:  # also triggers validation
            typer.secho(f"warning: {path}: {msg}", fg=typer.colors.YELLOW, err=True)
        return sc
    except ScenarioError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from None
    except FileNotFoundError:
        typer.secho(f"file not found: {path}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from None


def _parse_params(items: list[str]) -> dict[str, float]:
    out = {}
    for it in items:
        if "=" not in it:
            raise ScenarioError([("--param", f"expected NAME=VALUE, got {it!r}")])
        k, v = it.split("=", 1)
        try:
            out[k.strip()] = float(v)
        except ValueError:
            raise ScenarioError([(f"--param {k}", f"value {v!r} is not a number")]) from None
    return out


@app.command()
def validate(
    scenario: Path = typer.Argument(..., help="Scenario YAML file"),
    json_out: bool = typer.Option(False, "--json", help="Machine-readable output (for scripts and agents)"),
):
    """Check a scenario for mistakes; print its hidden factors, measurements and connections."""
    if json_out:
        import json

        try:
            sc = Scenario.from_yaml(scenario)
            cs = sc.compiled
        except ScenarioError as e:
            typer.echo(json.dumps({"valid": False, "issues": [{"path": p, "message": m} for p, m in e.issues]}, indent=2))
            raise typer.Exit(1) from None
        except FileNotFoundError:
            typer.echo(json.dumps({"valid": False, "issues": [{"path": "", "message": f"file not found: {scenario}"}]}))
            raise typer.Exit(1) from None
        typer.echo(json.dumps({
            "valid": True,
            "issues": [],
            "warnings": [{"path": p, "message": m} for p, m in cs.warnings],
            "name": sc.name,
            "params": sc.params,
            "hidden_factors": cs.blocks,
            "measurements": cs.channels,
            "connections": [{"from": a, "to": b} for a, b in cs.edges],
            "target": cs.label_node,
            "stages": [{"name": n, "max": m} for n, m in cs.stages],
            "features": cs.feature_names(),
        }, indent=2))
        return
    sc = _load(scenario)
    typer.echo(sc.compiled.summary())


@app.command()
def explain(scenario: Path = typer.Argument(..., help="Scenario YAML file")):
    """Describe a scenario in plain English: what is hidden, what is measured, what drives what."""
    from .describe import dist_text, node_sentence, param_descriptions

    sc = _load(scenario)
    cs = sc.compiled
    pop = sc.spec.population
    lines = [f"{sc.name}: {sc.spec.description.strip()}", ""]
    lines.append(
        f"Simulates {pop.participants} participants x {pop.sessions_per_participant} sessions. Session length (minutes): "
        f"{dist_text(pop.session_minutes)}. Continuous measurements are sampled {cs.clock_hz:g} times a second."
    )
    lines.append(f"The model tries to predict '{cs.label_node}', cut into stages: "
                 + ", ".join(f"{n} (up to {m:g})" for n, m in cs.stages) + ".")
    descs = param_descriptions(scenario.read_text(encoding="utf-8"))
    if sc.params:
        lines += ["", "Knobs (params):"]
        lines += [f"  {k} = {v:g}" + (f"  - {descs[k]}" if k in descs else "") for k, v in sc.params.items()]
    lines += ["", "Hidden factors:"]
    lines += ["  - " + node_sentence(cs, n) for n in cs.blocks]
    lines += ["", "Measurements:"]
    lines += ["  - " + node_sentence(cs, n) for n in cs.channels]
    lines += ["", f"Each session becomes one row of {len(cs.feature_names())} features (e.g. "
              + ", ".join(cs.feature_names()[:3]) + ", ...)."]
    typer.echo("\n".join(lines))


@app.command()
def new(
    path: Path = typer.Argument(..., help="Where to write the new scenario, e.g. my_scenario.yaml"),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing file"),
):
    """Write a small, fully commented starter scenario to copy and edit."""
    from importlib.resources import files

    if path.exists() and not force:
        typer.secho(f"{path} already exists (use --force to overwrite)", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    text = files("sdg").joinpath("templates/starter.yaml").read_text(encoding="utf-8")
    path.write_text(text.replace("name: starter", f"name: {path.stem}"), encoding="utf-8")
    typer.echo(f"wrote {path}. Next: sdg explain {path}   then   sdg run {path} --out out/{path.stem}")


@app.command()
def schema():
    """Print the JSON Schema of the scenario format (for editor autocompletion and tools)."""
    import json

    from .spec import ScenarioSpec

    typer.echo(json.dumps(ScenarioSpec.model_json_schema(), indent=2))


@app.command()
def graph(
    scenario: Path = typer.Argument(..., help="Scenario YAML file"),
    format: GraphFormat = typer.Option(GraphFormat.mermaid, "--format", "-f", help="mermaid or dot"),
):
    """Print the diagram (Mermaid or Graphviz DOT): hidden factors, measurements and their connections."""
    from .graph import to_dot, to_mermaid

    sc = _load(scenario)
    typer.echo(to_mermaid(sc.compiled) if format == GraphFormat.mermaid else to_dot(sc.compiled), nl=False)


@app.command()
def run(
    scenario: Path = typer.Argument(..., help="Scenario YAML file"),
    out: Path = typer.Option(..., "--out", "-o", help="Output directory"),
    participants: int | None = typer.Option(None, min=1, help="Override population.participants"),
    sessions: int | None = typer.Option(None, min=1, help="Override population.sessions_per_participant"),
    seed: int = typer.Option(42, min=0, help="Random seed (same seed = same data)"),
    jobs: int = typer.Option(-1, help="Worker processes; -1 = all cores but one"),
    param: list[str] | None = typer.Option(None, "--param", "-p", help="Override a param: NAME=VALUE (repeatable)"),
    save_raw: int = typer.Option(0, "--save-raw", min=0, help="Also save the first K raw sessions"),
    csv: bool = typer.Option(False, "--csv", help="Also write CSV copies"),
):
    """Simulate participants x sessions and write features, truth, manifest (and raw sessions on request)."""
    from .runner import resolve_jobs, simulate

    sc = _load(scenario, param)
    pop = sc.spec.population
    n_p = participants if participants is not None else pop.participants
    n_s = sessions if sessions is not None else pop.sessions_per_participant
    typer.echo(f"scenario {sc.name}: {n_p} participants x {n_s} sessions, seed {seed}, jobs {resolve_jobs(jobs)}")
    t0 = time.perf_counter()
    last = [0.0]

    def progress(done, total):
        now = time.perf_counter()
        if done == total or now - last[0] > 0.5:
            last[0] = now
            pct = 100 * done / max(total, 1)
            sys.stderr.write(f"\r  participants {done}/{total} ({pct:5.1f}%)  {now - t0:6.1f}s")
            sys.stderr.flush()

    try:
        df = simulate(sc, n_p, n_s, seed=seed, jobs=jobs, out=out, save_raw=save_raw, csv=csv, progress=progress)
    except OSError as e:
        sys.stderr.write("\n")
        typer.secho(f"could not write outputs to {out}: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from None
    sys.stderr.write("\n")
    dt = time.perf_counter() - t0
    feats = sc.compiled.feature_names()
    typer.echo(f"done in {dt:.1f}s: {len(df)} sessions, {len(feats)} features -> {out}")
    typer.echo(f"Next: sdg train {out}")
    w = df.attrs.get("warnings")
    if w:
        typer.secho("warnings (invalid values clipped):", fg=typer.colors.YELLOW)
        for k, v in sorted(w.items()):
            typer.echo(f"  {v:>8}  {k}")


def _stages_for(target: Path, scenario: Path | None):
    """Find the features file and the stage cut-offs for `sdg train`."""
    features = target / "features.parquet" if target.is_dir() else target
    if not features.exists():
        typer.secho(f"no features file found at {features}. Pass a folder made by `sdg run` or `sdg features` "
                    "(it contains features.parquet), or the features file itself.", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    scen = scenario or features.parent / "scenario.resolved.yaml"
    if not scen.exists():
        typer.secho(f"can't find the scenario for {features}; pass --scenario", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    return features, _load(scen).compiled.stages


@app.command()
def train(
    target: Path = typer.Argument(..., help="An output folder from `sdg run`/`sdg features`, or a features file"),
    scenario: Path | None = typer.Option(None, help="Scenario YAML (default: scenario.resolved.yaml in the folder)"),
    level: str = typer.Option("session", help="session (one row per session) or participant (sessions averaged)"),
    folds: int = typer.Option(5, min=2, help="Cross-validation folds (always grouped by participant)"),
    plot: bool = typer.Option(True, help="Also save pred_vs_true.png"),
):
    """Train and evaluate the regression; print a plain summary and save metrics.json next to the features."""
    from .ml import format_report, train_and_save

    if level not in ("session", "participant"):
        typer.secho("--level must be 'session' or 'participant'", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    features, stages = _stages_for(target, scenario)
    try:
        res = train_and_save(features, stages, level=level, folds=folds, plot=plot)
    except (ValueError, ImportError) as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from None
    typer.echo(format_report(res))
    typer.echo("\nwrote " + " and ".join(res["written"]))


@app.command()
def features(
    sessions_table: Path = typer.Argument(..., help="sessions.csv describing your recordings (see docs/real-data.md)"),
    scenario: Path = typer.Option(..., help="Scenario YAML that names the measurements and features"),
    out: Path = typer.Option(..., "--out", "-o", help="Output folder (then: sdg train OUT)"),
    csv: bool = typer.Option(False, "--csv", help="Also write features.csv"),
):
    """Compute the feature table from REAL recordings, in the same format as a simulated run."""
    from .realdata import RealDataError, features_from_recordings

    sc = _load(scenario)
    try:
        df = features_from_recordings(sc, sessions_table, out=out, csv=csv)
    except RealDataError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from None
    n_lab = int(df["label"].notna().sum())
    typer.echo(f"{len(df)} sessions from {df['participant_id'].nunique()} participants -> {out / 'features.parquet'}")
    typer.echo(f"{n_lab} sessions have a target value" + (f". Next: sdg train {out}" if n_lab else " (add a 'label' column to train)."))


@app.command()
def export(
    scenario: Path = typer.Argument(..., help="Scenario YAML file"),
    out: Path = typer.Option(..., "--out", "-o", help="Output folder"),
    participants: int = typer.Option(40, min=1, help="How many example participants (30+ to train meaningfully)"),
    sessions: int = typer.Option(2, min=1, help="Sessions per participant"),
    seed: int = typer.Option(42, min=0),
):
    """Write simulated sessions as plain CSV tables in the layout real recordings should use (a template)."""
    from .realdata import export_example

    sc = _load(scenario)
    path = export_example(sc, out, participants=participants, sessions=sessions, seed=seed)
    typer.echo(f"wrote {path} and {participants * sessions} sessions under {out / 'sessions'}")
    if participants < 30:
        typer.secho(f"note: {participants} participants is enough to see the layout but too few to train on "
                    "meaningfully (use 30+).", fg=typer.colors.YELLOW)
    typer.echo(f"Try it: sdg features {path} --scenario {scenario} --out {out / 'features'}")


@app.command()
def bench(
    scenario: Path = typer.Argument(..., help="Scenario YAML file"),
    sessions: int = typer.Option(20, min=1, help="Sessions to time on one core"),
    jobs: int = typer.Option(-1, help="Worker count used for the parallel estimate"),
):
    """Single-core seconds per session and frames/s, plus a parallel estimate for the default population."""
    from .runner import bench as run_bench

    sc = _load(scenario)
    r = run_bench(sc, sessions=sessions, jobs=jobs)
    typer.echo(f"single core: {r['sec_per_session'] * 1000:.1f} ms/session (mean {r['mean_session_min']:.1f} min), "
               f"{r['frames_per_sec'] / 1e6:.2f} M frames/s")
    typer.echo(f"one 30-minute session: {r['sec_per_30min_session']:.3f} s")
    typer.echo(f"default population {r['population']} (~{r['est_frames'] / 1e6:.0f} M frames) "
               f"on {r['jobs']} workers: ~{r['est_seconds_parallel']:.1f} s (estimate)")


if __name__ == "__main__":  # pragma: no cover
    app()
