"""Step 4: Generate a full synthetic dataset with progress feedback, warnings, feature checks, and distributions."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import spearmanr

from gui.charts import feature_by_stage_chart, label_histogram_chart, stage_distribution_chart
from gui.state import (
    PROJECT_ROOT,
    apply_scenario_overrides,
    current_run_signature,
    dataset_provenance_caption,
    live_dataset_mismatches,
    pluralise,
    rel_label,
    show_error,
)
from sdg import Scenario, simulate
from sdg.io import META_COLUMNS, list_raw_sessions
from sdg.ml import feature_columns
from sdg.runner import resolve_jobs
from sdg.validate import CompiledScenario

LARGE_RUN_SESSION_THRESHOLD = 100_000
LARGE_CSV_ROW_THRESHOLD = 10_000


def _resolve_out_path(raw_path: str) -> Path:
    p = Path(raw_path.strip() or "out/gui_run")
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def resolve_output_dir(
    raw_path: str,
    keep_previous: bool = False,
    timestamp: str | None = None,
) -> Path:
    """Resolve the output folder, appending a timestamped subfolder when ``keep_previous`` is enabled."""
    base = _resolve_out_path(raw_path)
    if not keep_previous:
        return base
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    return base / stamp


def existing_dataset_warning(target_dir: Path) -> str | None:
    """Return a plain-English overwrite warning if ``target_dir / 'features.parquet'`` already exists."""
    features_file = target_dir / "features.parquet"
    if not features_file.exists():
        return None

    details: list[str] = []
    manifest_path = target_dir / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = None
        if isinstance(manifest, dict):
            scenario = manifest.get("scenario")
            if manifest.get("source") == "real recordings":
                details.append(f"real recordings ({scenario})" if scenario else "real recordings")
            elif scenario:
                details.append(f"scenario `{scenario}`")

            p = manifest.get("participants")
            s = manifest.get("sessions_per_participant")
            rows = manifest.get("rows")
            if p is not None and s is not None:
                details.append(f"{int(p):,}×{int(s):,} ({int(rows):,} rows)" if rows is not None else f"{int(p):,}×{int(s):,}")
            elif rows is not None:
                details.append(f"{int(rows):,} rows")

            if manifest.get("seed") is not None:
                details.append(f"seed {int(manifest['seed'])}")

            params = manifest.get("params")
            if isinstance(params, dict) and params:
                params_txt = ", ".join(f"{k}={float(v):g}" for k, v in params.items())
                details.append(f"knobs: {params_txt}")

    meta_note = f" ({' · '.join(details)})" if details else ""
    return (
        f"Existing dataset in `{rel_label(target_dir)}`{meta_note} will be overwritten if you run now. "
        "Enable **Keep previous run** or choose a different output folder to keep both."
    )


def _approx_session_minutes(sc: Scenario) -> float:
    spec = sc.spec.population.session_minutes
    params = spec.params
    try:
        if spec.dist == "uniform":
            return 0.5 * (float(params["low"]) + float(params["high"]))
        if spec.dist == "normal":
            return max(1.0, float(params["mean"]))
        if spec.dist == "constant":
            return max(1.0, float(params["value"]))
    except (KeyError, TypeError, ValueError):
        pass
    return 20.0


def estimate_run_resources(
    sc: Scenario,
    cs: CompiledScenario,
    n_participants: int,
    n_sessions: int,
    jobs: int,
    current_dataset: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Estimate runtime and Parquet size for a planned simulation run."""
    total_sessions = int(n_participants) * int(n_sessions)
    calibrated = False
    est_seconds: float | None = None

    if isinstance(current_dataset, dict):
        prev_df = current_dataset.get("df")
        prev_manifest = current_dataset.get("manifest") if isinstance(current_dataset.get("manifest"), dict) else {}
        prev_timings = prev_manifest.get("timings_s") or current_dataset.get("timings_s") or {}
        prev_scenario = (
            (current_dataset.get("provenance") or {}).get("scenario_name")
            or prev_manifest.get("scenario")
            or current_dataset.get("scenario_name")
        )
        prev_sim_s = prev_timings.get("simulate") or prev_timings.get("total")
        if (
            prev_scenario == sc.name
            and isinstance(prev_df, pd.DataFrame)
            and len(prev_df) > 0
            and prev_sim_s is not None
            and float(prev_sim_s) > 0
        ):
            est_seconds = float(prev_sim_s) * (total_sessions / len(prev_df))
            calibrated = True

    if est_seconds is None:
        avg_min = _approx_session_minutes(sc)
        frames_per_session = avg_min * 60.0 * float(cs.clock_hz)
        n_workers = resolve_jobs(int(jobs))
        eff_workers = max(1.0, 0.75 * n_workers)
        est_seconds = max(0.1, (total_sessions * frames_per_session) / (2.5e6 * eff_workers))

    n_cols = len(META_COLUMNS) + len(cs.truth_blocks) + len(cs.feature_names())
    est_mb = max(0.01, (total_sessions * n_cols * 8 + 8192) / (1024 * 1024))
    return {
        "total_sessions": total_sessions,
        "est_seconds": float(est_seconds),
        "est_mb": float(est_mb),
        "calibrated": calibrated,
        "large_run": total_sessions > LARGE_RUN_SESSION_THRESHOLD,
    }


def _format_duration(seconds: float) -> str:
    if seconds < 1.0:
        return "< 1 s"
    if seconds < 90.0:
        return f"≈ {seconds:.0f} s"
    return f"≈ {seconds / 60.0:.1f} min"


def _format_size(mb: float) -> str:
    if mb < 0.1:
        return "< 0.1 MB"
    if mb < 10.0:
        return f"≈ {mb:.1f} MB"
    return f"≈ {mb:.0f} MB"


def format_progress_text(
    done: int,
    total: int,
    elapsed_s: float,
    unit_plural: str = "participants",
) -> str:
    """Format progress bar text with a live remaining-time estimate."""
    if done <= 0:
        return f"Simulating 0 of {total:,} {unit_plural}…"
    if done >= total:
        return f"Simulated {total:,} of {total:,} {unit_plural} · finishing up…"
    if elapsed_s > 0.0:
        rem_s = max(0.0, elapsed_s * (total - done) / done)
        eta = "< 1 s left" if rem_s < 1.0 else (f"≈ {rem_s:.0f} s left" if rem_s < 90.0 else f"≈ {rem_s / 60.0:.1f} min left")
        return f"Simulated {done:,} of {total:,} {unit_plural} · {eta}"
    return f"Simulated {done:,} of {total:,} {unit_plural}…"


def build_feature_check_table(df: pd.DataFrame) -> pd.DataFrame:
    """Summarise model features: missing %, constant flag, and Spearman ρ with the target."""
    feat_cols = feature_columns(df)
    has_label = "label" in df.columns
    y_all = pd.to_numeric(df["label"], errors="coerce").to_numpy(dtype=float) if has_label else None
    n_rows = len(df)

    rows: list[dict[str, Any]] = []
    for col in feat_cols:
        s = pd.to_numeric(df[col], errors="coerce")
        missing_pct = float(100.0 * s.isna().mean()) if n_rows > 0 else 0.0
        is_constant = bool(s.nunique(dropna=True) <= 1)

        rho = float("nan")
        if y_all is not None and not is_constant:
            x = s.to_numpy(dtype=float)
            valid = np.isfinite(x) & np.isfinite(y_all)
            if int(valid.sum()) >= 3:
                xv = x[valid]
                yv = y_all[valid]
                if np.unique(xv).size > 1 and np.unique(yv).size > 1:
                    stat = spearmanr(xv, yv).statistic
                    rho = float(stat) if np.isfinite(stat) else float("nan")

        rows.append(
            {
                "Feature": col,
                "Missing %": round(missing_pct, 1),
                "Constant?": is_constant,
                "Spearman ρ with target": round(rho, 3) if np.isfinite(rho) else float("nan"),
            }
        )

    out = pd.DataFrame(
        rows,
        columns=["Feature", "Missing %", "Constant?", "Spearman ρ with target"],
    )
    if not out.empty:
        out["_abs_rho"] = out["Spearman ρ with target"].abs()
        out = (
            out.sort_values(by=["_abs_rho", "Feature"], ascending=[False, True], na_position="last")
            .drop(columns=["_abs_rho"])
            .reset_index(drop=True)
        )
    return out


def render_generate_tab(
    sc: Scenario | None,
    cs: CompiledScenario | None,
    issues: list[tuple[str, str]],
) -> None:
    st.header("4. Generate dataset")
    if sc is None or cs is None or issues:
        st.warning("Fix the scenario validation issues in **1. Scenario** before generating a dataset.")
        return

    unit_singular = sc.spec.population.unit_label
    unit_plural = pluralise(unit_singular)
    session_singular = sc.spec.population.session_label
    session_plural = pluralise(session_singular)

    st.markdown(
        f"Simulate the full population of {unit_plural} and {session_plural}, add sensor noise to every measurement, "
        f"summarise each {session_singular} into one row of features, and save the dataset to disk. "
        f"{unit_plural.capitalize()}, {session_plural} and seed are shared with Step 2."
    )

    overrides: dict[str, float] = st.session_state.get("param_overrides", {})
    validated_yaml: str = st.session_state.get("validated_yaml", "")
    cpu_count = os.cpu_count() or 1

    # Sync population, seed, and export preferences persistently across step switches
    cur_p = int(st.session_state.get("pop_participants", sc.spec.population.participants))
    cur_s = int(st.session_state.get("pop_sessions", sc.spec.population.sessions_per_participant))
    cur_seed = int(st.session_state.get("seed", 42))
    cur_jobs = int(st.session_state.get("gen_jobs", -1))
    cur_jobs = max(-cpu_count, min(cpu_count, cur_jobs))
    cur_raw = int(st.session_state.get("gen_save_raw", 3))
    cur_csv = bool(st.session_state.get("gen_write_csv", False))
    cur_keep = bool(st.session_state.get("gen_keep_previous_val", False))
    cur_out = str(st.session_state.get("gen_out_dir", f"out/gui_{sc.name}"))

    if st.session_state.get("gen_participants_input") != cur_p:
        st.session_state["gen_participants_input"] = cur_p
    if st.session_state.get("gen_sessions_input") != cur_s:
        st.session_state["gen_sessions_input"] = cur_s
    if st.session_state.get("gen_seed_input") != cur_seed:
        st.session_state["gen_seed_input"] = cur_seed
    if st.session_state.get("gen_jobs_input") != cur_jobs:
        st.session_state["gen_jobs_input"] = cur_jobs
    if st.session_state.get("gen_save_raw_input") != cur_raw:
        st.session_state["gen_save_raw_input"] = cur_raw
    if st.session_state.get("gen_write_csv_input") != cur_csv:
        st.session_state["gen_write_csv_input"] = cur_csv
    if st.session_state.get("gen_keep_previous") != cur_keep:
        st.session_state["gen_keep_previous"] = cur_keep
    if st.session_state.get("gen_out_dir_input") != cur_out:
        st.session_state["gen_out_dir_input"] = cur_out

    def _sync_gen_participants() -> None:
        st.session_state["pop_participants"] = int(st.session_state["gen_participants_input"])

    def _sync_gen_sessions() -> None:
        st.session_state["pop_sessions"] = int(st.session_state["gen_sessions_input"])

    def _sync_gen_seed() -> None:
        st.session_state["seed"] = int(st.session_state["gen_seed_input"])

    def _sync_gen_jobs() -> None:
        st.session_state["gen_jobs"] = int(st.session_state["gen_jobs_input"])

    def _sync_gen_raw() -> None:
        st.session_state["gen_save_raw"] = int(st.session_state["gen_save_raw_input"])

    def _sync_gen_csv() -> None:
        st.session_state["gen_write_csv"] = bool(st.session_state["gen_write_csv_input"])

    def _sync_gen_keep() -> None:
        st.session_state["gen_keep_previous_val"] = bool(st.session_state["gen_keep_previous"])

    def _sync_gen_out() -> None:
        st.session_state["gen_out_dir"] = str(st.session_state["gen_out_dir_input"])

    current = st.session_state.get("dataset") or {}

    with st.container(border=True):
        st.subheader("Next run")

        o1, o2 = st.columns([2.8, 1.4], vertical_alignment="bottom")
        with o1:
            out_str = st.text_input(
                "Output folder",
                key="gen_out_dir_input",
                on_change=_sync_gen_out,
                help="Relative paths are created inside the project folder (default under out/).",
            )
            st.session_state["gen_out_dir"] = out_str
        with o2:
            keep_previous = st.toggle(
                "Keep previous run",
                key="gen_keep_previous",
                on_change=_sync_gen_keep,
                help="Write into a timestamped subfolder (<output folder>/YYYYmmdd-HHMMSS) so earlier runs stay untouched.",
            )

        opts_summary = (
            f"Population, seed & export options ({cur_p:,} × {cur_s} · seed {cur_seed}"
            + (f" · {cur_raw} raw" if cur_raw else "")
            + (" · +CSV" if cur_csv else "")
            + ")"
        )
        with st.expander(opts_summary, expanded=False):
            c1, c2, c3, c4 = st.columns([1.0, 1.1, 1.4, 1.0])
            with c1:
                n_participants = int(
                    st.number_input(
                        unit_plural.capitalize(),
                        min_value=2,
                        max_value=50000,
                        step=10,
                        key="gen_participants_input",
                        on_change=_sync_gen_participants,
                    )
                )
                st.session_state["pop_participants"] = n_participants
            with c2:
                n_sessions = int(
                    st.number_input(
                        f"{session_plural.capitalize()} per {unit_singular}",
                        min_value=1,
                        max_value=100,
                        step=1,
                        key="gen_sessions_input",
                        on_change=_sync_gen_sessions,
                    )
                )
                st.session_state["pop_sessions"] = n_sessions
            with c3:
                seed = int(
                    st.number_input(
                        "Random seed",
                        min_value=0,
                        max_value=2_147_483_647,
                        step=1,
                        key="gen_seed_input",
                        on_change=_sync_gen_seed,
                        help="The same seed and settings always reproduce exactly the same dataset.",
                    )
                )
                st.session_state["seed"] = seed
            with c4:
                jobs = int(
                    st.number_input(
                        "CPU workers",
                        min_value=-cpu_count,
                        max_value=cpu_count,
                        step=1,
                        key="gen_jobs_input",
                        on_change=_sync_gen_jobs,
                        help="How many processes to simulate with. -1 uses all cores but one; 1 uses a single core. The "
                             "result is the same either way.",
                    )
                )
                st.session_state["gen_jobs"] = jobs

            e1, e2, _ = st.columns([1.3, 1.3, 2.0], vertical_alignment="center")
            with e1:
                save_raw = int(
                    st.number_input(
                        "Save sample recordings",
                        min_value=0,
                        max_value=50,
                        step=1,
                        key="gen_save_raw_input",
                        on_change=_sync_gen_raw,
                        help="Also save the full recordings of the first few sessions in raw/, to inspect later "
                             "(Step 3 → Summary features → Browse saved session recordings).",
                    )
                )
                st.session_state["gen_save_raw"] = save_raw
            with e2:
                write_csv = st.checkbox(
                    "Also save CSV files",
                    key="gen_write_csv_input",
                    on_change=_sync_gen_csv,
                    help="Write CSV copies next to the Parquet files, e.g. for Excel or R.",
                )
                st.session_state["gen_write_csv"] = write_csv

        active_mods = [
            f"**{k}** = {overrides[k]:g}"
            for k, v in sc.params.items()
            if k in overrides and abs(overrides[k] - v) > 1e-9
        ]
        mod_text = " · changed knobs: " + ", ".join(active_mods) if active_mods else " · default knobs"
        est = estimate_run_resources(sc, cs, n_participants, n_sessions, jobs, current_dataset=current)
        est_note = (
            f" · est. {_format_duration(est['est_seconds'])}"
            f"{' (from last run)' if est['calibrated'] else ''}, {_format_size(est['est_mb'])} Parquet"
        )

        base_dir = _resolve_out_path(out_str)
        preview_dir = resolve_output_dir(out_str, keep_previous=keep_previous)
        dest_text = (
            f"`{rel_label(base_dir)}/<YYYYmmdd-HHMMSS>` (e.g. `{rel_label(preview_dir)}`)"
            if keep_previous
            else f"`{rel_label(base_dir)}`"
        )
        st.caption(
            f"Next run: **{est['total_sessions']:,} {session_plural}** "
            f"({n_participants:,} {unit_plural} × {n_sessions} {session_plural}, seed {seed}){mod_text}{est_note} · "
            f"saves to {dest_text}."
        )

        if est["large_run"]:
            st.warning(
                f"Large run: **{est['total_sessions']:,} {session_plural}** "
                f"(estimated {_format_duration(est['est_seconds'])}, {_format_size(est['est_mb'])}). "
                "Consider testing with a smaller population first.",
                icon=":material/warning:",
            )

        if not keep_previous:
            overwrite_msg = existing_dataset_warning(base_dir)
            if overwrite_msg:
                st.warning(overwrite_msg, icon=":material/warning:")

        run_clicked = st.button("Generate dataset", type="primary", icon=":material/play_arrow:")

    if run_clicked:
        eff_sc, eff_cs, err = apply_scenario_overrides(
            sc, overrides, participants=n_participants, sessions=n_sessions
        )
        if err or eff_sc is None or eff_cs is None:
            st.error("The scenario could not be prepared: " + "; ".join(m for _, m in err))
        else:
            out_path = resolve_output_dir(out_str, keep_previous=keep_previous)
            progress_bar = st.progress(0.0, text=format_progress_text(0, n_participants, 0.0, unit_plural))
            t_start = time.perf_counter()

            def _on_progress(done: int, total: int) -> None:
                frac = min(1.0, done / max(1, total))
                elapsed = time.perf_counter() - t_start
                progress_bar.progress(frac, text=format_progress_text(done, total, elapsed, unit_plural))

            try:
                df = simulate(
                    eff_sc,
                    participants=n_participants,
                    sessions=n_sessions,
                    seed=seed,
                    jobs=jobs,
                    out=out_path,
                    save_raw=save_raw,
                    csv=write_csv,
                    progress=_on_progress,
                )
            except OSError as exc:
                progress_bar.empty()
                st.error(f"Could not write to `{out_path}`: {exc}. Check the output folder.", icon=":material/error:")
                st.stop()
            except Exception as exc:
                progress_bar.empty()
                show_error("Generating the dataset failed.", exc)
                st.stop()
            total_wall_s = time.perf_counter() - t_start
            progress_bar.empty()

            manifest_path = out_path / "manifest.json"
            manifest = (
                json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest_path.exists()
                else None
            )
            raw_dir = out_path / "raw"
            raw_sessions = list_raw_sessions(raw_dir) if raw_dir.exists() else []
            timings_s = (manifest or {}).get("timings_s") or {"simulate": round(total_wall_s, 3), "total": round(total_wall_s, 3)}
            provenance = current_run_signature(
                validated_yaml,
                eff_sc,
                seed,
                participants=n_participants,
                sessions=n_sessions,
            )

            st.session_state["dataset"] = {
                "df": df,
                "features_path": out_path / "features.parquet",
                "out_dir": out_path,
                "manifest": manifest,
                "provenance": provenance,
                "timings_s": timings_s,
                "stages": list(eff_cs.stages),
                "stages_source": "generated scenario",
                "label_node": eff_cs.label_node,
                "scenario_name": eff_sc.name,
                "warnings": (manifest or {}).get("warnings") or df.attrs.get("warnings") or {},
                "raw_dir": raw_dir if raw_dir.exists() else None,
                "raw_sessions": raw_sessions,
                "is_quick_demo": False,
            }
            # rerun so the sidebar's checklist sees the new dataset; the notice survives the rerun
            st.session_state["_gen_notice"] = f"Generated {len(df):,} {session_plural} and saved them to `{rel_label(out_path)}`."
            st.rerun()

    notice = st.session_state.pop("_gen_notice", None)
    if notice:
        st.success(notice, icon=":material/check_circle:")

    # ---- Results display ----------------------------------------------------
    dataset = st.session_state.get("dataset")
    if dataset is None:
        st.info("Nothing generated yet. Click **Generate dataset**, or open a saved dataset in Step 5.")
        return

    st.divider()
    df: pd.DataFrame = dataset["df"]
    manifest: dict | None = dataset.get("manifest")
    warnings_dict: dict[str, int] = dataset.get("warnings") or {}
    stages = dataset.get("stages") or []
    label_node = dataset.get("label_node") or "target"

    hdr_l, hdr_r = st.columns([3.5, 1.5], vertical_alignment="center")
    demo_tag = " (quick demo)" if dataset.get("is_quick_demo") else ""
    hdr_l.subheader(f"Dataset: {dataset.get('scenario_name', 'dataset')}{demo_tag}")
    hdr_r.button(
        "Continue to Train & evaluate",
        icon=":material/arrow_forward:",
        width="stretch",
        on_click=lambda: st.session_state.__setitem__("active_step", "Train & evaluate"),
    )

    prov_caption = dataset_provenance_caption(dataset)
    if prov_caption:
        st.caption(f"Produced by: {prov_caption}")

    diffs = live_dataset_mismatches(sc, dataset)
    if diffs:
        st.warning(
            "Settings changed since this dataset was generated: "
            + "; ".join(diffs)
            + ". Click **Generate dataset** above to update it.",
            icon=":material/warning:",
        )
    elif dataset.get("is_quick_demo"):
        dp = dataset.get("demo_participants")
        ds = dataset.get("demo_sessions")
        if dp and ds and (int(dp), int(ds)) != (n_participants, n_sessions):
            st.info(
                f"Currently showing the in-memory quick demo ({dp}×{ds}). Click **Generate dataset** above "
                f"to simulate and save the full {n_participants:,}×{n_sessions} population.",
                icon=":material/info:",
            )

    # Manifest & timing cards
    timings = (manifest or {}).get("timings_s") or dataset.get("timings_s") or {}
    frames = manifest.get("frames_simulated") if manifest else None
    feat_cols = feature_columns(df)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(session_plural.capitalize(), f"{len(df):,}")
    m2.metric(unit_plural.capitalize(), f"{df['participant_id'].nunique():,}")
    m3.metric("Summary features", str(len(feat_cols)))
    m4.metric(
        "Readings simulated",
        f"{frames / 1e6:.1f} M" if frames and frames >= 1e6 else (f"{frames:,}" if frames else "—"),
        help=f"{frames:,} readings in total." if frames else None,
    )
    m5.metric(
        "Time taken",
        f"{timings.get('total', timings.get('simulate', 0)):.1f} s" if timings else "—",
        help=f"Simulation: {timings.get('simulate', 0):.2f} s." if timings else None,
    )

    # Warnings
    if warnings_dict:
        warn_lines = "\n".join(f"- **{k}**: {v:,} occurrence(s)" for k, v in sorted(warnings_dict.items()))
        st.warning(
            "**Some simulated values were out of range and were clipped.** This is usually harmless; "
            f"many clips can mean a formula produces impossible values.\n{warn_lines}"
        )
    else:
        st.caption(":material/check: No values needed clipping.")

    tab_dist, tab_check, tab_data = st.tabs(
        [
            "Distributions",
            f"Feature check ({len(feat_cols)})",
            "Data & export",
        ]
    )

    with tab_dist:
        if "label" in df.columns and df["label"].notna().any():
            st.subheader("Target & stage distribution")
            d1, d2 = st.columns(2)
            with d1:
                st.altair_chart(label_histogram_chart(df, stages, label_node), width="stretch")
            with d2:
                if "stage" in df.columns and df["stage"].notna().any():
                    stage_names = [s for s, _ in stages] if stages else None
                    st.altair_chart(stage_distribution_chart(df, stage_names), width="stretch")
                else:
                    st.caption("No stage assignments in this dataset.")
        else:
            st.caption("No target (`label`) values in this dataset, so target and stage distributions are omitted.")

    with tab_check:
        if feat_cols:
            st.subheader("Feature check")
            check_df = build_feature_check_table(df)
            n_const = int(check_df["Constant?"].sum())
            const_note = f" ({n_const} constant feature(s) will be skipped during training.)" if n_const else ""
            st.caption(
                f"Quick check of all {len(feat_cols)} model features before training: missing share, whether a feature "
                f"never varies, and monotonic correlation (Spearman ρ) with the target (`{label_node}`).{const_note}"
            )
            st.dataframe(
                check_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Missing %": st.column_config.NumberColumn("Missing %", format="%.1f%%"),
                    "Spearman ρ with target": st.column_config.NumberColumn("Spearman ρ with target", format="%+.3f"),
                },
            )
            if "stage" in df.columns and not check_df.empty:
                ordered_features = check_df["Feature"].tolist()
                selected_feat = st.selectbox(
                    "Inspect feature across stages",
                    options=ordered_features,
                    index=0,
                    key="gen_feature_check_select",
                    help="Defaults to the feature with the strongest monotonic relationship (|Spearman ρ|) with the target.",
                )
                stage_order = [s for s, _ in stages] if stages else None
                st.altair_chart(
                    feature_by_stage_chart(df, selected_feat, stages=stage_order),
                    width="stretch",
                )
        else:
            st.info("No model feature columns found in this dataset.")

    with tab_data:
        st.subheader("Dataset preview")
        truth_cols = [c for c in df.columns if c.startswith("truth__")]
        st.caption(
            f"One row per {session_singular}. Columns: {len([c for c in META_COLUMNS if c in df.columns])} session details · "
            f"{len(truth_cols)} hidden true values (`truth__*`, for checking only) · {len(feat_cols)} model features. "
            f"Showing the first {min(200, len(df)):,} of {len(df):,} rows."
        )
        st.dataframe(df.head(200), hide_index=True, width="stretch")

        dl_col, info_col = st.columns([1.8, 4.2], vertical_alignment="center")
        if len(df) <= LARGE_CSV_ROW_THRESHOLD:
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            dl_col.download_button(
                "Download features CSV",
                icon=":material/download:",
                data=csv_bytes,
                file_name=f"{dataset.get('scenario_name', 'sdg')}_features.csv",
                mime="text/csv",
                width="stretch",
            )
        else:
            feat_path = dataset.get("features_path")
            if feat_path:
                csv_disk = Path(feat_path).with_suffix(".csv")
                disk_hint = (
                    f"Saved on disk at `{rel_label(Path(feat_path))}`"
                    + (f" and `{rel_label(csv_disk)}`." if csv_disk.exists() else ".")
                )
            else:
                disk_hint = f"Table has {len(df):,} rows; CSV export is generated on demand."
            info_col.caption(disk_hint)
            if dl_col.button("Prepare CSV download", icon=":material/download:", width="stretch", key="btn_prepare_csv"):
                csv_bytes = df.to_csv(index=False).encode("utf-8")
                dl_col.download_button(
                    "Download features CSV",
                    icon=":material/download:",
                    data=csv_bytes,
                    file_name=f"{dataset.get('scenario_name', 'sdg')}_features.csv",
                    mime="text/csv",
                    width="stretch",
                )

        if manifest is not None:
            with st.expander("Run details & saved files", expanded=False):
                st.caption(f"Output folder: `{rel_label(Path(dataset['out_dir']))}`" if dataset.get("out_dir") else "")
                raw_sessions = dataset.get("raw_sessions") or []
                if raw_sessions:
                    st.caption(
                        f"Saved sample recordings ({len(raw_sessions)}): "
                        + ", ".join(f"p{p:04d}_s{s:02d}" for p, s in raw_sessions[:12])
                        + (" ..." if len(raw_sessions) > 12 else "")
                    )
                st.json(manifest)
