"""Step 5: Model evaluation, plain-English headline, visualisations, and run comparison."""

from __future__ import annotations

import json
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from gui.charts import (
    coefficients_bar_chart,
    confusion_matrix_chart,
    pred_vs_true_chart,
)
from gui.state import (
    PROJECT_ROOT,
    cached_train_evaluate,
    dataset_provenance_caption,
    list_saved_datasets,
    live_dataset_mismatches,
    load_dataset_bundle,
    rel_label,
    set_active_dataset,
    show_error,
)
from sdg import Scenario
from sdg.ml import feature_columns, format_report, score_band
from sdg.validate import CompiledScenario

MODEL_LABELS = {
    "ridge": "Ridge regression",
    "linear": "Linear regression",
    "baseline_mean": "Average-only baseline",
}


def baseline_error_reduction(model_mae: float, baseline_mae: float) -> tuple[float | None, str]:
    """Return ``(fraction_lower, display_text)`` comparing a model's MAE against the baseline MAE."""
    if not np.isfinite(model_mae) or not np.isfinite(baseline_mae) or baseline_mae <= 0:
        return None, "—"
    reduction = 1.0 - (float(model_mae) / float(baseline_mae))
    pct = round(100.0 * reduction)
    if pct > 0:
        return reduction, f"{pct}% lower error"
    if pct == 0:
        return reduction, "same as average"
    return reduction, f"{abs(pct)}% worse than average"


def _present_stage_count(res: dict[str, Any]) -> int:
    """Count stages actually present in ``y_true`` so chance balanced accuracy is accurate."""
    pred = res.get("predictions")
    if isinstance(pred, pd.DataFrame) and "stage" in pred.columns and not pred.empty:
        n_present = int(pred["stage"].dropna().nunique())
        if n_present > 0:
            return n_present

    confusion = res.get("confusion")
    if isinstance(confusion, dict) and confusion:
        matrix = confusion.get("ridge") or next(iter(confusion.values()))
        if isinstance(matrix, list) and matrix:
            n_present = sum(1 for row in matrix if sum(row) > 0)
            if n_present > 0:
                return n_present

    return len(res.get("stages") or [])


def results_headline_details(
    res: dict[str, Any],
    label_node: str,
    model_name: str = "ridge",
    *,
    is_real_data: bool = False,
) -> tuple[str, list[str]]:
    """Return a plain-English headline and ALL applicable caveat notes as a list."""
    metrics = res["metrics"]
    m = metrics[model_name]
    r2 = float(m["r2_mean"])
    bal_pct = round(100.0 * float(m["balanced_accuracy"]))
    unit = "sessions" if res["level"] == "session" else "participants"

    n_total_stages = len(res.get("stages") or [])
    n_present_stages = _present_stage_count(res)
    chance = f"; guessing would give {round(100 / n_present_stages)}%" if n_present_stages else ""

    model_label = MODEL_LABELS.get(model_name, model_name)
    phrase, band = score_band(r2)
    band_phrase = "with very high accuracy" if band == "very_high" else phrase

    vs_base_sentence = ""
    if model_name != "baseline_mean" and "mae_mean" in m and "baseline_mean" in metrics:
        base_mae = metrics["baseline_mean"].get("mae_mean")
        if base_mae is not None:
            reduction, vs_txt = baseline_error_reduction(float(m["mae_mean"]), float(base_mae))
            if reduction is not None:
                if reduction > 0:
                    vs_base_sentence = f" Average error is **{vs_txt}** than the average-only baseline."
                elif round(100.0 * reduction) == 0:
                    vs_base_sentence = " Average error is the **same as guessing the average**."
                else:
                    vs_base_sentence = f" Average error is **{vs_txt}**."

    if model_name == "baseline_mean":
        mae_part = f", MAE = {float(m['mae_mean']):.3f}" if "mae_mean" in m else ""
        headline = (
            f"**{model_label}** always guesses the training average for **{label_node}**: "
            f"**R² = {r2:.2f}**{mae_part}. "
            f"It puts **{bal_pct}%** of {unit} in the right stage (balanced accuracy{chance})."
        )
    else:
        headline = (
            f"**{model_label}** predicts **{label_node}** {band_phrase}: **R² = {r2:.2f}** "
            f"(0 = no better than guessing the average, 1 = perfect).{vs_base_sentence} "
            f"It puts **{bal_pct}%** of {unit} in the right stage (balanced accuracy{chance})."
        )

    notes: list[str] = []
    n_part = res.get("n_participants")
    if n_part is not None and n_part < 10:
        notes.append(
            f"Too little data to judge: only {n_part} participants, so these scores are meaningless "
            "(R² can be hugely negative). Use at least 30, ideally 50 or more."
        )
    elif n_part is not None and n_part < 30:
        notes.append(f"Only {n_part} participants: results this small are unreliable; aim for 50 or more.")

    if band == "very_high" and model_name != "baseline_mean":
        if is_real_data:
            notes.append(
                "Very high scores on real recordings warrant a sanity check: verify that no target-derived "
                "information leaked into the features and that participants are not duplicated across IDs."
            )
        else:
            notes.append(
                "Very high scores on synthetic data usually mean the scenario's rules are easy for a model "
                "to pick up, not that real-world data will behave the same way."
            )

    if n_total_stages > 0 and 0 < n_present_stages < n_total_stages:
        notes.append(
            f"Only {n_present_stages} of {n_total_stages} defined stages appear in this dataset, "
            f"so chance balanced accuracy is {round(100 / n_present_stages)}%."
        )

    return headline, notes


def results_headline(
    res: dict[str, Any],
    label_node: str,
    model_name: str = "ridge",
    *,
    is_real_data: bool = False,
) -> tuple[str, str | None]:
    """Return a plain-English headline and combined caveat notes (``None`` when no notes apply).

    Uses the same R² bands and small-data thresholds as ``sdg train`` (``sdg.ml.score_band``).
    """
    headline, notes = results_headline_details(
        res,
        label_node,
        model_name=model_name,
        is_real_data=is_real_data,
    )
    return headline, ("\n\n".join(notes) if notes else None)


def _target_connected_to_measurement(cs: CompiledScenario) -> bool:
    """True if the target node reaches, or shares an ancestor with, at least one observed measurement."""
    children: dict[str, list[str]] = {n: [] for n in cs.nodes}
    parents: dict[str, list[str]] = {n: [] for n in cs.nodes}
    for parent, child in cs.edges:
        if parent in children and child in parents:
            children[parent].append(child)
            parents[child].append(parent)

    observed = set(cs.channels)
    if cs.label_node in observed:
        return True

    # Collect target and all its ancestors; if any of them can reach a measurement, signal can flow.
    ancestors: set[str] = {cs.label_node}
    q: deque[str] = deque([cs.label_node])
    while q:
        cur = q.popleft()
        for p in parents.get(cur, ()):
            if p not in ancestors:
                ancestors.add(p)
                q.append(p)

    seen: set[str] = set(ancestors)
    q_down: deque[str] = deque(ancestors)
    while q_down:
        cur = q_down.popleft()
        if cur in observed:
            return True
        for ch in children.get(cur, ()):
            if ch not in seen:
                seen.add(ch)
                q_down.append(ch)
    return False


def suggested_next_steps(
    res: dict[str, Any],
    *,
    is_real_data: bool = False,
    cs: CompiledScenario | None = None,
    matches_scenario: bool = False,
) -> list[str]:
    """Return concise, domain-agnostic next-step suggestions based on evaluation metrics."""
    metrics = res.get("metrics") or {}
    ridge = metrics.get("ridge") or {}
    linear = metrics.get("linear") or {}
    ridge_r2 = float(ridge.get("r2_mean", float("nan")))
    linear_r2 = float(linear.get("r2_mean", float("nan")))
    _, band = score_band(ridge_r2)
    n_part = res.get("n_participants")
    n_rows = res.get("n_rows")
    n_features = res.get("n_features")

    steps: list[str] = []
    if band in ("poor", "weak"):
        if cs is not None and matches_scenario and not is_real_data and not _target_connected_to_measurement(cs):
            steps.append(
                f"The target `{cs.label_node}` is not connected to any measurement in this scenario — "
                "add a connection in **Step 1 → Build** so at least one measurement carries signal about it."
            )
        elif is_real_data:
            n_txt = f" (currently {n_part} participants)" if n_part is not None else ""
            steps.append(
                f"Predictive power is weak{n_txt}: check target label quality, gather more participants, "
                "or review whether the chosen summary features capture the relevant signal."
            )
        else:
            n_txt = f" (currently {n_part} participants)" if n_part is not None else ""
            steps.append(
                f"Predictive power is weak{n_txt}: try generating more participants in Step 4, lowering noise "
                "or raising effect knobs in Step 2, or checking that the target is connected to a measurement in Step 1."
            )

    if np.isfinite(ridge_r2) and np.isfinite(linear_r2) and (ridge_r2 - linear_r2) > 0.15:
        steps.append(
            f"Plain linear regression (R² = {linear_r2:.2f}) trails Ridge regression (R² = {ridge_r2:.2f}): "
            f"with {n_features} correlated features across {n_rows} rows, unregularised linear regression is "
            "overfitting. Use Ridge regression as your reference model."
        )

    if band == "very_high" and not is_real_data:
        steps.append(
            "Scores are very high on this synthetic data: try raising noise knobs or lowering effect knobs "
            "in Step 2 to stress-test the pipeline under harder conditions."
        )

    if n_part is not None and n_part < 30:
        steps.append(
            f"Only {n_part} participants were evaluated: aim for 50 or more for reliable cross-validated estimates."
        )

    return steps


def format_saved_dataset_option(features_path: Path) -> str:
    """Format a discovered ``features.parquet`` path using its sibling ``manifest.json`` if present."""
    folder = features_path.parent
    rel = rel_label(folder)
    manifest_path = folder / "manifest.json"
    parts: list[str] = [rel]

    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = None
        if isinstance(manifest, dict):
            scenario = manifest.get("scenario")
            if manifest.get("source") == "real recordings":
                parts.append(f"real recordings ({scenario})" if scenario else "real recordings")
                n_p = manifest.get("participants")
                n_r = manifest.get("rows")
                if n_p is not None and n_r is not None:
                    parts.append(f"{int(n_p)} participants, {int(n_r)} rows")
                elif n_r is not None:
                    parts.append(f"{int(n_r)} rows")
                if manifest.get("has_label") is False:
                    parts.append("has target: no")
            else:
                if scenario:
                    parts.append(str(scenario))
                n_p = manifest.get("participants")
                n_s = manifest.get("sessions_per_participant")
                n_r = manifest.get("rows")
                if n_p is not None and n_s is not None:
                    parts.append(f"{int(n_p)}×{int(n_s)}")
                elif n_r is not None:
                    parts.append(f"{int(n_r)} rows")
                if manifest.get("seed") is not None:
                    parts.append(f"seed {int(manifest['seed'])}")

    try:
        date_str = datetime.fromtimestamp(features_path.stat().st_mtime).strftime("%Y-%m-%d")
        parts.append(date_str)
    except OSError:
        pass

    return " · ".join(parts)


def build_run_history_entry(
    active_ds: dict[str, Any],
    res: dict[str, Any],
    model_name: str = "ridge",
) -> dict[str, Any]:
    """Build a compact summary row for the Step 5 'Compare runs' table."""
    manifest = active_ds.get("manifest") if isinstance(active_ds.get("manifest"), dict) else {}
    prov = active_ds.get("provenance") if isinstance(active_ds.get("provenance"), dict) else {}
    is_real = manifest.get("source") == "real recordings"
    scenario = str(prov.get("scenario_name") or manifest.get("scenario") or active_ds.get("scenario_name") or "dataset")

    if is_real:
        source_label = f"Real recordings ({scenario})"
        knobs_txt = "—"
        seed_txt = "—"
    else:
        source_label = f"{scenario} (quick demo)" if active_ds.get("is_quick_demo") else scenario
        params = prov.get("params") if isinstance(prov.get("params"), dict) else (
            manifest.get("params") if isinstance(manifest.get("params"), dict) else None
        )
        defaults = prov.get("default_params") if isinstance(prov.get("default_params"), dict) else None
        if params:
            if defaults is not None:
                changed = [
                    f"{k}={float(v):g}"
                    for k, v in params.items()
                    if k not in defaults or abs(float(v) - float(defaults[k])) > 1e-9
                ]
                knobs_txt = ", ".join(changed) if changed else "default"
            else:
                knobs_txt = ", ".join(f"{k}={float(v):g}" for k, v in params.items())
        else:
            knobs_txt = "default"
        seed_val = prov.get("seed") if prov.get("seed") is not None else manifest.get("seed")
        seed_txt = str(int(seed_val)) if seed_val is not None else "—"

    selected = res["metrics"].get(model_name) or res["metrics"]["ridge"]
    eff_model = model_name if model_name in res["metrics"] else "ridge"
    base = res["metrics"].get("baseline_mean") or {}
    sel_mae = float(selected["mae_mean"])
    base_mae = float(base["mae_mean"]) if "mae_mean" in base else float("nan")
    if eff_model == "baseline_mean":
        vs_txt = "baseline"
    else:
        _, vs_txt = baseline_error_reduction(sel_mae, base_mae)

    return {
        "Source": source_label,
        "Model": MODEL_LABELS.get(eff_model, eff_model),
        "Knobs": knobs_txt,
        "Seed": seed_txt,
        "N": f"{res['n_participants']:,} ({res['n_rows']:,} rows)",
        "Level": res["level"],
        "R²": round(float(selected["r2_mean"]), 3),
        "MAE": round(sel_mae, 3),
        "Baseline MAE": round(base_mae, 3) if np.isfinite(base_mae) else float("nan"),
        "Error vs baseline": vs_txt,
        "Balanced acc.": f"{100.0 * float(selected['balanced_accuracy']):.1f}%",
    }


def _same_dataset_path(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    if a is None or b is None:
        return False
    pa, pb = a.get("features_path"), b.get("features_path")
    if pa and pb:
        try:
            return Path(pa).resolve() == Path(pb).resolve()
        except OSError:
            return str(pa) == str(pb)
    return a is b


def render_train_tab(
    sc: Scenario | None,
    cs: CompiledScenario | None,
    issues: list[tuple[str, str]],
) -> None:
    st.header("5. Train & evaluate")
    toast = st.session_state.pop("_train_toast", None)
    if toast:
        st.toast(toast, icon=":material/push_pin:")

    # ---- Dataset source selection (persistent across step switches) ---------
    session_ds: dict[str, Any] | None = st.session_state.get("dataset")
    saved_files = list_saved_datasets()

    source_options = (["session", "disk"] if session_ds is not None else ["disk"])
    saved_mode = st.session_state.get("train_source_mode")
    if saved_mode not in source_options:
        saved_mode = source_options[0]
        st.session_state["train_source_mode"] = saved_mode
    if st.session_state.get("train_source_radio") != saved_mode:
        st.session_state["train_source_radio"] = saved_mode

    def _sync_source_mode() -> None:
        st.session_state["train_source_mode"] = st.session_state["train_source_radio"]

    def _source_label(opt: str) -> str:
        if opt == "disk":
            return "Load saved dataset from disk"
        if session_ds is None:
            return "Active dataset"
        s_man = session_ds.get("manifest") if isinstance(session_ds.get("manifest"), dict) else {}
        if s_man.get("source") == "real recordings":
            return "Active dataset (real recordings)"
        if session_ds.get("is_quick_demo"):
            return "Active dataset (quick demo)"
        return "Active dataset"

    source_choice = st.radio(
        "Which dataset?",
        options=source_options,
        format_func=_source_label,
        key="train_source_radio",
        on_change=_sync_source_mode,
        horizontal=True,
        help="A saved dataset is any folder with a features.parquet: from Step 4, `sdg run`, or `sdg features` "
             "(your own recordings).",
    )
    st.session_state["train_source_mode"] = source_choice

    active_ds: dict[str, Any] | None = None
    loaded_from_disk = False
    fallback_stages = list(cs.stages) if cs is not None else None
    fallback_label = cs.label_node if cs is not None else "target"

    if source_choice == "session" and session_ds is not None:
        active_ds = session_ds
    else:
        loaded_from_disk = True
        if "train_custom_path" not in st.session_state:
            st.session_state["train_custom_path"] = ""
        custom_active = bool(str(st.session_state["train_custom_path"]).strip())
        l1, l2 = st.columns([2.4, 2.0])
        chosen_path: Path | None = None
        with l1:
            if saved_files:
                selected_saved = st.selectbox(
                    "Saved datasets under out/",
                    options=saved_files,
                    format_func=format_saved_dataset_option,
                    disabled=custom_active,
                    key="train_saved_select",
                )
                chosen_path = selected_saved
                if custom_active:
                    st.caption("Overridden by the custom path on the right. Clear the path box to choose from this list.")
            else:
                st.caption("No saved datasets under out/ yet. Generate one in Step 4, or enter a path.")
        with l2:
            custom_path_str = st.text_input(
                "Or enter the path to a dataset",
                key="train_custom_path",
                placeholder="e.g. out/demo or out/demo/features.parquet",
                help="A folder that contains features.parquet, or the file itself. Relative paths start at the "
                     "project folder.",
            )
            if custom_path_str.strip():
                p = Path(custom_path_str.strip()).expanduser()
                chosen_path = p if p.is_absolute() else (PROJECT_ROOT / p)
                if chosen_path.is_dir():
                    chosen_path = chosen_path / "features.parquet"

        if chosen_path is not None:
            if not chosen_path.exists():
                st.error(
                    f"No dataset found at `{rel_label(chosen_path)}`. Check the path; it should be a folder "
                    "with a features.parquet, or that file.",
                    icon=":material/error:",
                )
                return
            try:
                active_ds = load_dataset_bundle(
                    chosen_path,
                    fallback_stages=fallback_stages,
                    fallback_label=fallback_label,
                )
            except Exception as exc:
                show_error(f"Could not read `{rel_label(chosen_path)}`.", exc)
                return

    if active_ds is None:
        if session_ds is not None and loaded_from_disk:
            st.info(
                "You're viewing saved datasets from disk, and none is selected yet. "
                "Switch **Which dataset?** back to your active dataset, or enter a folder path above."
            )
            return
        st.caption(
            ":material/info: A model trained on synthetic data learns back the rules written in the scenario: it tests "
            "the analysis pipeline, not real-world performance. Hidden values are never given to the model, and each "
            "participant's sessions stay together during cross-validation."
        )
        st.info(
            "No dataset yet. Click **Run quick demo** in Step 1, generate a dataset in Step 4, or pick a saved "
            "dataset above."
        )
        return

    manifest = active_ds.get("manifest") if isinstance(active_ds.get("manifest"), dict) else {}
    is_real_data = manifest.get("source") == "real recordings"
    df: pd.DataFrame = active_ds["df"]

    if "participant_id" not in df.columns:
        st.error(
            "This file is not an sdg feature table (it has no `participant_id` column).",
            icon=":material/error:",
        )
        return
    if "label" not in df.columns:
        st.error(
            "This feature table has no target (`label` column), so a model cannot be trained on it. "
            "The target (`label` column) is optional for `sdg features` (e.g. when preparing unlabelled recordings "
            "for prediction), but it is required in `sessions.csv` to train and evaluate a model.",
            icon=":material/error:",
        )
        return

    n_unlabelled = int(df["label"].isna().sum())
    if n_unlabelled:  # real recordings may lack a target for some sessions; `sdg train` drops them too
        df = df[df["label"].notna()]
        if df.empty:
            st.error(
                "None of these sessions has a target (`label` column is empty), so there is nothing to train on. "
                "Add a `label` column to your `sessions.csv` and run `sdg features` again.",
                icon=":material/error:",
            )
            return

    stages: list[tuple[str, float]] | None = active_ds.get("stages")
    label_node: str = active_ds.get("label_node") or "target"
    stages_source: str = str(active_ds.get("stages_source") or "")

    if not stages:
        st.error(
            "Stage cut-offs could not be determined for this dataset. Ensure `scenario.resolved.yaml` "
            "sits next to the dataset, or load a valid scenario in Step 1."
        )
        return

    n_participants = int(df["participant_id"].nunique())
    if n_participants < 2:
        st.error(
            f"Cross-validation needs at least 2 participants; this dataset has {n_participants}.",
            icon=":material/error:",
        )
        return

    # ---- Compact provenance & dataset sync row ------------------------------
    prov_text = dataset_provenance_caption(active_ds)
    stage_summary = ", ".join(f"**{name}** (up to {mx:g})" for name, mx in stages)
    meta_parts = []
    if prov_text:
        meta_parts.append(f"Produced by: {prov_text}")
    meta_parts.append(f"Target: **{label_node}** ({stage_summary})")
    meta_line = " · ".join(meta_parts)

    already_active = _same_dataset_path(active_ds, session_ds)
    if loaded_from_disk:
        m_col, act_col = st.columns([4.4, 1.4], vertical_alignment="center")
        m_col.caption(meta_line)
        if already_active:
            act_col.badge("Active dataset", icon=":material/check:", color="green")
        else:
            if act_col.button(
                "Use this dataset",
                icon=":material/check_circle:",
                width="stretch",
                key="btn_use_saved_dataset",
                help="Make this saved dataset the active dataset for the sidebar and Step 4.",
            ):
                set_active_dataset(active_ds)
                st.session_state["train_source_mode"] = "disk"
                st.session_state["_train_sync_notice"] = (
                    f"Active dataset set to `{rel_label(Path(active_ds['out_dir']))}`."
                )
                st.rerun()
    else:
        st.caption(meta_line)

    if n_unlabelled:
        st.caption(f":material/info: {n_unlabelled:,} session(s) without a target value are left out.")

    sync_notice = st.session_state.pop("_train_sync_notice", None)
    if sync_notice:
        st.success(sync_notice, icon=":material/check_circle:")

    diffs: list[str] = []
    if not is_real_data and sc is not None:
        diffs = live_dataset_mismatches(sc, active_ds)
        if diffs:
            w_col, b_col = st.columns([4.2, 1.4], vertical_alignment="center")
            w_col.warning(
                "This dataset does not match your current scenario or settings: " + "; ".join(diffs) + ".",
                icon=":material/warning:",
            )
            b_col.button(
                "Regenerate in Step 4",
                icon=":material/refresh:",
                width="stretch",
                key="btn_regen_step4",
                on_click=lambda: st.session_state.__setitem__("active_step", "Generate dataset"),
            )

    borrowed_stages = (
        (loaded_from_disk and stages_source != "scenario.resolved.yaml")
        or stages_source in ("current scenario", "fallback")
    )
    if borrowed_stages:
        st.warning(
            f"No `scenario.resolved.yaml` was found next to this saved dataset, so the stage cut-offs and target "
            f"name (`{label_node}`) were borrowed from the currently open scenario. Check that these match the "
            "dataset you loaded.",
            icon=":material/warning:",
        )

    # ---- Persistent evaluation settings -------------------------------------
    max_folds = min(10, n_participants)
    saved_level = st.session_state.get("train_level_val", "session")
    if saved_level not in ("session", "participant"):
        saved_level = "session"
    saved_splits = max(2, min(max_folds, int(st.session_state.get("train_n_splits_val", min(5, max_folds)))))
    saved_model = st.session_state.get("train_inspect_model_val", "ridge")
    if saved_model not in ("ridge", "linear", "baseline_mean"):
        saved_model = "ridge"

    if st.session_state.get("train_level_input") != saved_level:
        st.session_state["train_level_input"] = saved_level
    if st.session_state.get("train_n_splits_input") != saved_splits:
        st.session_state["train_n_splits_input"] = saved_splits
    if st.session_state.get("train_inspect_model_input") != saved_model:
        st.session_state["train_inspect_model_input"] = saved_model

    def _sync_level() -> None:
        st.session_state["train_level_val"] = st.session_state["train_level_input"]

    def _sync_splits() -> None:
        st.session_state["train_n_splits_val"] = int(st.session_state["train_n_splits_input"])

    def _sync_model() -> None:
        st.session_state["train_inspect_model_val"] = st.session_state["train_inspect_model_input"]

    e1, e2, e3 = st.columns([1.8, 1.8, 1.5], vertical_alignment="bottom")
    with e1:
        inspect_model = st.selectbox(
            "Model to inspect",
            options=["ridge", "linear", "baseline_mean"],
            format_func=lambda m: MODEL_LABELS.get(m, m),
            key="train_inspect_model_input",
            on_change=_sync_model,
            help="Which model the headline, charts, and Pin result summarise. Ridge regression is the main model; "
                 "the average-only baseline shows what guessing gives.",
        )
        st.session_state["train_inspect_model_val"] = inspect_model
    with e2:
        lvl_disp = "Session" if saved_level == "session" else "Participant"
        with st.popover(
            f"CV settings ({lvl_disp} · {saved_splits} folds)",
            icon=":material/tune:",
            width="stretch",
        ):
            level = st.radio(
                "Evaluate per",
                options=["session", "participant"],
                format_func=lambda v: "Session" if v == "session" else "Participant (averaged)",
                key="train_level_input",
                on_change=_sync_level,
                horizontal=True,
                help=(
                    "Session: predict every session separately, keeping each participant's sessions in the same fold "
                    "(GroupKFold). Participant: average each participant's sessions first (KFold)."
                ),
            )
            st.session_state["train_level_val"] = level
            n_splits = int(
                st.number_input(
                    "Cross-validation folds",
                    min_value=2,
                    max_value=max_folds,
                    step=1,
                    key="train_n_splits_input",
                    on_change=_sync_splits,
                    help="The data is split this many times into training and test parts, and the scores are "
                         "averaged. A participant is never in both parts of a split.",
                )
            )
            st.session_state["train_n_splits_val"] = n_splits

    try:
        with st.spinner("Training and evaluating…"):
            res = cached_train_evaluate(
                df,
                tuple((str(n), float(m)) for n, m in stages),
                level=level,
                n_splits=n_splits,
                seed=0,
            )
    except ValueError as exc:  # sdg.ml explains data problems in plain words
        st.error(f"The model could not be trained: {exc}.", icon=":material/error:")
        return
    except Exception as exc:
        show_error("The model could not be trained.", exc)
        return

    run_history: list[dict[str, Any]] = st.session_state.get("run_history") or []
    pin_label = f"Pin result ({len(run_history)})" if run_history else "Pin result"
    with e3:
        if st.button(
            pin_label,
            icon=":material/push_pin:",
            width="stretch",
            key="btn_pin_result",
            help=f"Save {MODEL_LABELS.get(inspect_model, inspect_model)}'s summary metrics to Compare runs below.",
        ):
            entry = build_run_history_entry(active_ds, res, model_name=inspect_model)
            history = st.session_state.setdefault("run_history", [])
            if entry in history:
                st.toast("This exact run is already in Compare runs.", icon=":material/info:")
            else:
                history.append(entry)
                st.session_state["_train_toast"] = (
                    f"Pinned {MODEL_LABELS.get(inspect_model, inspect_model)} result ({len(history)} saved)."
                )
                st.rerun()

    # ---- Plain-English results headline (BEFORE tables & charts) ------------
    headline_text, headline_notes = results_headline_details(
        res,
        label_node,
        model_name=inspect_model,
        is_real_data=is_real_data,
    )
    with st.container(border=True):
        st.markdown(headline_text)  # a plain paragraph: a heading would add an anchor-link icon
        for note in headline_notes:
            st.caption(f":material/info: {note}")

    if is_real_data:
        st.caption(
            f":material/info: **Real recordings:** these cross-validated scores estimate real predictive power on "
            f"your recordings ({n_participants:,} participants; each participant's sessions stay together during CV)."
        )
    else:
        st.caption(
            ":material/info: A model trained on synthetic data learns back the rules written in the scenario: it tests "
            "the analysis pipeline, not real-world performance. Hidden values are never given to the model."
        )

    # ---- Suggested next steps -----------------------------------------------
    next_steps = suggested_next_steps(
        res,
        is_real_data=is_real_data,
        cs=cs,
        matches_scenario=bool(cs is not None and not is_real_data and not diffs),
    )
    if next_steps:
        with st.container(border=True):
            st.markdown("**Suggested next steps**")
            for step in next_steps:
                st.markdown(f"- {step}")

    # ---- Summary strip ------------------------------------------------------
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Folds", str(n_splits), help=f"Cross-validation: {res['cv']}.")
    s2.metric(
        "Rows evaluated",
        f"{res['n_rows']:,}",
        help="One row per session" if res["level"] == "session" else "One row per participant",
    )
    s3.metric("Features used", str(res["n_features"]))
    s4.metric(
        "Skipped features",
        str(len(res["dropped_features"])),
        help="Features that never vary (or are always missing) in this data are left out before training.",
    )

    # ---- Metrics table ------------------------------------------------------
    st.subheader("Model comparison")
    base_mae = res["metrics"].get("baseline_mean", {}).get("mae_mean")
    metric_rows = []
    for model_name, m in res["metrics"].items():
        if model_name == "baseline_mean":
            vs_base = "baseline"
        elif base_mae is not None:
            _, vs_base = baseline_error_reduction(float(m["mae_mean"]), float(base_mae))
        else:
            vs_base = "—"
        metric_rows.append(
            {
                "Model": MODEL_LABELS.get(model_name, model_name),
                "R² (mean ± SD)": f"{m['r2_mean']:.3f} ± {m['r2_sd']:.3f}",
                "Avg. error (MAE)": f"{m['mae_mean']:.3f} ± {m['mae_sd']:.3f}",
                "vs baseline": vs_base,
                "RMSE": f"{m['rmse_mean']:.3f} ± {m['rmse_sd']:.3f}",
                "Stage accuracy (balanced)": f"{100.0 * m['balanced_accuracy']:.1f}%",
            }
        )
    st.dataframe(pd.DataFrame(metric_rows), hide_index=True, width="stretch")

    # ---- Compare pinned runs ------------------------------------------------
    run_history = st.session_state.get("run_history") or []
    if run_history:
        ch_l, ch_r = st.columns([4.4, 1.2], vertical_alignment="center")
        ch_l.subheader("Compare runs")
        if ch_r.button("Clear history", icon=":material/delete:", width="stretch", key="btn_clear_run_history"):
            st.session_state["run_history"] = []
            st.rerun()
        st.dataframe(pd.DataFrame(run_history), hide_index=True, width="stretch")

    # ---- Scatter + Confusion matrix -----------------------------------------
    model_disp = MODEL_LABELS.get(inspect_model, inspect_model)
    p_left, p_right = st.columns([1.35, 1.0])
    with p_left:
        st.subheader("Predicted vs true")
        st.altair_chart(
            pred_vs_true_chart(res["predictions"], inspect_model, stages, label_node),
            width="stretch",
        )
        unit = "session" if res["level"] == "session" else "participant"
        st.caption(
            f"{model_disp}. Each dot is a prediction for a {unit} the model did not train on, coloured by its "
            "true stage. Grey dashed diagonal = perfect prediction; red dashed lines = stage cut-offs."
        )
    with p_right:
        st.subheader("Stages: true vs predicted")
        st.altair_chart(
            confusion_matrix_chart(res["confusion"][inspect_model], res["stages"]),
            width="stretch",
        )
        st.caption(
            f"{model_disp}. Rows = true stage, columns = predicted stage; each cell shows the count and the "
            "share of its row. A perfect model fills only the diagonal."
        )

    # ---- Most influential features (matches Model to inspect, top_k sits right beside it) ----
    fh_l, fh_r = st.columns([3.8, 1.2], vertical_alignment="bottom")
    fh_l.subheader("Most influential features")
    with fh_r:
        top_k = int(
            st.number_input(
                "Top features",
                min_value=5,
                max_value=40,
                value=15,
                step=1,
                key="train_top_k",
                help="How many of the most influential features to chart (slices locally without retraining).",
            )
        )

    all_features = res.get("all_features") or res["coefficients"]
    ridge_label = f"ridge, alpha={res['coefficients']['ridge_alpha']:.3g}"

    if inspect_model == "baseline_mean":
        st.info(
            "**Average-only baseline** always predicts the training average and uses no feature weights.",
            icon=":material/info:",
        )
        with st.expander("View Ridge regression feature weights", expanded=False):
            st.altair_chart(
                coefficients_bar_chart(list(all_features["ridge"])[:top_k], ridge_label),
                width="stretch",
            )
    elif inspect_model == "linear":
        st.altair_chart(
            coefficients_bar_chart(list(all_features["linear"])[:top_k], "linear"),
            width="stretch",
        )
        st.caption(
            "Standardised plain linear regression weights fitted on all rows. Note: unregularised weights can grow "
            "large or flip sign when summary features are strongly correlated."
        )
        with st.expander("Compare Ridge regression weights (regularised)", expanded=False):
            st.altair_chart(
                coefficients_bar_chart(list(all_features["ridge"])[:top_k], ridge_label),
                width="stretch",
            )
    else:
        st.altair_chart(
            coefficients_bar_chart(list(all_features["ridge"])[:top_k], ridge_label),
            width="stretch",
        )
        st.caption(
            "Standardised Ridge regression weights fitted on all rows: which summary features push the prediction up (+) "
            "or down (−). Correlated summary features share weight across one another — cross-check individual feature "
            "strength with Step 4's Spearman ranking. Only features of measurements are used; hidden values never are."
        )
        with st.expander("Compare plain linear regression weights (can be unstable)", expanded=False):
            st.altair_chart(
                coefficients_bar_chart(list(all_features["linear"])[:top_k], "linear"),
                width="stretch",
            )
            st.caption(
                "Plain (unregularised) linear regression weights can grow large or flip sign when summary features are "
                "strongly correlated. Prefer Ridge regression above when interpreting feature influence."
            )

    # ---- Technical audit & plain-text report --------------------------------
    with st.expander("Technical audit & full text report", expanded=False):
        used_cols = set(feature_columns(df))
        excluded_cols = [c for c in df.columns if c not in used_cols]
        st.markdown(
            f"**Excluded from model inputs ({len(excluded_cols)}):** "
            + ", ".join(f"`{c}`" for c in excluded_cols)
        )
        if res["dropped_features"]:
            st.markdown(
                f"**Skipped constant / all-missing features ({len(res['dropped_features'])}):** "
                + ", ".join(f"`{c}`" for c in res["dropped_features"])
            )
        st.code(format_report(res), language="text")
