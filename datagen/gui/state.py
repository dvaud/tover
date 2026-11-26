"""Session state, scenario compilation, caching, and data helpers for the sdg GUI."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import yaml

from sdg import Scenario, ScenarioError, SessionResult, simulate_session
from sdg.io import list_raw_sessions
from sdg.ml import train_evaluate
from sdg.validate import CompiledScenario

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCENARIOS_DIR = PROJECT_ROOT / "scenarios"
OUT_DIR = PROJECT_ROOT / "out"

MISSING_STATE_LABEL = "missing (sensor gap)"

PIPELINE_STEPS: list[tuple[str, str]] = [
    ("Scenario", "How hidden factors and measurements fit together"),
    ("Parameters", "Turn knobs, choose population size and seed"),
    ("Preview session", "Inspect one simulated session in detail"),
    ("Generate dataset", "Simulate a full population dataset"),
    ("Train & evaluate", "See how well a model predicts the target"),
]

# The ribbon above every step: each stage of the pipeline and the steps that work on it.
MENTAL_MODEL_STAGES: list[tuple[str, tuple[str, ...]]] = [
    ("Hidden factors", ("Scenario",)),
    ("Connections", ("Scenario", "Parameters")),  # the 'effect'-style knobs scale connections
    ("Measurements", ("Scenario",)),
    ("Noise", ("Parameters", "Preview session")),  # the 'noise' knob
    ("Features", ("Preview session", "Generate dataset")),
    ("Target", ("Generate dataset",)),
    ("Model", ("Train & evaluate",)),
]


def pluralise(word: str, count: int | None = None) -> str:
    """Simple English plural for domain labels (e.g. participant -> participants, batch -> batches, entity -> entities)."""
    w = (word or "").strip() or "item"
    if count == 1:
        return w
    low = w.lower()
    if low.endswith(("s", "x", "z", "ch", "sh")):
        return f"{w}es"
    if len(w) > 1 and low.endswith("y") and low[-2] not in "aeiou":
        return f"{w[:-1]}ies"
    return f"{w}s"


def rel_label(path: Path) -> str:
    """A path as shown to the user: relative to the project folder when it is inside it."""
    try:
        return str(Path(path).relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def show_error(message: str, exc: BaseException) -> None:
    """A friendly error: the plain message first, the technical traceback folded away for bug reports."""
    import traceback

    detail = str(exc).strip()
    st.error(f"{message} {detail}" if detail else message, icon=":material/error:")
    with st.expander("Technical details (for a bug report)"):
        st.code("".join(traceback.format_exception(exc)), language="text")


def list_scenario_files() -> list[Path]:
    """Discover all YAML scenarios under ``scenarios/``."""
    if not SCENARIOS_DIR.exists():
        return []
    return sorted(SCENARIOS_DIR.glob("*.yaml"))


def read_scenario_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@st.cache_resource(max_entries=32)
def compile_yaml_text(
    yaml_text: str, source: str | None = None
) -> tuple[Scenario | None, CompiledScenario | None, list[tuple[str, str]]]:
    """Parse and validate YAML text into ``(Scenario, CompiledScenario, issues)``."""
    try:
        sc = Scenario.from_string(yaml_text)
        sc.source = source
        cs = sc.compiled
        return sc, cs, []
    except ScenarioError as exc:
        return None, None, list(exc.issues)
    except Exception as exc:  # pragma: no cover - defensive fallback
        return None, None, [("", f"Unexpected error: {exc}")]


@st.cache_resource(max_entries=32)
def compile_draft_yaml(
    yaml_text: str, source: str | None = None
) -> tuple[CompiledScenario | None, list[str]]:
    """Compile an in-progress draft scenario (empty ``nodes`` and/or missing ``label``).

    Returns ``(CompiledScenario, draft_missing)`` when valid as a draft, or ``(None, [])`` on real errors.
    """
    from sdg.validate import compile_draft_text

    _ = source  # included in cache key parity with compile_yaml_text
    try:
        _, cs, missing = compile_draft_text(yaml_text)
        return cs, missing
    except ScenarioError:
        return None, []
    except Exception:  # pragma: no cover - defensive fallback
        return None, []


def apply_scenario_overrides(
    sc: Scenario,
    param_overrides: dict[str, float] | None = None,
    participants: int | None = None,
    sessions: int | None = None,
) -> tuple[Scenario | None, CompiledScenario | None, list[tuple[str, str]]]:
    """Apply parameter and population overrides safely, returning ``(sc, cs, issues)``."""
    try:
        cur = sc
        if param_overrides:
            valid = {k: float(v) for k, v in param_overrides.items() if k in cur.params}
            if valid:
                cur = cur.with_params(**valid)
        if participants is not None or sessions is not None:
            cur = cur.with_population(participants=participants, sessions=sessions)
        return cur, cur.compiled, []
    except ScenarioError as exc:
        return None, None, list(exc.issues)


@st.cache_resource(max_entries=16)
def cached_simulate_session(
    yaml_text: str,
    source: str | None,
    param_items: tuple[tuple[str, float], ...],
    seed: int,
    participant: int,
    session: int,
) -> SessionResult:
    """Simulate a single session and cache the result by scenario text, params, seed, and indices."""
    sc, _, issues = compile_yaml_text(yaml_text, source)
    if sc is None or issues:
        raise ScenarioError(issues)
    if param_items:
        valid = {k: v for k, v in param_items if k in sc.params}
        if valid:
            sc = sc.with_params(**valid)
    return simulate_session(sc, seed=int(seed), participant=int(participant), session=int(session))


@st.cache_data(max_entries=16)
def _cached_train_evaluate_all(
    df: pd.DataFrame,
    stages: tuple[tuple[str, float], ...],
    level: str,
    n_splits: int,
    seed: int,
) -> dict[str, Any]:
    """Run cached cross-validated regression and stage evaluation, keeping all feature coefficients."""
    return train_evaluate(
        df,
        list(stages),
        level=level,
        n_splits=int(n_splits),
        seed=int(seed),
        top_k=None,
    )


def cached_train_evaluate(
    df: pd.DataFrame,
    stages: tuple[tuple[str, float], ...],
    level: str,
    n_splits: int,
    seed: int = 0,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Return cached cross-validated evaluation without including ``top_k`` in the cache key.

    Pass ``top_k=None`` (default) to receive all features sorted by ``abs(coef)`` and slice locally in the UI.
    Passing an integer ``top_k`` slices ``coefficients`` on a shallow copy with zero CV retraining.
    """
    res = _cached_train_evaluate_all(df, stages, level, int(n_splits), int(seed))
    if top_k is None:
        return res
    k = int(top_k)
    coefs = dict(res["coefficients"])
    for model_name in ("linear", "ridge"):
        if model_name in coefs:
            coefs[model_name] = coefs[model_name][:k]
    return {**res, "coefficients": coefs}


cached_train_evaluate.clear = _cached_train_evaluate_all.clear  # type: ignore[attr-defined]


# ---- dataset provenance & staleness --------------------------------------------------------------------------
def _rules_hash(raw: dict[str, Any]) -> str:
    """Hash a scenario's structure excluding ``params`` and ``population``."""
    stripped = {k: v for k, v in raw.items() if k not in ("params", "population")}
    canon = json.dumps(stripped, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()


def _fmt_param(value: float) -> str:
    s = f"{float(value):g}"
    return f"{s}.0" if "." not in s and "e" not in s and "E" not in s else s


def current_run_signature(
    validated_yaml: str,
    sc: Scenario | None,
    seed: int,
    participants: int | None = None,
    sessions: int | None = None,
) -> dict[str, Any]:
    """Return a JSON-serialisable provenance dict describing the current scenario, knobs, seed and population."""
    yaml_text = validated_yaml or ""
    yaml_hash = hashlib.sha256(yaml_text.encode("utf-8")).hexdigest()
    base_sc: Scenario | None = None
    if yaml_text.strip():
        base_sc, _, _ = compile_yaml_text(yaml_text, sc.source if sc is not None else None)
    eff_sc = sc if sc is not None else base_sc
    if eff_sc is None:
        return {
            "yaml_hash": yaml_hash,
            "rules_hash": "",
            "spec_hash": "",
            "scenario_name": "",
            "params": {},
            "default_params": {},
            "seed": int(seed),
            "participants": int(participants) if participants is not None else None,
            "sessions": int(sessions) if sessions is not None else None,
        }

    eff_p = int(participants) if participants is not None else int(eff_sc.spec.population.participants)
    eff_s = int(sessions) if sessions is not None else int(eff_sc.spec.population.sessions_per_participant)
    if (
        eff_p != int(eff_sc.spec.population.participants)
        or eff_s != int(eff_sc.spec.population.sessions_per_participant)
    ):
        spec_hash = eff_sc.with_population(participants=eff_p, sessions=eff_s).spec_hash
    else:
        spec_hash = eff_sc.spec_hash

    params = {str(k): float(v) for k, v in eff_sc.params.items()}
    default_params = (
        {str(k): float(v) for k, v in base_sc.params.items()}
        if base_sc is not None
        else dict(params)
    )
    rules_source = base_sc.raw if base_sc is not None else eff_sc.raw
    return {
        "yaml_hash": yaml_hash,
        "rules_hash": _rules_hash(rules_source),
        "spec_hash": spec_hash,
        "scenario_name": str(eff_sc.name),
        "params": params,
        "default_params": default_params,
        "seed": int(seed),
        "participants": eff_p,
        "sessions": eff_s,
    }


def _extract_dataset_provenance(dataset: dict[str, Any]) -> dict[str, Any]:
    """Pull whatever provenance fields exist on a dataset dict (supporting legacy dicts and disk manifests)."""
    prov = dataset.get("provenance")
    manifest = dataset.get("manifest") if isinstance(dataset.get("manifest"), dict) else {}
    out: dict[str, Any] = dict(prov) if isinstance(prov, dict) else {}

    if not out.get("scenario_name"):
        name = manifest.get("scenario") or dataset.get("scenario_name")
        if name:
            out["scenario_name"] = str(name)
    if "params" not in out and isinstance(manifest.get("params"), dict):
        out["params"] = {str(k): float(v) for k, v in manifest["params"].items()}
    if out.get("seed") is None and manifest.get("seed") is not None:
        out["seed"] = int(manifest["seed"])
    if out.get("participants") is None:
        if manifest.get("participants") is not None:
            out["participants"] = int(manifest["participants"])
        elif dataset.get("demo_participants") is not None:
            out["participants"] = int(dataset["demo_participants"])
    if out.get("sessions") is None:
        if manifest.get("sessions_per_participant") is not None:
            out["sessions"] = int(manifest["sessions_per_participant"])
        elif dataset.get("demo_sessions") is not None:
            out["sessions"] = int(dataset["demo_sessions"])
    if not out.get("spec_hash") and manifest.get("spec_hash"):
        out["spec_hash"] = str(manifest["spec_hash"])
    return out


def dataset_mismatch(
    dataset: dict[str, Any] | None,
    validated_yaml: str,
    sc: Scenario | None,
    seed: int,
    participants: int | None = None,
    sessions: int | None = None,
) -> list[str]:
    """Return plain-English differences between ``dataset`` and the current scenario/settings.

    Returns ``[]`` for ``None``, real-recording datasets (``manifest["source"] == "real recordings"``), or when
    everything matches. Legacy datasets without full provenance are handled gracefully.
    """
    if dataset is None:
        return []
    manifest = dataset.get("manifest")
    if isinstance(manifest, dict) and manifest.get("source") == "real recordings":
        return []

    ds_prov = _extract_dataset_provenance(dataset)
    if not ds_prov:
        return []
    cur = current_run_signature(validated_yaml, sc, seed, participants=participants, sessions=sessions)

    diffs: list[str] = []
    ds_name = str(ds_prov.get("scenario_name") or "")
    cur_name = str(cur.get("scenario_name") or "")
    same_scenario = not (ds_name and cur_name and ds_name != cur_name)
    if not same_scenario:
        diffs.append(f"different scenario ({ds_name} → {cur_name})")

    ds_params = ds_prov.get("params") if isinstance(ds_prov.get("params"), dict) else None
    cur_params = cur.get("params") if isinstance(cur.get("params"), dict) else {}
    param_diffs: list[str] = []
    params_key_mismatch = False
    if ds_params is not None:
        for k, new_v in cur_params.items():
            if k in ds_params:
                old_v = float(ds_params[k])
                if abs(old_v - float(new_v)) > 1e-9:
                    param_diffs.append(f"{k}: {_fmt_param(old_v)} → {_fmt_param(float(new_v))}")
            else:
                params_key_mismatch = True
        if any(k not in cur_params for k in ds_params):
            params_key_mismatch = True

    ds_p, ds_s = ds_prov.get("participants"), ds_prov.get("sessions")
    cur_p, cur_s = cur.get("participants"), cur.get("sessions")
    pop_diff: str | None = None
    if ds_p is not None and ds_s is not None and cur_p is not None and cur_s is not None:
        if (int(ds_p), int(ds_s)) != (int(cur_p), int(cur_s)):
            pop_diff = f"population: {int(ds_p)}×{int(ds_s)} → {int(cur_p)}×{int(cur_s)}"

    if same_scenario:
        ds_rules = ds_prov.get("rules_hash") or ""
        cur_rules = cur.get("rules_hash") or ""
        ds_yaml = ds_prov.get("yaml_hash") or ""
        cur_yaml = cur.get("yaml_hash") or ""
        ds_spec = ds_prov.get("spec_hash") or ""
        cur_spec = cur.get("spec_hash") or ""
        rules_edited = False
        if ds_rules and cur_rules:
            rules_edited = ds_rules != cur_rules
        elif ds_yaml and cur_yaml:
            rules_edited = ds_yaml != cur_yaml
        elif ds_spec and cur_spec and not param_diffs and not pop_diff:
            rules_edited = ds_spec != cur_spec
        if rules_edited or params_key_mismatch:
            diffs.append("scenario rules edited")

    diffs.extend(param_diffs)

    ds_seed = ds_prov.get("seed")
    if ds_seed is not None and int(ds_seed) != int(cur["seed"]):
        diffs.append(f"seed: {int(ds_seed)} → {int(cur['seed'])}")

    if pop_diff is not None:
        diffs.append(pop_diff)

    return diffs


def effective_scenario(sc: Scenario | None) -> Scenario | None:
    """Return ``sc`` with live Step 2 ``param_overrides`` applied (falling back to ``sc`` on error)."""
    if sc is None:
        return None
    overrides: dict[str, float] = st.session_state.get("param_overrides", {})
    eff_sc, _, err = apply_scenario_overrides(sc, overrides)
    return eff_sc if (eff_sc is not None and not err) else sc


def live_dataset_mismatches(
    sc: Scenario | None,
    dataset: dict[str, Any] | None = None,
    *,
    ignore_population: bool = False,
) -> list[str]:
    """Compare ``dataset`` against the live scenario, Step 2 overrides, and seed.

    For quick-demo datasets (or when ``ignore_population=True``, e.g. single-session preview), the dataset's
    own participant/session counts are passed so a freshly run quick demo does not look stale merely because
    Step 2's full-run population is larger.
    """
    ds = st.session_state.get("dataset") if dataset is None else dataset
    if ds is None or sc is None:
        return []
    validated_yaml = st.session_state.get("validated_yaml", "")
    seed = int(st.session_state.get("seed", 42))
    eff_sc = effective_scenario(sc)
    if ignore_population or ds.get("is_quick_demo"):
        prov = ds.get("provenance") if isinstance(ds.get("provenance"), dict) else {}
        manifest = ds.get("manifest") if isinstance(ds.get("manifest"), dict) else {}
        p = ds.get("demo_participants") or prov.get("participants") or manifest.get("participants")
        s = ds.get("demo_sessions") or prov.get("sessions") or manifest.get("sessions_per_participant")
    else:
        p = st.session_state.get("pop_participants")
        s = st.session_state.get("pop_sessions")
    return dataset_mismatch(ds, validated_yaml, eff_sc, seed, participants=p, sessions=s)


def dataset_provenance_caption(dataset: dict[str, Any] | None) -> str:
    """Return a concise one-line caption summarising a dataset's scenario/source, knobs, seed, and size."""
    if dataset is None:
        return ""
    manifest = dataset.get("manifest") if isinstance(dataset.get("manifest"), dict) else {}
    df = dataset.get("df")
    scenario_name = str(
        (dataset.get("provenance") or {}).get("scenario_name")
        or manifest.get("scenario")
        or dataset.get("scenario_name")
        or "dataset"
    )

    if manifest.get("source") == "real recordings":
        parts = ["Real recordings", scenario_name]
        n_p = manifest.get("participants")
        if n_p is None and isinstance(df, pd.DataFrame) and "participant_id" in df.columns:
            n_p = int(df["participant_id"].nunique())
        n_rows = manifest.get("rows")
        if n_rows is None and isinstance(df, pd.DataFrame):
            n_rows = len(df)
        if n_p is not None and n_rows is not None:
            parts.append(f"{int(n_p):,} participants · {int(n_rows):,} sessions")
        elif n_rows is not None:
            parts.append(f"{int(n_rows):,} sessions")
        return " · ".join(parts)

    prov = _extract_dataset_provenance(dataset)
    label = f"{scenario_name} (quick demo)" if dataset.get("is_quick_demo") else scenario_name
    parts = [label]

    p, s = prov.get("participants"), prov.get("sessions")
    if p is not None and s is not None:
        parts.append(f"{int(p)}×{int(s)}")
    elif isinstance(df, pd.DataFrame):
        parts.append(f"{len(df):,} sessions")

    if prov.get("seed") is not None:
        parts.append(f"seed {int(prov['seed'])}")

    params = prov.get("params") if isinstance(prov.get("params"), dict) else None
    defaults = prov.get("default_params") if isinstance(prov.get("default_params"), dict) else None
    if params is not None:
        if defaults is not None:
            changed = [
                f"{k}={_fmt_param(v)}"
                for k, v in params.items()
                if k not in defaults or abs(float(v) - float(defaults[k])) > 1e-9
            ]
            if changed:
                parts.append(", ".join(changed))
            elif params:
                parts.append("default knobs")
        elif params:
            parts.append(", ".join(f"{k}={_fmt_param(v)}" for k, v in params.items()))

    return " · ".join(parts)


def set_active_dataset(dataset: dict[str, Any]) -> None:
    """Sync a loaded dataset bundle into ``st.session_state['dataset']``."""
    st.session_state["dataset"] = dataset


# ---- YAML error line lookup ----------------------------------------------------------------------------------
def _parse_yaml_path(path: str) -> list[str | int]:
    tokens: list[str | int] = []
    for part in path.strip().split("."):
        if not part:
            continue
        m = re.match(r"^([^\[\]]*)(.*)$", part)
        if not m:
            return []
        head, rest = m.group(1), m.group(2)
        if head:
            tokens.append(head)
        while rest:
            bm = re.match(r"^\[(\d+)\](.*)$", rest)
            if not bm:
                return []
            tokens.append(int(bm.group(1)))
            rest = bm.group(2)
    return tokens


def yaml_error_line(yaml_text: str, path: str) -> int | None:
    """Map a validation path (e.g. ``nodes.grip.mean`` or ``nodes.hand_speed.noise[0].sd``) to a 1-based line number.

    Returns ``None`` safely if the YAML cannot be parsed or the path does not exist in the document.
    """
    if not yaml_text or not path or not path.strip():
        return None
    tokens = _parse_yaml_path(path)
    if not tokens:
        return None
    try:
        from ruamel.yaml import YAML

        doc = YAML().load(yaml_text)
    except Exception:
        return None
    if doc is None:
        return None

    cur: Any = doc
    line_0: int | None = None
    for tok in tokens:
        if isinstance(cur, dict):
            key = str(tok)
            if key not in cur:
                return None
            lc = getattr(cur, "lc", None)
            lc_data = getattr(lc, "data", None) if lc is not None else None
            if isinstance(lc_data, dict) and key in lc_data and lc_data[key]:
                line_0 = int(lc_data[key][0])
            elif lc is not None and getattr(lc, "line", None) is not None:
                line_0 = int(lc.line)
            cur = cur[key]
        elif isinstance(cur, list):
            if isinstance(tok, int):
                idx = tok
            elif isinstance(tok, str) and tok.isdigit():
                idx = int(tok)
            else:
                return None
            if idx < 0 or idx >= len(cur):
                return None
            lc = getattr(cur, "lc", None)
            lc_data = getattr(lc, "data", None) if lc is not None else None
            if isinstance(lc_data, dict) and idx in lc_data and lc_data[idx]:
                line_0 = int(lc_data[idx][0])
            elif lc is not None and getattr(lc, "line", None) is not None:
                line_0 = int(lc.line)
            cur = cur[idx]
        else:
            return None

    return (line_0 + 1) if line_0 is not None else None


def node_yaml_snippet(sc: Scenario, node_name: str) -> str:
    """Return the formatted YAML snippet for a single node."""
    nodes = sc.raw.get("nodes", {})
    if node_name not in nodes:
        return ""
    return yaml.safe_dump({node_name: nodes[node_name]}, sort_keys=False, allow_unicode=True)


def describe_noise_layers(sc: Scenario, cs: CompiledScenario, node_name: str) -> list[dict[str, str]]:
    """Build a domain-agnostic summary list of noise layers for a node."""
    node = cs.nodes[node_name]
    raw_node = sc.raw.get("nodes", {}).get(node_name, {})
    raw_noise = raw_node.get("noise", []) if isinstance(raw_node, dict) else []
    rows: list[dict[str, str]] = []
    for idx, layer in enumerate(node.noise):
        raw_item = raw_noise[idx] if idx < len(raw_noise) and isinstance(raw_noise[idx], dict) else {}
        extras = {
            k: v for k, v in raw_item.items() if k not in ("type", "field", "shared")
        }
        detail_parts = [f"{k}={v}" for k, v in extras.items()]
        rows.append(
            {
                "Order": str(idx + 1),
                "Noise type": layer.type.name,
                "Target field": layer.field or "(whole channel)",
                "Shared dropout": layer.shared or "—",
                "Parameters": ", ".join(detail_parts) if detail_parts else "—",
            }
        )
    return rows


def list_saved_datasets() -> list[Path]:
    """Find ``features.parquet`` files under ``out/``, newest first."""
    if not OUT_DIR.exists():
        return []
    found = list(OUT_DIR.rglob("features.parquet"))
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


def load_dataset_bundle(
    features_path: Path,
    fallback_stages: list[tuple[str, float]] | None = None,
    fallback_label: str = "label",
) -> dict[str, Any]:
    """Load a saved dataset folder containing ``features.parquet`` and optional metadata."""
    df = pd.read_parquet(features_path)
    folder = features_path.parent
    manifest: dict[str, Any] | None = None
    manifest_path = folder / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = None

    stages: list[tuple[str, float]] | None = None
    label_node = fallback_label
    scenario_name = manifest.get("scenario") if isinstance(manifest, dict) else folder.name
    stages_source = "fallback"

    resolved_yaml = folder / "scenario.resolved.yaml"
    sc_saved: Scenario | None = None
    if resolved_yaml.exists():
        try:
            sc_saved = Scenario.from_yaml(resolved_yaml)
            cs_saved = sc_saved.compiled
            stages = list(cs_saved.stages)
            label_node = cs_saved.label_node
            scenario_name = sc_saved.name
            stages_source = "scenario.resolved.yaml"
        except Exception:
            sc_saved = None

    if stages is None and fallback_stages:
        stages = list(fallback_stages)
        stages_source = "current scenario"

    raw_dir = folder / "raw"
    raw_sessions = list_raw_sessions(raw_dir) if raw_dir.exists() else []

    provenance: dict[str, Any] | None = None
    if not (isinstance(manifest, dict) and manifest.get("source") == "real recordings") and (
        isinstance(manifest, dict) or sc_saved is not None
    ):
        m = manifest if isinstance(manifest, dict) else {}
        m_params = m.get("params")
        prov_params = (
            {str(k): float(v) for k, v in m_params.items()}
            if isinstance(m_params, dict)
            else ({str(k): float(v) for k, v in sc_saved.params.items()} if sc_saved is not None else None)
        )
        p_val = m.get("participants")
        if p_val is None and sc_saved is not None:
            p_val = sc_saved.spec.population.participants
        s_val = m.get("sessions_per_participant")
        if s_val is None and sc_saved is not None:
            s_val = sc_saved.spec.population.sessions_per_participant
        provenance = {
            "yaml_hash": "",
            "rules_hash": _rules_hash(sc_saved.raw) if sc_saved is not None else "",
            "spec_hash": str(m.get("spec_hash") or (sc_saved.spec_hash if sc_saved is not None else "")),
            "scenario_name": str(scenario_name or ""),
            "params": prov_params,
            "default_params": None,
            "seed": int(m["seed"]) if m.get("seed") is not None else None,
            "participants": int(p_val) if p_val is not None else None,
            "sessions": int(s_val) if s_val is not None else None,
        }

    return {
        "df": df,
        "features_path": features_path,
        "out_dir": folder,
        "manifest": manifest,
        "provenance": provenance,
        "stages": stages,
        "stages_source": stages_source,
        "label_node": label_node,
        "scenario_name": scenario_name,
        "warnings": (manifest or {}).get("warnings") or df.attrs.get("warnings") or {},
        "raw_dir": raw_dir if raw_dir.exists() else None,
        "raw_sessions": raw_sessions,
    }


def downsample_continuous(
    t: np.ndarray,
    clean: np.ndarray,
    obs: np.ndarray,
    max_points: int = 1600,
) -> tuple[pd.DataFrame, bool]:
    """Downsample a continuous channel while preserving outliers and NaN dropout gaps."""
    n = len(t)
    if n == 0:
        return pd.DataFrame({"t": [], "clean": [], "observed": []}), False
    if n <= max_points:
        return pd.DataFrame({"t": t, "clean": clean, "observed": obs}), False

    n_bins = max(2, max_points // 2)
    edges = np.linspace(0, n, n_bins + 1, dtype=np.int64)
    out_t: list[float] = []
    out_clean: list[float] = []
    out_obs: list[float] = []

    for i in range(n_bins):
        lo, hi = int(edges[i]), int(edges[i + 1])
        if hi <= lo:
            continue
        obs_slice = obs[lo:hi]
        finite = np.isfinite(obs_slice)
        if not finite.any():
            mid = (lo + hi) // 2
            out_t.append(float(t[mid]))
            out_clean.append(float(clean[mid]))
            out_obs.append(float("nan"))
        elif not finite.all():
            # Preserve dropout boundary: emit one finite point and one NaN point in order
            first_valid = lo + int(np.argmax(finite))
            first_nan = lo + int(np.argmax(~finite))
            for idx in sorted((first_valid, first_nan)):
                out_t.append(float(t[idx]))
                out_clean.append(float(clean[idx]))
                out_obs.append(float(obs[idx]))
        else:
            rel_min = int(np.argmin(obs_slice))
            rel_max = int(np.argmax(obs_slice))
            idxs = [lo + rel_min] if rel_min == rel_max else sorted((lo + rel_min, lo + rel_max))
            for idx in idxs:
                out_t.append(float(t[idx]))
                out_clean.append(float(clean[idx]))
                out_obs.append(float(obs[idx]))

    return pd.DataFrame({"t": out_t, "clean": out_clean, "observed": out_obs}), True


def downsample_single_series(
    t: np.ndarray,
    values: np.ndarray,
    max_points: int = 1600,
) -> tuple[pd.DataFrame, bool]:
    """Downsample a single continuous series (e.g. a hidden frame block)."""
    n = len(t)
    if n == 0:
        return pd.DataFrame({"t": [], "value": []}), False
    if n <= max_points:
        return pd.DataFrame({"t": t, "value": values}), False
    idx = np.linspace(0, n - 1, max_points, dtype=np.int64)
    return pd.DataFrame({"t": t[idx], "value": values[idx]}), True


def categorical_runs(
    t: np.ndarray,
    series: pd.Series,
    dt: float,
    max_runs: int = 1600,
) -> tuple[pd.DataFrame, bool]:
    """Run-length encode a categorical time series into ``[t_start, t_end, state, duration_s]``."""
    n = len(t)
    if n == 0:
        return pd.DataFrame(columns=["t_start", "t_end", "state", "duration_s"]), False

    labels = series.astype("object").where(series.notna(), MISSING_STATE_LABEL).to_numpy(dtype=object)
    changes = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [n]))

    downsampled = False
    if len(starts) > max_runs:
        # Coalesce by uniform frame sampling so Altair stays crisp and well under row limits
        sample_idx = np.linspace(0, n - 1, max_runs, dtype=np.int64)
        t_s = t[sample_idx]
        lbl_s = labels[sample_idx]
        ch = np.flatnonzero(lbl_s[1:] != lbl_s[:-1]) + 1
        s_i = np.concatenate(([0], ch))
        e_i = np.concatenate((ch, [len(t_s)]))
        t_start = t_s[s_i]
        t_end = np.where(e_i < len(t_s), t_s[np.minimum(e_i, len(t_s) - 1)], t[-1] + dt)
        states = lbl_s[s_i]
        downsampled = True
    else:
        t_start = t[starts]
        t_end = np.where(ends < n, t[np.minimum(ends, n - 1)], t[-1] + dt)
        states = labels[starts]

    dur = np.maximum(0.0, t_end - t_start)
    return (
        pd.DataFrame(
            {
                "t_start": t_start,
                "t_end": t_end,
                "state": states,
                "duration_s": dur,
            }
        ),
        downsampled,
    )


def clear_param_widgets() -> None:
    """Drop Step 2/4 widget states so they re-seed cleanly from session state values."""
    prefixes = ("param_slider_", "param_num_")
    exact_keys = (
        "pop_participants_input",
        "pop_sessions_input",
        "pop_seed_input",
        "gen_participants_input",
        "gen_sessions_input",
        "gen_seed_input",
    )
    for key in list(st.session_state):
        s_key = str(key)
        if s_key.startswith(prefixes) or s_key in exact_keys:
            del st.session_state[key]


def _sync_overrides_from_spec(spec: Any) -> None:
    """Sync parameter overrides, population and output folder defaults from a full or draft spec."""
    prev_overrides = st.session_state.get("param_overrides", {})
    prev_defaults = st.session_state.get("applied_param_defaults", {})
    new_overrides: dict[str, float] = {}
    for k, raw_def in spec.params.items():
        new_def = float(raw_def)
        if k in prev_overrides and k in prev_defaults:
            user_changed = abs(float(prev_overrides[k]) - float(prev_defaults[k])) > 1e-9
            new_overrides[k] = float(prev_overrides[k]) if user_changed else new_def
        else:
            new_overrides[k] = new_def

    st.session_state["param_overrides"] = new_overrides
    st.session_state["applied_param_defaults"] = {k: float(v) for k, v in spec.params.items()}
    clear_param_widgets()
    pop = (int(spec.population.participants), int(spec.population.sessions_per_participant))
    if st.session_state.get("applied_population") != pop:
        st.session_state["pop_participants"], st.session_state["pop_sessions"] = pop
    if st.session_state.get("applied_name") != spec.name:
        st.session_state["gen_out_dir"] = f"out/gui_{spec.name}"
    st.session_state["applied_population"] = pop
    st.session_state["applied_name"] = spec.name
    st.session_state.pop("diagram_focus_node", None)


def sync_overrides_to_scenario(sc: Scenario) -> None:
    """Keep a parameter override only if the user changed it from the previous YAML default."""
    _sync_overrides_from_spec(sc.spec)


# ---- editing the working scenario (Build view) ---------------------------------------------------------------
UNDO_LIMIT = 40


def set_working_text(text: str) -> None:
    """Make ``text`` the working scenario (valid full scenario or valid draft)."""
    st.session_state["validated_yaml"] = text
    st.session_state["yaml_draft"] = text
    st.session_state.pop("yaml_editor", None)  # the YAML editor re-seeds itself from yaml_draft
    source = st.session_state.get("validated_source")
    sc, _, issues = compile_yaml_text(text, source)
    if sc is not None and not issues:
        sync_overrides_to_scenario(sc)
    else:
        draft_cs, _ = compile_draft_yaml(text, source)
        if draft_cs is not None:
            _sync_overrides_from_spec(draft_cs.spec)


def apply_edit(new_text: str, message: str, select: str | None = None) -> None:
    """Apply a Build-view change: remember the old text for Undo, switch to the new one, queue a toast."""
    old = st.session_state.get("validated_yaml", "")
    if new_text == old:
        return
    undo = st.session_state.setdefault("undo_stack", [])
    undo.append((old, message))
    del undo[:-UNDO_LIMIT]
    st.session_state["redo_stack"] = []
    set_working_text(new_text)
    st.session_state["_build_toast"] = message
    if select is not None:
        st.session_state["build_selected"] = select


def undo_edit() -> None:
    undo = st.session_state.get("undo_stack") or []
    if not undo:
        return
    text, message = undo.pop()
    st.session_state.setdefault("redo_stack", []).append((st.session_state.get("validated_yaml", ""), message))
    set_working_text(text)
    st.session_state["_build_toast"] = f"Undone: {message}"


def redo_edit() -> None:
    redo = st.session_state.get("redo_stack") or []
    if not redo:
        return
    text, message = redo.pop()
    st.session_state.setdefault("undo_stack", []).append((st.session_state.get("validated_yaml", ""), message))
    set_working_text(text)
    st.session_state["_build_toast"] = f"Redone: {message}"


def has_unsaved_changes() -> bool:
    """True when the working scenario differs from the file it was loaded from."""
    path = st.session_state.get("selected_scenario_path", "")
    if not path or not Path(path).exists():
        return True
    return Path(path).read_text(encoding="utf-8") != st.session_state.get("validated_yaml", "")


SHIPPED_SCENARIOS = {"tovertafel_demo.yaml", "machine_wear.yaml"}


def is_shipped_scenario(file_name_or_path: str | Path) -> bool:
    """True when ``file_name_or_path`` refers to one of the shipped example scenarios."""
    raw = str(file_name_or_path).strip()
    if not raw:
        return False
    name = Path(raw).name
    if name.endswith(".yml"):
        name = name.removesuffix(".yml") + ".yaml"
    elif not name.endswith(".yaml"):
        name = f"{name}.yaml"
    return name in SHIPPED_SCENARIOS


def save_scenario_as(file_name: str, overwrite: bool = False, *, text: str | None = None) -> Path:
    """Write the working scenario (or ``text``) to ``scenarios/<file_name>`` and make that file the selected scenario.

    The scenario's ``name:`` is set to the file name (it names output folders). Raises ``FileExistsError`` when:
    - targeting a shipped scenario file (``SHIPPED_SCENARIOS``) without ``overwrite=True`` (even if currently loaded),
    - targeting an existing user file that is not the currently loaded file without ``overwrite=True``.
    Raises ``ValueError`` for a bad file name.
    """
    from sdg import edit as E

    stem = file_name.strip().removesuffix(".yaml").removesuffix(".yml")
    if not stem or not stem.replace("-", "_").isidentifier():
        raise ValueError("Use letters, digits, '-' and '_' only for the file name (e.g. my_demo).")
    path = SCENARIOS_DIR / f"{stem}.yaml"
    current = st.session_state.get("selected_scenario_path", "")
    same_as_current = bool(current) and Path(current).resolve() == path.resolve()
    if path.exists() and not overwrite:
        if is_shipped_scenario(path.name):
            raise FileExistsError(
                f"scenarios/{path.name} is a shipped example scenario. "
                "Pick another name, or tick overwrite to replace it."
            )
        if not same_as_current:
            raise FileExistsError(f"scenarios/{path.name} already exists.")
    if text is None:
        text = st.session_state.get("validated_yaml", "")
    if E.load(text).get("name") != stem:
        text = E.set_field(text, ["name"], stem)
    SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    st.session_state["validated_source"] = str(path)
    st.session_state["selected_scenario_path"] = str(path)
    st.session_state["_pending_scenario_select"] = str(path)
    set_working_text(text)
    return path


def new_scenario_from_template(file_name: str, *, blank: bool = False) -> Path:
    """Create ``scenarios/<file_name>`` from the starter template (or blank template if ``blank=True``) and load it."""
    from importlib.resources import files  # the same templates shipped inside sdg/templates/

    stem = file_name.strip().removesuffix(".yaml").removesuffix(".yml")
    if not stem or not stem.replace("-", "_").isidentifier():
        raise ValueError("Use letters, digits, '-' and '_' only for the file name (e.g. my_scenario).")
    path = SCENARIOS_DIR / f"{stem}.yaml"
    if path.exists():
        raise FileExistsError(f"scenarios/{path.name} already exists.")
    if blank:
        text = (
            files("sdg")
            .joinpath("templates/blank.yaml")
            .read_text(encoding="utf-8")
            .replace("name: new_scenario", f"name: {stem}", 1)
        )
    else:
        text = (
            files("sdg")
            .joinpath("templates/starter.yaml")
            .read_text(encoding="utf-8")
            .replace("name: starter", f"name: {stem}", 1)
        )
    SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    load_scenario_into_state(path)
    st.session_state["_pending_scenario_select"] = str(path)
    return path


def new_blank_scenario(file_name: str) -> Path:
    """Create ``scenarios/<file_name>`` as a completely empty fresh scenario and load it."""
    return new_scenario_from_template(file_name, blank=True)


def load_scenario_into_state(path: Path) -> None:
    """Load a scenario file from disk into session state and reset per-scenario overrides."""
    text = read_scenario_text(path)
    st.session_state["selected_scenario_path"] = str(path)
    st.session_state.pop("yaml_editor", None)
    st.session_state["yaml_draft"] = text
    st.session_state["validated_yaml"] = text
    st.session_state["validated_source"] = str(path)
    sc, _, _ = compile_yaml_text(text, str(path))
    clear_param_widgets()
    spec = sc.spec if sc is not None else None
    if spec is None:
        draft_cs, _ = compile_draft_yaml(text, str(path))
        if draft_cs is not None:
            spec = draft_cs.spec
    if spec is not None:
        defaults = {k: float(v) for k, v in spec.params.items()}
        st.session_state["param_overrides"] = dict(defaults)
        st.session_state["applied_param_defaults"] = dict(defaults)
        st.session_state["pop_participants"] = int(spec.population.participants)
        st.session_state["pop_sessions"] = int(spec.population.sessions_per_participant)
        st.session_state["gen_out_dir"] = f"out/gui_{spec.name}"
        st.session_state["applied_population"] = (
            int(spec.population.participants), int(spec.population.sessions_per_participant)
        )
        st.session_state["applied_name"] = spec.name
    else:
        st.session_state["param_overrides"] = {}
        st.session_state["applied_param_defaults"] = {}
        st.session_state["pop_participants"] = 50
        st.session_state["pop_sessions"] = 2
        st.session_state["gen_out_dir"] = "out/gui_run"
    # Reset preview window, diagram focus and the Build view's history when switching scenarios
    st.session_state["undo_stack"] = []
    st.session_state["redo_stack"] = []
    st.session_state["preview_baseline"] = None
    st.session_state.pop("build_selected", None)
    st.session_state.pop("preview_window_key", None)
    st.session_state.pop("diagram_focus_node", None)


def init_session_state() -> None:
    """Initialise Streamlit session state once on first run."""
    files = list_scenario_files()
    if "active_step" not in st.session_state:
        st.session_state["active_step"] = PIPELINE_STEPS[0][0]
    if "seed" not in st.session_state:
        st.session_state["seed"] = 42
    if "dataset" not in st.session_state:
        st.session_state["dataset"] = None
    if "run_history" not in st.session_state:
        st.session_state["run_history"] = []
    if "preview_baseline" not in st.session_state:
        st.session_state["preview_baseline"] = None
    if "preview_participant" not in st.session_state:
        st.session_state["preview_participant"] = 0
    if "preview_session" not in st.session_state:
        st.session_state["preview_session"] = 0

    if "selected_scenario_path" not in st.session_state:
        if files:
            # Prefer tovertafel_demo.yaml if present, else first scenario
            default_file = next((f for f in files if f.name == "tovertafel_demo.yaml"), files[0])
            load_scenario_into_state(default_file)
        else:
            st.session_state["selected_scenario_path"] = ""
            st.session_state.pop("yaml_editor", None)
            st.session_state["yaml_draft"] = ""
            st.session_state["validated_yaml"] = ""
            st.session_state["validated_source"] = None
            st.session_state["param_overrides"] = {}
            st.session_state["applied_param_defaults"] = {}
            st.session_state["pop_participants"] = 50
            st.session_state["pop_sessions"] = 2
            st.session_state["gen_out_dir"] = "out/gui_run"
