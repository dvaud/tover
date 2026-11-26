"""DAG construction, topological order and Mermaid / DOT export."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from .validate import CompiledScenario

SCOPES = ("participant", "session", "frame", "event")
SCOPE_RANK = {s: i for i, s in enumerate(SCOPES)}
SCOPE_TITLE = {
    "participant": "per participant",
    "session": "per session",
    "frame": "per frame",
    "event": "per event",
}


def find_cycle(nodes: list[str], parents: dict[str, set[str]]) -> list[str] | None:
    """Return one cycle as ``[a, b, ..., a]`` or ``None``."""
    WHITE, GREY, BLACK = 0, 1, 2
    colour = dict.fromkeys(nodes, WHITE)
    stack: list[str] = []

    def visit(n: str) -> list[str] | None:
        colour[n] = GREY
        stack.append(n)
        for p in sorted(parents.get(n, ())):
            if p not in colour:
                continue
            if colour[p] == GREY:
                i = stack.index(p)
                # stack holds child->parent order; reverse to read in arrow direction (parent -> child)
                cyc = [*stack[i:], p]
                return list(reversed(cyc))
            if colour[p] == WHITE:
                found = visit(p)
                if found:
                    return found
        stack.pop()
        colour[n] = BLACK
        return None

    for n in nodes:
        if colour[n] == WHITE:
            found = visit(n)
            if found:
                return found
    return None


def toposort(nodes: list[str], parents: dict[str, set[str]]) -> list[str]:
    """Kahn's algorithm; ties broken by the original (YAML) order so the result is stable."""
    pos = {n: i for i, n in enumerate(nodes)}
    indeg = {n: len([p for p in parents.get(n, ()) if p in pos]) for n in nodes}
    children: dict[str, list[str]] = {n: [] for n in nodes}
    for n in nodes:
        for p in parents.get(n, ()):
            if p in pos:
                children[p].append(n)
    ready = sorted([n for n in nodes if indeg[n] == 0], key=pos.get)
    out = []
    while ready:
        n = ready.pop(0)
        out.append(n)
        for c in children[n]:
            indeg[c] -= 1
            if indeg[c] == 0:
                ready.append(c)
                ready.sort(key=pos.get)
    if len(out) != len(nodes):
        cyc = find_cycle(nodes, parents)
        raise ValueError("cycle: " + " -> ".join(cyc or []))
    return out


# ---------------------------------------------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------------------------------------------
def _edge_label(cs: CompiledScenario, parent: str, child: str) -> str:
    sp, sc = cs.nodes[parent].scope, cs.nodes[child].scope
    return "" if sp == sc else f"{sp}→{sc}"


def to_mermaid(cs: CompiledScenario) -> str:
    """Mermaid flowchart: building blocks (rectangles) and channels (hexagons) grouped by scope."""
    nid = {n: f"n_{n}" for n in cs.nodes}
    lines = ["flowchart TD"]
    for scope in SCOPES:
        names = cs.order[scope]
        if not names:
            continue
        lines.append(f'  subgraph sc_{scope}["{SCOPE_TITLE[scope]}"]')
        for n in names:
            node = cs.nodes[n]
            kind = node.type + (" · categorical" if node.categorical else "")
            tag = " ★ label" if n == cs.label_node else ""
            text = f"{n}{tag}<br/><i>{kind}</i>"
            if node.observed:
                lines.append(f'    {nid[n]}{{{{"{text}"}}}}')
            else:
                lines.append(f'    {nid[n]}["{text}"]')
        lines.append("  end")
    for parent, child in cs.edges:
        lab = _edge_label(cs, parent, child)
        arrow = f" -->|{lab}| " if lab else " --> "
        lines.append(f"  {nid[parent]}{arrow}{nid[child]}")
    if cs.channels:
        lines.append('  FEATURES[("features per session")]')
        for ch in cs.channels:
            lines.append(f"  {nid[ch]} -. noise .-> FEATURES")
        lines.append('  MODEL(["regression → predicted label"])')
        lines.append("  FEATURES -.-> MODEL")
        lines.append(f"  {nid[cs.label_node]} -. compare .-> MODEL")
    lines.append("  classDef channel fill:#e8f1fb,stroke:#3c78b4,color:#0b2540")
    lines.append("  classDef block fill:#f4f4f4,stroke:#777,color:#222")
    lines.append("  classDef label stroke:#c0392b,stroke-width:3px")
    blocks = [nid[n] for n in cs.nodes if not cs.nodes[n].observed]
    chans = [nid[n] for n in cs.channels]
    if blocks:
        lines.append(f"  class {','.join(blocks)} block")
    if chans:
        lines.append(f"  class {','.join(chans)} channel")
    lines.append(f"  class {nid[cs.label_node]} label")
    return "\n".join(lines) + "\n"


def to_dot(cs: CompiledScenario, include_pipeline: bool = False) -> str:
    """Graphviz DOT. ``include_pipeline`` adds the features and regression nodes, like the Mermaid export."""
    lines = ["digraph scenario {", "  rankdir=TB;", '  node [fontname="Helvetica"];']
    for scope in SCOPES:
        names = cs.order[scope]
        if not names:
            continue
        lines.append(f"  subgraph cluster_{scope} {{")
        lines.append(f'    label="{SCOPE_TITLE[scope]}"; style=rounded; color="#999999";')
        for n in names:
            node = cs.nodes[n]
            shape = "hexagon" if node.observed else "box"
            fill = "#e8f1fb" if node.observed else "#f4f4f4"
            pen = ', penwidth=3, color="#c0392b"' if n == cs.label_node else ""
            tag = " ★ label" if n == cs.label_node else ""
            lines.append(f'    "{n}" [label="{n}{tag}\\n{node.type}", shape={shape}, style=filled, fillcolor="{fill}"{pen}];')
        lines.append("  }")
    for parent, child in cs.edges:
        lab = _edge_label(cs, parent, child)
        attr = f' [label="{lab}"]' if lab else ""
        lines.append(f'  "{parent}" -> "{child}"{attr};')
    if include_pipeline and cs.channels:
        lines.append('  "__features" [label="features per session", shape=cylinder, style=filled, fillcolor="#fff8e1"];')
        lines.append('  "__model" [label="regression → predicted label", shape=box, style="rounded,filled", fillcolor="#fff8e1"];')
        for ch in cs.channels:
            lines.append(f'  "{ch}" -> "__features" [style=dashed, label="noise"];')
        lines.append('  "__features" -> "__model" [style=dashed];')
        lines.append(f'  "{cs.label_node}" -> "__model" [style=dashed, label="compare", color="#c0392b"];')
    lines.append("}")
    return "\n".join(lines) + "\n"
