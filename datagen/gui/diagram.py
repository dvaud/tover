"""Readable 3-column SVG diagram for scenarios (Hidden factors -> Measurements -> Result)."""

from __future__ import annotations

import html

from sdg.validate import CompiledScenario


def _font_size(label: str, base: float = 13.5) -> float:
    if len(label) > 22:
        return 11.0
    if len(label) > 17:
        return 12.2
    return base


def _ancestors(cs: CompiledScenario, name: str) -> set[str]:
    seen: set[str] = set()
    stack = list(cs.nodes[name].parents)
    while stack:
        cur = stack.pop()
        if cur in seen or cur not in cs.nodes:
            continue
        seen.add(cur)
        stack.extend(cs.nodes[cur].parents)
    return seen


def _descendants(cs: CompiledScenario, name: str) -> set[str]:
    children_of: dict[str, list[str]] = {}
    for p, c in cs.edges:
        children_of.setdefault(p, []).append(c)
    seen: set[str] = set()
    stack = list(children_of.get(name, ()))
    while stack:
        cur = stack.pop()
        if cur in seen or cur not in cs.nodes:
            continue
        seen.add(cur)
        stack.extend(children_of.get(cur, ()))
    return seen


def build_overview_svg(
    cs: CompiledScenario,
    focus: str | None = None,
    whole_chain: bool = False,
) -> str:
    """Build a crisp, self-contained left-to-right SVG with three columns:
    Hidden factors -> Measurements -> Result (features -> model -> predicted target).

    When ``focus`` is set to a node name:
    - ``whole_chain=False`` (default) highlights only ``focus`` and its direct inputs/outputs.
    - ``whole_chain=True`` highlights all upstream ancestors and downstream descendants, keeping direct
      links solid and rendering indirect chain links lighter and dashed.
    """
    blocks = list(cs.blocks)
    channels = list(cs.channels)
    label_node = cs.label_node

    if focus is not None and focus not in cs.nodes:
        focus = None

    direct_parents = set(cs.nodes[focus].parents) if focus else set()
    direct_children = {c for p, c in cs.edges if p == focus} if focus else set()
    direct_nodes = ({focus} | direct_parents | direct_children) if focus else set(cs.nodes)

    if focus and whole_chain:
        ancestors = _ancestors(cs, focus)
        descendants = _descendants(cs, focus)
        active_nodes = {focus} | ancestors | descendants
    else:
        ancestors = set()
        descendants = set()
        active_nodes = direct_nodes

    chain_reaches_channels = bool(focus and whole_chain and any(ch in descendants for ch in channels))

    # ---- Layout geometry -----------------------------------------------------
    width = 980
    col1_x, col1_w = 104, 212  # Hidden factors (left gutter x=14..100 for arcs + compare path)
    col2_x, col2_w = 428, 200  # Measurements
    col3_x, col3_w = 746, 212  # Result pipeline

    header_h = 64
    top_y = header_h + 12

    block_gap = 10
    block_heights = [46 if n == label_node else 36 for n in blocks]
    blocks_total_h = sum(block_heights) + block_gap * max(0, len(blocks) - 1)

    chan_h = 42
    chan_gap = 20
    channels_total_h = len(channels) * chan_h + chan_gap * max(0, len(channels) - 1)

    res_h = 54
    res_gap = 30
    result_total_h = 3 * res_h + 2 * res_gap

    body_h = max(blocks_total_h, channels_total_h, result_total_h, 220)
    bottom_pad = 86
    height = int(top_y + body_h + bottom_pad)

    # Compute node rectangles: name -> (x, y, w, h)
    rects: dict[str, tuple[float, float, float, float]] = {}

    y_cur = top_y + (body_h - blocks_total_h) / 2.0
    for name, bh in zip(blocks, block_heights, strict=True):
        rects[name] = (float(col1_x), y_cur, float(col1_w), float(bh))
        y_cur += bh + block_gap

    y_cur = top_y + (body_h - channels_total_h) / 2.0
    for name in channels:
        rects[name] = (float(col2_x), y_cur, float(col2_w), float(chan_h))
        y_cur += chan_h + chan_gap

    res_y0 = top_y + (body_h - result_total_h) / 2.0
    res_rects = {
        "features": (float(col3_x), res_y0, float(col3_w), float(res_h)),
        "model": (float(col3_x), res_y0 + res_h + res_gap, float(col3_w), float(res_h)),
        "predicted": (float(col3_x), res_y0 + 2 * (res_h + res_gap), float(col3_w), float(res_h)),
    }

    # Index lookup for arc depth calculation
    block_idx = {n: i for i, n in enumerate(blocks)}
    chan_idx = {n: i for i, n in enumerate(channels)}

    # ---- SVG assembly --------------------------------------------------------
    parts: list[str] = [
        '<div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:12px 10px 8px 10px;overflow-x:auto;">',
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'style="width:100%;max-width:{width}px;height:auto;display:block;margin:0 auto;'
        f'font-family:-apple-system,BlinkMacSystemFont,\'Segoe UI\',Roboto,Helvetica,Arial,sans-serif;">',
        "<defs>",
        # Arrowhead markers
        _marker("sdg-arr-muted", "#94a3b8"),
        _marker("sdg-arr-dim", "#cbd5e1"),
        _marker("sdg-arr-in", "#0f766e"),
        _marker("sdg-arr-out", "#1d4ed8"),
        _marker("sdg-arr-in-soft", "#0d9488"),
        _marker("sdg-arr-out-soft", "#3b82f6"),
        _marker("sdg-arr-pipe", "#475569"),
        _marker("sdg-arr-target", "#b91c1c"),
        "</defs>",
    ]

    # Subtle column panels & headers
    col_specs = [
        (col1_x - 10, col1_w + 20, "Hidden factors", "Not measured directly", "#f1f5f9"),
        (col2_x - 10, col2_w + 20, "Measurements", "Recorded by sensors (+ noise)", "#eff6ff"),
        (col3_x - 10, col3_w + 20, "Result", "What the model does", "#fefce8"),
    ]
    for cx, cw, title, subtitle, bg in col_specs:
        parts.append(
            f'<rect x="{cx}" y="6" width="{cw}" height="{top_y + body_h - 2}" '
            f'rx="10" fill="{bg}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        mid_x = cx + cw / 2.0
        parts.append(
            f'<text x="{mid_x:.1f}" y="29" text-anchor="middle" font-size="15" '
            f'font-weight="700" fill="#0f172a">{html.escape(title)}</text>'
        )
        parts.append(
            f'<text x="{mid_x:.1f}" y="47" text-anchor="middle" font-size="11.5" '
            f'fill="#475569">{html.escape(subtitle)}</text>'
        )

    # ---- Edges (draw dimmed first, indirect next, direct on top) -------------
    dim_edges: list[str] = []
    indirect_edges: list[str] = []
    hi_edges: list[str] = []

    def _classify_edge(src: str, dst: str) -> tuple[str, str, str, float, float, str]:
        """Return (layer, stroke, marker_id, stroke_width, opacity, dasharray)."""
        if focus is None:
            return "dim", "#94a3b8", "sdg-arr-muted", 1.35, 0.58, ""
        if dst == focus:
            return "hi", "#0f766e", "sdg-arr-in", 2.4, 0.95, ""
        if src == focus:
            return "hi", "#1d4ed8", "sdg-arr-out", 2.4, 0.95, ""
        if whole_chain and dst in ancestors:
            return "indirect", "#0d9488", "sdg-arr-in-soft", 1.7, 0.62, "5,3"
        if whole_chain and src in descendants:
            return "indirect", "#3b82f6", "sdg-arr-out-soft", 1.7, 0.62, "5,3"
        return "dim", "#cbd5e1", "sdg-arr-dim", 1.0, 0.16, ""

    for src, dst in cs.edges:
        if src not in rects or dst not in rects:
            continue
        sx, sy, sw, sh = rects[src]
        dx, dy, dw, dh = rects[dst]
        sy_mid = sy + sh / 2.0
        dy_mid = dy + dh / 2.0

        layer, stroke, marker, sw_px, op, dash = _classify_edge(src, dst)
        src_is_block = src in block_idx
        dst_is_block = dst in block_idx

        if src_is_block and dst_is_block:
            # Same column (Hidden -> Hidden): curved arc in left gutter (x = 34..96)
            span = abs(block_idx[dst] - block_idx[src])
            ctrl_x = max(32.0, col1_x - 20.0 - 11.0 * min(span, 5))
            d_path = (
                f"M {sx - 1:.1f},{sy_mid:.1f} "
                f"C {ctrl_x:.1f},{sy_mid:.1f} {ctrl_x:.1f},{dy_mid:.1f} {dx - 3:.1f},{dy_mid:.1f}"
            )
        elif not src_is_block and not dst_is_block:
            # Same column (Measurement -> Measurement): tidy arc just right of Column 2
            span = abs(chan_idx[dst] - chan_idx[src])
            ctrl_x = col2_x + col2_w + 24.0 + 12.0 * min(span, 4)
            d_path = (
                f"M {sx + sw + 1:.1f},{sy_mid + 4:.1f} "
                f"C {ctrl_x:.1f},{sy_mid + 4:.1f} {ctrl_x:.1f},{dy_mid - 4:.1f} {dx + dw + 3:.1f},{dy_mid - 4:.1f}"
            )
        else:
            # Cross-column (Hidden -> Measurement): smooth horizontal S-curve
            x1 = sx + sw + 1.0
            x2 = dx - 3.0
            cx_mid = (x1 + x2) / 2.0
            d_path = f"M {x1:.1f},{sy_mid:.1f} C {cx_mid:.1f},{sy_mid:.1f} {cx_mid:.1f},{dy_mid:.1f} {x2:.1f},{dy_mid:.1f}"

        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        edge_svg = (
            f'<path d="{d_path}" fill="none" stroke="{stroke}" stroke-width="{sw_px}"'
            f'{dash_attr} opacity="{op}" marker-end="url(#{marker})"/>'
        )
        if layer == "hi":
            hi_edges.append(edge_svg)
        elif layer == "indirect":
            indirect_edges.append(edge_svg)
        else:
            dim_edges.append(edge_svg)

    # Measurement -> Features edges
    fx, fy, fw, fh = res_rects["features"]
    fy_mid = fy + fh / 2.0
    for ch in channels:
        cx, cy, cw, ch_h = rects[ch]
        cy_mid = cy + ch_h / 2.0
        x1 = cx + cw + 1.0
        x2 = fx - 3.0
        cx_mid = (x1 + x2) / 2.0
        d_path = f"M {x1:.1f},{cy_mid:.1f} C {cx_mid:.1f},{cy_mid:.1f} {cx_mid:.1f},{fy_mid:.1f} {x2:.1f},{fy_mid:.1f}"
        if focus is None:
            layer, stroke, marker, sw_px, op, dash = "dim", "#60a5fa", "sdg-arr-muted", 1.5, 0.68, ""
        elif focus == ch:
            layer, stroke, marker, sw_px, op, dash = "hi", "#1d4ed8", "sdg-arr-out", 2.4, 0.95, ""
        elif whole_chain and ch in descendants:
            layer, stroke, marker, sw_px, op, dash = "indirect", "#3b82f6", "sdg-arr-out-soft", 1.7, 0.65, "5,3"
        else:
            layer, stroke, marker, sw_px, op, dash = "dim", "#cbd5e1", "sdg-arr-dim", 1.0, 0.16, ""
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        edge_svg = (
            f'<path d="{d_path}" fill="none" stroke="{stroke}" stroke-width="{sw_px}"'
            f'{dash_attr} opacity="{op}" marker-end="url(#{marker})"/>'
        )
        if layer == "hi":
            hi_edges.append(edge_svg)
        elif layer == "indirect":
            indirect_edges.append(edge_svg)
        else:
            dim_edges.append(edge_svg)

    # Result column internal arrows: Features -> Model -> Predicted
    pipe_op = (
        0.85
        if focus is None
        else (0.72 if (focus in channels or focus == label_node or chain_reaches_channels) else 0.22)
    )
    for a_key, b_key in [("features", "model"), ("model", "predicted")]:
        ax, ay, aw, ah = res_rects[a_key]
        bx, by, bw, _ = res_rects[b_key]
        xm = ax + aw / 2.0
        dim_edges.append(
            f'<line x1="{xm:.1f}" y1="{ay + ah + 1:.1f}" x2="{xm:.1f}" y2="{by - 3:.1f}" '
            f'stroke="#475569" stroke-width="1.9" opacity="{pipe_op}" marker-end="url(#sdg-arr-pipe)"/>'
        )

    # Dashed comparison path: Target -> Predicted target (routed cleanly around far-left & bottom)
    if label_node in rects:
        tx, ty, _, th = rects[label_node]
        px, py, pw, ph = res_rects["predicted"]
        ty_mid = ty + th / 2.0
        px_mid = px + pw / 2.0
        y_bot = top_y + body_h + 28.0
        x_left = 18.0
        r = 10.0

        cmp_hi = focus == label_node or (whole_chain and label_node in active_nodes)
        cmp_op = 0.95 if focus == label_node else (0.72 if cmp_hi else (0.55 if focus is None else 0.15))
        cmp_sw = 2.2 if focus == label_node else (1.7 if cmp_hi else 1.4)
        cmp_d = (
            f"M {tx - 1:.1f},{ty_mid:.1f} "
            f"L {x_left + r:.1f},{ty_mid:.1f} "
            f"Q {x_left:.1f},{ty_mid:.1f} {x_left:.1f},{ty_mid + r:.1f} "
            f"L {x_left:.1f},{y_bot - r:.1f} "
            f"Q {x_left:.1f},{y_bot:.1f} {x_left + r:.1f},{y_bot:.1f} "
            f"L {px_mid - r:.1f},{y_bot:.1f} "
            f"Q {px_mid:.1f},{y_bot:.1f} {px_mid:.1f},{y_bot - r:.1f} "
            f"L {px_mid:.1f},{py + ph + 4:.1f}"
        )
        cmp_svg = (
            f'<path d="{cmp_d}" fill="none" stroke="#b91c1c" stroke-width="{cmp_sw}" '
            f'stroke-dasharray="5,4" opacity="{cmp_op}" marker-end="url(#sdg-arr-target)"/>'
            f'<rect x="{width / 2 - 96:.1f}" y="{y_bot - 11:.1f}" width="192" height="20" '
            f'rx="10" fill="#f8fafc" opacity="{min(1.0, cmp_op + 0.25):.2f}"/>'
            f'<text x="{width / 2:.1f}" y="{y_bot + 3:.1f}" text-anchor="middle" '
            f'font-size="11.5" font-weight="600" fill="#b91c1c" opacity="{cmp_op}">'
            f"compare with true target</text>"
        )
        (hi_edges if cmp_hi else dim_edges).append(cmp_svg)

    parts.extend(dim_edges)
    parts.extend(indirect_edges)
    parts.extend(hi_edges)

    # ---- Draw Hidden factor & Measurement cards ------------------------------
    if not blocks:
        parts.append(
            f'<text x="{col1_x + col1_w / 2:.1f}" y="{top_y + body_h / 2 + 4:.1f}" text-anchor="middle" '
            f'font-size="12.5" font-style="italic" fill="#94a3b8">No hidden factors yet</text>'
        )
    for name in blocks:
        x, y, w, h = rects[name]
        is_target = name == label_node
        is_focus = name == focus
        if focus is None or name in direct_nodes:
            op = 1.0
        elif name in active_nodes:
            op = 0.88
        else:
            op = 0.18
        fs = _font_size(name)

        if is_target:
            fill = "#fef2f2"
            stroke = "#b91c1c"
            sw = 3.0 if is_focus else 2.2
            txt_col = "#7f1d1d"
        else:
            fill = "#ffffff"
            stroke = "#1d4ed8" if is_focus else "#64748b"
            sw = 2.8 if is_focus else 1.4
            txt_col = "#0f172a"

        parts.append(f'<g opacity="{op}">')
        if is_focus:
            parts.append(
                f'<rect x="{x - 3:.1f}" y="{y - 3:.1f}" width="{w + 6:.1f}" height="{h + 6:.1f}" '
                f'rx="10" fill="none" stroke="{stroke}" stroke-width="2" opacity="0.35"/>'
            )
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="8" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        )
        if is_target:
            parts.append(
                f'<text x="{x + w / 2:.1f}" y="{y + 19:.1f}" text-anchor="middle" '
                f'font-size="{fs}" font-weight="700" fill="{txt_col}">{html.escape(name)}</text>'
            )
            parts.append(
                f'<text x="{x + w / 2:.1f}" y="{y + 36:.1f}" text-anchor="middle" '
                f'font-size="11" font-weight="600" fill="#b91c1c">★ Target (predicted)</text>'
            )
        else:
            parts.append(
                f'<text x="{x + w / 2:.1f}" y="{y + h / 2 + 5:.1f}" text-anchor="middle" '
                f'font-size="{fs}" font-weight="600" fill="{txt_col}">{html.escape(name)}</text>'
            )
        parts.append("</g>")

    if not channels:
        parts.append(
            f'<text x="{col2_x + col2_w / 2:.1f}" y="{top_y + body_h / 2 + 4:.1f}" text-anchor="middle" '
            f'font-size="12.5" font-style="italic" fill="#94a3b8">No measurements yet</text>'
        )
    for name in channels:
        x, y, w, h = rects[name]
        is_focus = name == focus
        if focus is None or name in direct_nodes:
            op = 1.0
        elif name in active_nodes:
            op = 0.88
        else:
            op = 0.18
        fs = _font_size(name)
        stroke = "#1d4ed8" if is_focus else "#2563eb"
        sw = 2.8 if is_focus else 1.6

        parts.append(f'<g opacity="{op}">')
        if is_focus:
            parts.append(
                f'<rect x="{x - 3:.1f}" y="{y - 3:.1f}" width="{w + 6:.1f}" height="{h + 6:.1f}" '
                f'rx="22" fill="none" stroke="{stroke}" stroke-width="2" opacity="0.35"/>'
            )
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="19" fill="#dbeafe" stroke="{stroke}" stroke-width="{sw}"/>'
        )
        parts.append(
            f'<text x="{x + w / 2:.1f}" y="{y + h / 2 + 5:.1f}" text-anchor="middle" '
            f'font-size="{fs}" font-weight="700" fill="#1e3a8a">{html.escape(name)}</text>'
        )
        parts.append("</g>")

    # ---- Draw Result column cards --------------------------------------------
    pred_title = f"Predicted {label_node}" if label_node else "Predicted target"
    pred_sub = "Checked against true target" if label_node else "Choose a target in Build"
    res_cards = [
        ("features", "Summary features", "One row per session", "#fffbeb", "#d97706", "#78350f"),
        ("model", "Prediction model", "Learns from features only", "#fffbeb", "#d97706", "#78350f"),
        ("predicted", pred_title, pred_sub, "#fef2f2", "#b91c1c", "#7f1d1d"),
    ]
    for key, title, sub, fill, stroke, txt_col in res_cards:
        x, y, w, h = res_rects[key]
        if focus is None:
            op = 1.0
        elif key == "features" and (focus in channels or chain_reaches_channels):
            op = 1.0 if focus in channels else 0.88
        elif key == "predicted" and focus == label_node:
            op = 1.0
        elif focus in channels or focus == label_node or chain_reaches_channels:
            op = 0.65 if chain_reaches_channels else 0.45
        else:
            op = 0.22
        fs = _font_size(title, base=13.5)
        dash = ' stroke-dasharray="5,3"' if key == "predicted" else ""
        parts.append(f'<g opacity="{op}">')
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="10" fill="{fill}" stroke="{stroke}" stroke-width="1.8"{dash}/>'
        )
        parts.append(
            f'<text x="{x + w / 2:.1f}" y="{y + 23:.1f}" text-anchor="middle" '
            f'font-size="{fs}" font-weight="700" fill="{txt_col}">{html.escape(title)}</text>'
        )
        parts.append(
            f'<text x="{x + w / 2:.1f}" y="{y + 41:.1f}" text-anchor="middle" '
            f'font-size="11.5" fill="#475569">{html.escape(sub)}</text>'
        )
        parts.append("</g>")

    # ---- Concise one-line footer legend --------------------------------------
    legend_y = height - 16.0
    parts.append(_legend_svg(width, legend_y))

    parts.append("</svg></div>")
    return "".join(parts)


def _legend_svg(width: int, y: float) -> str:
    """One-line footer legend explaining node colours, direct/indirect arrows, and target path."""
    line_y = y - 18.0
    box_y = y - 9.0
    arrow_y = y - 4.0
    items = [
        f'<line x1="24" y1="{line_y:.1f}" x2="{width - 24}" y2="{line_y:.1f}" stroke="#e2e8f0" stroke-width="1"/>',
        # Hidden factor swatch
        f'<rect x="74" y="{box_y:.1f}" width="14" height="10" rx="2.5" fill="#ffffff" stroke="#64748b" stroke-width="1.3"/>',
        f'<text x="94" y="{y:.1f}" font-size="11" fill="#475569">Hidden factor</text>',
        # Target swatch
        f'<rect x="184" y="{box_y:.1f}" width="14" height="10" rx="2.5" fill="#fef2f2" stroke="#b91c1c" stroke-width="1.5"/>',
        f'<text x="204" y="{y:.1f}" font-size="11" fill="#475569">Target</text>',
        # Measurement swatch
        f'<rect x="256" y="{box_y:.1f}" width="16" height="10" rx="5" fill="#dbeafe" stroke="#2563eb" stroke-width="1.4"/>',
        f'<text x="278" y="{y:.1f}" font-size="11" fill="#475569">Measurement</text>',
        # Direct arrows (teal in, blue out)
        f'<line x1="370" y1="{arrow_y:.1f}" x2="392" y2="{arrow_y:.1f}" stroke="#0f766e" stroke-width="2" marker-end="url(#sdg-arr-in)"/>',
        f'<line x1="398" y1="{arrow_y:.1f}" x2="420" y2="{arrow_y:.1f}" stroke="#1d4ed8" stroke-width="2" marker-end="url(#sdg-arr-out)"/>',
        f'<text x="428" y="{y:.1f}" font-size="11" fill="#475569">Direct link (in / out)</text>',
        # Indirect chain arrow
        f'<line x1="560" y1="{arrow_y:.1f}" x2="584" y2="{arrow_y:.1f}" stroke="#3b82f6" stroke-width="1.6" stroke-dasharray="4,3" marker-end="url(#sdg-arr-out-soft)"/>',
        f'<text x="592" y="{y:.1f}" font-size="11" fill="#475569">Indirect chain</text>',
        # Compare target dashed path
        f'<line x1="690" y1="{arrow_y:.1f}" x2="714" y2="{arrow_y:.1f}" stroke="#b91c1c" stroke-width="1.6" stroke-dasharray="4,3" marker-end="url(#sdg-arr-target)"/>',
        f'<text x="722" y="{y:.1f}" font-size="11" fill="#475569">Compare with true target</text>',
    ]
    return '<g class="sdg-legend">' + "".join(items) + "</g>"


def _marker(marker_id: str, colour: str) -> str:
    return (
        f'<marker id="{marker_id}" viewBox="0 0 10 10" refX="8.5" refY="5" '
        f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        f'<path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{colour}"/>'
        f"</marker>"
    )


def svg_for_image(html: str) -> str:
    """Return just the ``<svg>`` from :func:`build_overview_svg`, with a light background painted inside it.

    Streamlit sanitises ``st.html`` / markdown HTML and strips inline SVG and data-URI images, so the diagram is
    shown with ``st.image(svg)``. The background rectangle keeps the dark text readable in dark mode.
    """
    start, end = html.index("<svg"), html.rindex("</svg>") + len("</svg>")
    svg = html[start:end]
    open_end = svg.index(">") + 1
    background = '<rect x="0" y="0" width="100%" height="100%" rx="10" fill="#f8fafc"/>'
    return svg[:open_end] + background + svg[open_end:]
