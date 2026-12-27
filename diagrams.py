"""Custom HTML/SVG visuals: Query/Key token strips, Attention arrows & list, Query–key scores matrix, 
Inside a query–key score bars, and Token contributions table."""
import html
import math

import streamlit as st

from canvas import canvas

PAGE = 8  # Tokens per diagram or matrix side. Longer inputs are paged.


def token_strip(labels, selected, role, key, enabled=None, first=0):
    """Render every token as a clickable button to select a query or key."""
    enabled = len(labels) if enabled is None else enabled
    buttons = [
        f'<button type="button" data-{role}="{i}" class="{"on" if i == selected else ""}" '
        f'aria-pressed="{str(i == selected).lower()}" {"" if first <= i < enabled else "disabled"}>'
        f'<small>{i+1}</small>{html.escape(label)}</button>'
        for i, label in enumerate(labels)
    ]
    canvas(
        f'<div class="scroll strip" role="group" aria-label="{role.title()} token">'
        + "".join(buttons)
        + "</div>",
        key,
    )


def token_page(label, count, focus, key):
    """Page through long inputs, keeping the active token visible when it changes."""
    if count <= PAGE:
        return range(count)
    pages = math.ceil(count / PAGE)
    if st.session_state.get(f"{key}_focus") != focus or st.session_state.get(key, 1) > pages:
        st.session_state[f"{key}_focus"] = focus
        st.session_state[key] = focus // PAGE + 1
    with st.container(horizontal=True, vertical_alignment="center"):
        note = st.empty()
        page = st.pagination(pages, key=key, width=260, persist_state="session")
    chosen = range((page - 1) * PAGE, min(page * PAGE, count))
    note.caption(f"{label} {chosen.start+1}–{chosen.stop} of {count}", width="content")
    return chosen


def short(label, limit=9):
    """Truncate long token labels for diagram axes."""
    return label if len(label) <= limit else label[: limit - 1] + "…"


def ink(weight, peak):
    """Map an attention weight onto a green color ramp and stroke width."""
    strength = math.sqrt(weight / peak) if peak else 0
    rgb = [round(a + (b - a) * strength) for a, b in zip((146, 184, 161), (0, 135, 68))]
    return f"rgb({rgb[0]},{rgb[1]},{rgb[2]})", 1.3 + 3.7 * strength


def diagram(elements, width, height, description, key, font_size):
    """Wrap SVG markup inside a responsive scrollable canvas."""
    # The viewBox scales the drawing with its card, within limits that keep text legible.
    canvas(
        f'<div class="scroll"><svg xmlns="http://www.w3.org/2000/svg" role="group" '
        f'aria-label="{description}" viewBox="0 0 {width:.0f} {height:.0f}" fill="#17202c" '
        f'style="width:100%;font-size:{font_size}px;min-width:{width:.0f}px;max-width:{width*1.2:.0f}px">'
        + "".join(elements)
        + "</svg></div>",
        key,
    )


def token_button(i, query, label):
    """Render an accessible clickable SVG group for selecting a query token."""
    return (
        f'<g data-query="{i}" role="button" tabindex="0" class="{"on" if i == query else ""}" '
        f'aria-label="Use token {i+1}, {label}, as the query"><title>{i+1} · {label}</title>'
    )


def arc_diagram(labels, query, weights):
    """Draw curved attention arcs from the selected query back to eligible keys."""
    peak = max(weights.values())
    cards = []
    for i, label in enumerate(labels):
        edge = ""
        pct = "masked"
        if i in weights:
            weight = weights[i]
            color, stroke = ink(weight, peak)
            edge = f' data-weight="{weight}" data-color="{color}" data-stroke="{stroke}"'
            pct = f"{weight:.2%}"
        label = html.escape(label)
        cards.append(
            f'<button type="button" data-query="{i}"{edge} class="{"on" if i == query else ""}" '
            f'aria-pressed="{str(i == query).lower()}" aria-label="Token {i+1}, {label}, {pct}" '
            f'title="{i+1} · {label}"><span>{label}</span><small>{pct}</small></button>'
        )
    canvas(
        f'<div class="scroll"><div class="arc-grid" role="group" aria-label="Attention back to tokens" '
        f'style="max-width:{len(labels)*112+28}px"><svg aria-hidden="true"></svg>'
        + "".join(cards)
        + "</div></div>",
        "arcs",
    )


def link_diagram(labels, query, weights):
    """Draw a parallel list of query-to-key lines with exact attention percentages."""
    indices = range(len(labels))
    names = {i: html.escape(short(labels[i])) for i in indices}
    peak = max(weights.values())
    count = len(indices)
    side = 120
    font_size = 13 if count > 8 else 14
    row_height = 27 if count > 8 else 32
    height = max(270, 40 + row_height * count)
    left, right = side + 8, side + 128
    step = (height - 36) / count
    place = {i: 36 + (row + 0.5) * step for row, i in enumerate(indices)}
    lines, text = [], [
        f'<text x="{side}" y="18" text-anchor="end" fill="#465360">Query</text>'
        f'<text x="{right+8}" y="18" fill="#465360">Key</text>'
        f'<text x="{right+side+66}" y="18" text-anchor="end" fill="#465360">Attention</text>'
    ]
    for i in indices:
        y = place[i]
        pct = "masked"
        if i in weights:
            weight = weights[i]
            pct = f"{weight:.2%}"
            color, thickness = ink(weight, peak)
            lines.append(
                (
                    weight,
                    f'<line x1="{left}" y1="{place[query]}" x2="{right}" y2="{y}" '
                    f'stroke="{color}" stroke-width="{thickness}"/>',
                )
            )
        label = f'{i+1}: "{names[i]}"'
        tone = "#17202c" if i in weights else "#626d78"
        text.append(
            token_button(i, query, html.escape(labels[i]))
            + f'<rect x="0" y="{y-13}" width="{side+4}" height="26" rx="5" '
            f'fill="{"#0057e7" if i == query else "transparent"}"/>'
            f'<text x="{side}" y="{y+5}" text-anchor="end" '
            f'fill="{"#ffffff" if i == query else "#465360"}">{label}</text></g>'
            f'<text x="{right+8}" y="{y+5}" fill="{tone}">{label}</text>'
            f'<text x="{right+side+66}" y="{y+5}" text-anchor="end" fill="{tone}">{pct}</text>'
        )
    lines = [markup for _, markup in sorted(lines)]
    diagram(lines + text, right + side + 70, height, "Lines from the query to each key", "links", font_size)


def neuron_view(labels, query, key, q, k, divisor, first_key):
    """Trace the selected query-key pair through its coordinate products and causal softmax."""
    products = q * k[key]
    scores = k[: query + 1] @ q
    scaled = scores / divisor
    probabilities = scaled[first_key:].softmax(0)
    lanes = []
    vector_peak = max(q.abs().max(), k[key].abs().max())
    for name, vector, peak in (
        ("Query", q, vector_peak),
        ("Key", k[key], vector_peak),
        ("Product", products, products.abs().max()),
    ):
        cells = []
        scale = float(peak) or 1
        for dim, value in enumerate(vector.tolist()):
            height = 15 * abs(value) / scale
            y = 16 - height if value >= 0 else 16
            color = "#0057E7" if value >= 0 else "#D62D20"
            cells.append(
                f'<rect x="{dim*6}" y="{y}" width="5" height="{height}" fill="{color}">'
                f'<title>Dimension {dim+1} · {name} {value:+.4f}</title></rect>'
            )
        lanes.append(
            f'<div class="vector"><b>{name}<br><small>±{float(peak):.2g}</small></b><svg viewBox="0 0 {q.numel()*6} 32" '
            f'preserveAspectRatio="none" role="img" aria-label="{name} by dimension">'
            '<path d="M0 16 H9999" stroke="#a8b3c0" stroke-width=".5"/>'
            + "".join(cells)
            + "</svg></div>"
        )
    bars = []
    for i, probability in enumerate(probabilities.tolist(), start=first_key):
        label = f'{i+1}: "{html.escape(labels[i])}"'
        bars.append(
            f'<button type="button" data-key="{i}" class="{"on" if i == key else ""}" '
            f'aria-pressed="{str(i == key).lower()}" title="{html.escape(f"{i+1}: {labels[i]}")}">'
            f'<span>{label}</span><i aria-hidden="true" style="width:{probability:.6%}"></i>'
            f"<strong>{probability:.2%}</strong></button>"
        )
    canvas(
        '<div class="scroll neuron-panel"><div class="neurons"><section>'
        f'<h4>Query {query+1}: "{html.escape(labels[query])}" × Key {key+1}: "{html.escape(labels[key])}"</h4>'
        '<div class="vectors">'
        + "".join(lanes)
        + "</div>"
        f"<p>Q·K <b>{float(scores[key]):+.3f}</b> → logit <b>{float(scaled[key]):+.3f}</b>"
        f" → attention <b>{float(probabilities[key-first_key]):.2%}</b></p></section>"
        '<section><h4>Attention by key</h4><div class="key-attention">'
        + "".join(bars)
        + "</div></section></div></div>",
        "neuron_view",
    )


def score_matrix(scores, labels, query, key, columns, rows, name, window=None, probability=False):
    """Render a query-by-key heatmap of signed scores or post-softmax probabilities."""
    peak = max(float(scores.tril().abs().max()), 1e-10)

    def header(i, scope, chosen):
        label = html.escape(labels[i])
        return (
            f'<th scope="{scope}" title="{i+1} · {label}" class="{"on" if chosen else ""}">'
            f'<small>{i+1}:</small> "{label}"</th>'
        )

    width = 118 + 84 * len(columns)
    parts = [
        f'<div class="scroll" style="max-height:510px"><div class="matrix-frame" '
        f'style="min-width:{118+46*len(columns)}px;max-width:{width}px">'
        '<div class="matrix-axis key-axis">Key</div><div class="matrix-axis query-axis">Query</div>'
        f'<table aria-label="{name}: queries in rows, keys in columns">'
        '<colgroup><col style="width:86px"></colgroup><thead><tr>'
    ]
    parts += [header(j, "col", j == key) for j in columns]
    parts.append("</tr></thead><tbody>")
    for j in rows:
        parts.append("<tr>" + header(j, "row", j == query))
        for i in columns:
            if i > j or (window and j - i >= window):
                parts.append('<td class="masked" aria-label="Masked token">×</td>')
                continue
            value = scores[j, i].item()
            size = 24 * math.sqrt(abs(value) / peak)
            if value < 0:
                size *= math.sqrt(math.pi) / 2  # Match square area to circle area.
            style = "positive" if value >= 0 else "negative"
            state = "col pair" if (j, i) == (query, key) else "col" if i == key else ""
            display = f"{value:.2%}" if probability else f"{value:+.2f}"
            pair = html.escape(f"Query {j+1} {labels[j]}, key {i+1} {labels[i]}, {display}")
            parts.append(
                f'<td class="{state}"><button type="button" data-query="{j}" data-key="{i}" '
                f'title="{pair}" aria-label="{pair}"><i><b class="{style}" '
                f'style="width:{size:.1f}px;height:{size:.1f}px"></b></i>{display}</button></td>'
            )
        parts.append("</tr>")
    parts.append("</tbody></table></div></div>")
    canvas("".join(parts), name)


def contribution_table(positions, labels, edges, descriptions):
    """Render a sortable table of per-key scores, attention weights, and vector norms."""
    attention = "A<sub>qk</sub>"
    weighted = attention + " V<sub>k</sub>"
    headers = [
        "k",
        "Token",
        "Q<sub>q</sub> K<sub>k</sub><sup>T</sup>",
        attention,
        f"‖{weighted}‖<sub>2</sub>",
        f"‖{weighted} W<sub>h</sub><sup>O</sup>‖<sub>2</sub>",
    ]
    parts = [
        '<div class="scroll" style="max-height:410px"><table class="contrib" aria-label="Token contributions"><thead><tr>'
    ]
    for formula, (name, description) in zip(headers, descriptions.items(), strict=True):
        parts.append(
            f'<th scope="col" data-name="{html.escape(name)}" data-description="{html.escape(description)}">'
            f'<button aria-description="{html.escape(description)}" aria-label="Sort by {name}">{formula}</button></th>'
        )
    parts.append("</tr></thead><tbody>")
    for i, score, weight, norm, write in zip(
        positions,
        edges.scores.tolist(),
        edges.weights.tolist(),
        edges.weighted_values.norm(dim=1).tolist(),
        edges.write_norms.tolist(),
        strict=True,
    ):
        parts.append(f'<tr><td data-value="{i+1}">{i+1}</td><td>{html.escape(labels[i])}</td>')
        for value, precision in ((score, 5), (weight, 8), (norm, 5), (write, 5)):
            parts.append(f'<td data-value="{value}">{value:.{precision}f}</td>')
        parts.append("</tr>")
    canvas(
        "".join(parts)
        + '</tbody></table></div><div class="column-tip" popover="manual" role="tooltip"><strong></strong><span></span></div>',
        "contribution_values",
    )
