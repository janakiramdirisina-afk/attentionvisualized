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


def arc_diagram(labels, query, weights):
    """Draw curved attention arcs from the selected query back to eligible keys."""
    peak = max(weights.values())
    cards = []
    for i, label in enumerate(labels):
        edge = ""
        pct = "masked"
        if i in weights:
            weight = weights[i]
            relative = math.sqrt(weight / peak)
            edge = f' data-weight="{weight}" data-stroke="{0.45 + 1.55 * relative:.2f}"'
            edge += f' data-opacity="{0.3 + 0.65 * relative:.2f}"'
            pct = f"{weight:.2%}"
        label = html.escape(label)
        cards.append(
            f'<button type="button" data-query="{i}"{edge} class="{"on" if i == query else ""}" '
            f'aria-pressed="{str(i == query).lower()}" aria-label="Token {i+1}, {label}, {pct}" '
            f'title="{i+1} · {label}"><span>{label}</span><small>{pct}</small></button>'
        )
    canvas(
        f'<div class="scroll" style="max-height:340px"><div class="arc-grid" role="group" aria-label="Attention back to tokens" '
        f'style="max-width:{len(labels)*112+28}px"><svg aria-hidden="true"></svg>'
        + "".join(cards)
        + "</div></div>",
        "arcs",
    )


def score_matrix(scores, labels, query, key, columns, rows, name, window=None, *, probability, details):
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
    parts.append('<div class="score-detail neuron-panel" popover="manual" aria-label="Inside a query–key score"></div>')
    canvas("".join(parts), name, details=details)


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
