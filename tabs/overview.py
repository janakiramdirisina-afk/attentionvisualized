"""Interactive map of one transformer block and the model's next-token output."""
from html import escape

import streamlit as st

from canvas import canvas
from model import token_label, visible
from tabs.common import head_picker
from tabs.pipeline import _visible_indices
from tabs.scores import head_scores


ATTENTION_VIEW = ":material/account_tree: Attention walkthrough"
SCORES_VIEW = ":material/grid_on: Query–key scores"
MLP_VIEW = ":material/functions: MLP walkthrough"
BLUE = "#0057E7"
GREEN = "#008744"
RED = "#D62D20"
ORANGE = "#FFA700"
INK = "#17202C"
MUTED = "#526174"


def _text(x, y, label, *, color=INK, size=13, anchor="start", bold=False):
    weight = 600 if bold else 400
    return (
        f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}" '
        f'font-weight="{weight}">{escape(label)}</text>'
    )


def _route(x1, y1, x2, y2, color, width=2, opacity=0.55, dashed=False):
    mid = (x1 + x2) / 2
    return (
        f'<path d="M{x1} {y1} C{mid} {y1} {mid} {y2} {x2} {y2}" fill="none" '
        f'stroke="{color}" stroke-width="{width}" opacity="{opacity}"'
        + (' stroke-dasharray="5 4"' if dashed else '') + '/>'
    )


def _link(target, label, body):
    return f'<g data-view="{target}" role="button" tabindex="0" aria-label="{label}"><title>{label}</title>{body}</g>'


def _box(x, y, width, height, color, label, target):
    return _link(target, f"Open {label}", (
        f'<rect class="overview-hit" x="{x}" y="{y}" width="{width}" height="{height}" '
        f'rx="10" fill="{color}" fill-opacity=".08" stroke="{color}"/>'
        + _text(x + width / 2, y + height / 2 + 5, label, color=color, anchor="middle", bold=True)
    ))


def _overview_markup(ctx, layer, head, probabilities, eligible):
    indices = _visible_indices(len(ctx.labels))
    count = len(indices)
    matrix_x, matrix_y = 454, 180
    cell = 24
    matrix_size = count * cell
    values_y = matrix_y + matrix_size + 62
    junction = 670
    parts = [
        '<div class="scroll block-overview"><svg viewBox="0 0 1220 472" preserveAspectRatio="xMinYMin meet" '
        'role="group" aria-label="Transformer block diagram">',
        _text(19, 38, "Input embeddings" if layer == 1 else "Block input", bold=True, size=15),
        _text(228, 38, f"Multi-head attention · Head {head} of {ctx.heads}", bold=True, size=15),
        _text(822, 38, "Feed-forward", bold=True, size=15),
        _text(987, 38, "Next-token probabilities", bold=True, size=15),
        _text(matrix_x + matrix_size / 2, 119, "Key tokens", color=RED, anchor="middle", bold=True),
        _text(matrix_x - 15, 164, "Query tokens", color=BLUE, anchor="end", bold=True),
        _route(145, 138, 155, 89, MUTED, dashed=True),
        _route(155, 89, 793, 89, MUTED, dashed=True),
        _text(394, 80, "Attention residual", color=MUTED, anchor="middle"),
        _route(803, 107, 947, 107, MUTED, dashed=True),
        _text(858, 99, "MLP residual", color=MUTED, anchor="middle"),
    ]
    displayed = [index for index in indices if index is not None]
    peak = max(float(probabilities[displayed][:, displayed].max()), 1e-10)
    matrix = [
        f'<rect class="overview-hit" x="{matrix_x-6}" y="{matrix_y-7}" '
        f'width="{matrix_size+12}" height="{matrix_size+42}" rx="9" fill="#fff" stroke="#cbd5e2"/>'
    ]
    query_labels = []
    for axis_index, index in enumerate(indices):
        y = matrix_y + axis_index * cell + cell / 2
        if index is None:
            parts.extend((_text(130, y + 5, "⋮", anchor="end"), _text(430, y + 5, "⋮", color=BLUE, anchor="end")))
            parts.append(_text(matrix_x + axis_index * cell + cell / 2, matrix_y - 12, "…", color=RED, anchor="middle"))
        else:
            label = ctx.labels[index]
            short = label if len(label) <= 12 else label[:11] + "…"
            token = f"{index + 1} · {short}"
            parts.append(_text(130, y + 5, token, color=GREEN if index == ctx.query else INK, anchor="end"))
            key_x = matrix_x + axis_index * cell + cell / 2
            key_lane = 150 - axis_index * 3
            parts.append(_route(139, y, 208, y, MUTED, 5, .25))
            parts.append(_route(235, y - 7, matrix_x - 7, y, BLUE, 1.4, .54))
            parts.append(
                f'<path d="M235 {y} C290 {y} 282 {key_lane} 346 {key_lane} '
                f'H{key_x-6} Q{key_x} {key_lane} {key_x} {key_lane+6} V{matrix_y-23}" '
                f'fill="none" stroke="{RED}" stroke-width="1.25" opacity=".52"/>'
            )
            parts.append(_route(235, y + 7, 600, values_y, GREEN, 1.3, .40))
            query_labels.append(
                '<g class="overview-query-label">'
                + _text(matrix_x - 15, y + 5, token, color=BLUE, anchor="end", size=12, bold=index == ctx.query)
                + '</g>'
            )
            parts.append(_text(key_x, matrix_y - 12, str(index + 1), color=RED, anchor="middle"))
            for name, color, offset in (("Q", BLUE, -7), ("K", RED, 0), ("V", GREEN, 7)):
                parts.append(_text(221, y + offset + 4, name, color=color, size=10, bold=True))
        for j, key in enumerate(indices):
            x = matrix_x + j * cell
            top = matrix_y + axis_index * cell
            if index is None or key is None:
                glyph = "⋱" if index is None and key is None else "⋮" if index is None else "…"
                matrix.append(_text(x + cell / 2, top + 17, glyph, color=MUTED, anchor="middle"))
                continue
            allowed = bool(eligible[index, key])
            weight = float(probabilities[index, key])
            color = BLUE if allowed else MUTED
            opacity = .12 + .82 * (weight / peak) ** .5 if allowed else .1
            title = f"Query {token_label(index+1, ctx.labels[index])}, key {token_label(key+1, ctx.labels[key])}"
            title += f" · {weight:.2%}" if allowed else " · masked"
            matrix.append(
                f'<rect x="{x+2}" y="{top+2}" width="{cell-4}" height="{cell-4}" rx="5" '
                f'fill="{color}" fill-opacity="{opacity:.3f}"><title>{escape(title)}</title></rect>'
            )
    matrix.append(_text(matrix_x + matrix_size / 2, matrix_y + matrix_size + 22, "Attention ↗", color=BLUE, anchor="middle", bold=True))
    parts.extend(query_labels)
    parts.append(_link("scores", "Open Query–key scores", "".join(matrix)))
    center = matrix_y + matrix_size / 2
    parts.extend((
        _text(601, values_y + 20, "Values", color=GREEN, anchor="end", bold=True),
        _route(600, values_y, junction - 13, center, GREEN, 2.2, .78),
        _route(matrix_x + matrix_size + 8, center, junction - 13, center, BLUE, 2.2, .78),
        _route(junction - 13, center, junction, center, BLUE, 2.2, .78),
        f'<circle cx="{junction-13}" cy="{center}" r="3" fill="{BLUE}"/>',
        _box(junction, center - 23, 110, 46, BLUE, "Attention output", "attention"),
        _route(780, center, 811, center, ORANGE, 3),
        _route(793, 89, 793, center - 8, MUTED, dashed=True),
        _route(803, center, 803, 107, MUTED, dashed=True),
        _route(947, 107, 947, center - 7, MUTED, dashed=True),
        _text(794, center - 8, "+", color=MUTED, anchor="middle", bold=True),
        _box(812, center - 23, 105, 46, GREEN, "MLP", "mlp"),
        _route(917, center, 957, center, GREEN, 3),
        _text(952, center - 19, "+", color=MUTED, anchor="middle", bold=True),
        _route(957, center, 976, center, MUTED, 2),
        _text(983, 87, f"{ctx.layers - layer} later blocks" if layer < ctx.layers else "Final block", color=MUTED, size=12),
    ))
    for i, (token_id, probability) in enumerate(zip(ctx.ranked[:5].tolist(), ctx.full[:5].tolist())):
        y = 132 + i * 48
        label = visible(token_id, ctx.tokenizer)
        parts.extend((
            _text(987, y, label if len(label) <= 18 else label[:17] + "…"),
            _text(1193, y, f"{probability:.2%}", color=GREEN, anchor="end", bold=i == 0),
            _route(987, y + 11, 987 + probability * 206, y + 11, GREEN, 4, .8),
        ))
    return "".join(parts) + "</svg></div>"


def render_overview_tab(ctx):
    """Show attention pathways, the MLP, and next-token probabilities."""
    layer, head, _ = head_picker(ctx)
    _, _, _, eligible, probabilities = head_scores(ctx, layer, head)
    canvas(
        _overview_markup(ctx, layer, head, probabilities, eligible),
        "block_overview",
        views={"attention": ATTENTION_VIEW, "scores": SCORES_VIEW, "mlp": MLP_VIEW},
    )
    st.caption("The matrix shows this head’s attention weights. Next-token probabilities come from the full model.")
