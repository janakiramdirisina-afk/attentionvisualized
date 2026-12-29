"""A matrix walkthrough of the selected layer's multi-head attention."""
from html import escape
import re

import streamlit as st
import torch

from model import project_qk, token_label
from tabs.common import head_picker


HEAD = r"d_{\mathrm{head}}"


@torch.inference_mode()
def attention_matrices(ctx, layer, head, window):
    block = ctx.model.transformer.h[layer]
    attention = block.attn.attention if ctx.is_neo else block.attn
    residual = torch.cat([step["hidden"][layer][0] for step in ctx.steps])
    inputs = block.ln_1(residual)
    query, key = project_qk(ctx.model, ctx.steps, layer)
    count = len(ctx.labels)
    width = query.shape[1] // ctx.heads
    channels = slice(head * width, (head + 1) * width)
    values = ctx.run["cache"].layers[layer].values[0, :, :count]
    positions = torch.arange(count, device=query.device)
    distance = positions[:, None] - positions
    eligible = distance >= 0
    if window is not None:
        eligible &= distance < window

    outputs = []
    for i, (q, k, v) in enumerate(zip(query.split(width, dim=1), key.split(width, dim=1), values)):
        raw_scores = (q @ k.T) / ctx.divisor
        weights = raw_scores.masked_fill(~eligible, -torch.inf).softmax(dim=-1)
        outputs.append(weights @ v)
        if i == head:
            selected_scores = raw_scores
            selected_weights = weights

    concat = torch.cat(outputs, dim=1)
    if ctx.is_neo:
        query_weights = attention.q_proj.weight.T[:, channels]
        projection = attention.out_proj
        output_weights = projection.weight.T
    else:
        query_weights = attention.c_attn.weight[:, channels]
        projection = attention.c_proj
        output_weights = projection.weight

    output = projection(concat)
    bias = projection.bias.reshape(1, -1)
    return (
        inputs, query_weights, query[:, channels], key[:, channels].T,
        selected_scores, selected_weights, values[head], outputs[head],
        concat, output_weights, bias, output, residual, residual + output,
    )


MATRIX_STYLE = """
<style>
.pipeline-matrices {display:flex;align-items:flex-start;gap:18px;overflow-x:auto;padding:4px 2px 12px}
.pipeline-operator {align-self:center;color:#526174;font-weight:600}
.pipeline-matrices figure {flex:none;margin:0;--tint:#f0f3f8;--edge:#64748b}
.pipeline-matrices figure.weights {--tint:#f5f0ff;--edge:#7655c4}
.pipeline-matrices figure.activation {--tint:#eef8f2;--edge:#008744}
.pipeline-matrices figcaption {text-align:center;font-size:.88rem;margin-bottom:8px}
.pipeline-matrices figcaption small {display:block;color:#526174;font-size:.72rem}
.pipeline-matrices table {border-collapse:separate;border-spacing:1px;font-size:.73rem;
  font-variant-numeric:tabular-nums;line-height:1.25}
.pipeline-matrices .compact table {font-size:.65rem}
.pipeline-matrices figure.concat {flex:1 0 100%;min-width:max-content}
.pipeline-matrices figure.concat table {width:100%}
.pipeline-matrices :is(td,th) {padding:3px 4px;text-align:center;white-space:nowrap}
.pipeline-matrices .compact :is(td,th) {padding:2px 3px}
.pipeline-matrices td {background:var(--tint);min-width:28px}
.pipeline-matrices td.corner {background:transparent}
.pipeline-matrices th {font-weight:500;color:#526174}
.pipeline-matrices th.label {max-width:65px;overflow:hidden;text-overflow:ellipsis}
.pipeline-matrices .concat thead th.label {max-width:none;overflow:visible;text-overflow:clip}
.pipeline-matrices tbody th.label {text-align:right}
.pipeline-matrices th.column-axis {padding-bottom:3px;border-bottom:1px solid var(--edge);position:relative}
.pipeline-matrices th.column-axis::before,.pipeline-matrices th.column-axis::after {
  content:"";position:absolute;bottom:-4px;height:4px;border-left:1px solid var(--edge)}
.pipeline-matrices th.column-axis::before {left:0}
.pipeline-matrices th.column-axis::after {right:0}
.pipeline-matrices th.row-axis {position:relative;vertical-align:middle;padding:0 9px 0 2px}
.pipeline-matrices .row-axis span {display:inline-block;writing-mode:vertical-rl;transform:rotate(180deg)}
.pipeline-matrices .row-axis.short span {writing-mode:horizontal-tb;transform:none}
.pipeline-matrices th.row-axis::after {content:"";position:absolute;inset:0 0 0 auto;width:5px;
  border:solid var(--edge);border-width:1px 0 1px 1px;pointer-events:none}
.pipeline-matrices td.gap {background:#f7f9fc;color:#526174}
.pipeline-matrices .product td[data-row]:is(:hover,:focus-visible) {
  background:#ffedc7;outline:1px solid #dc8700;outline-offset:-1px}
</style>
"""


def _visible_indices(count):
    if count <= 8:
        return list(range(count))
    return [*range(3), None, count - 2, count - 1]


def _matrix_name(name):
    """Render the walkthrough's fixed math identifiers with HTML scripts."""
    name = re.sub(r"\\(?:mathrm|mathsf)\{([^}]+)\}", r"\1", name)
    name = re.sub(r"_\{([^}]+)\}|_([A-Za-z])", lambda m: f"<sub>{m[1] or m[2]}</sub>", name)
    name = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", name)
    return name.replace(r"\Delta ", "Δ").replace(r"\ell", "ℓ")


def _matrix(name, values, row_labels, column_labels, axes, kind, role, *, shown_columns=None):
    rows, columns = values.shape
    row_indices = _visible_indices(rows)
    column_indices = _visible_indices(columns) if shown_columns is None else shown_columns
    if role == "concat":
        column_indices = (
            list(range(columns))
            if columns <= 12
            else [*range(6), None, *range(columns - 5, columns)]
        )
    row_positions = [i for i in row_indices if i is not None]
    column_positions = [j for j in column_indices if j is not None]
    display = values[row_positions][:, column_positions].float().tolist()
    cells = {
        (i, j): value
        for i, row in zip(row_positions, display)
        for j, value in zip(column_positions, row)
    }
    style = {"Weights": "weights", "Activation": "activation", "Input / output": "boundary"}[kind]
    compact = "compact" if max(rows, columns) > 6 else ""
    markup = [
        f'<figure class="{style} {role} {compact}"><figcaption>{_matrix_name(name)}'
        f'<small>{rows:,} × {columns:,} · {kind}</small></figcaption>',
        f'<table aria-label="{escape(name)}: {escape(axes[0])} by {escape(axes[1])}">'
        f'<thead><tr><td class="corner" colspan="2" rowspan="2" aria-hidden="true"></td>'
        f'<th class="column-axis" colspan="{len(column_indices)}">{escape(axes[1])}</th></tr><tr>',
    ]
    for j in column_indices:
        label = "…" if j is None else escape(column_labels[j])
        markup.append(f'<th scope="col" class="label" title="{label}" data-col="{j}">{label}</th>')
    markup.append("</tr></thead><tbody>")
    for row_number, i in enumerate(row_indices):
        label = "⋮" if i is None else escape(row_labels[i])
        markup.append("<tr>")
        if row_number == 0:
            short = " short" if len(row_indices) <= 3 else ""
            markup.append(
                f'<th class="row-axis{short}" rowspan="{len(row_indices)}">'
                f'<span>{escape(axes[0])}</span></th>'
            )
        markup.append(f'<th scope="row" class="label" title="{label}" data-row="{i}">{label}</th>')
        for j in column_indices:
            if i is None or j is None:
                symbol = "⋱" if i is None and j is None else "⋮" if i is None else "…"
                markup.append(f'<td class="gap">{symbol}</td>')
                continue
            value = cells[i, j]
            focusable = ' tabindex="0"' if role == "product" else ""
            accessible = f"{row_labels[i]}, {column_labels[j]}: {value:.7g}"
            markup.append(
                f'<td data-row="{i}" data-col="{j}" title="{escape(accessible)}"'
                f'{focusable}>{value:.3g}</td>'
            )
        markup.append("</tr>")
    return "".join(markup) + "</tbody></table></figure>"


def matrix_step(title, equation, matrices, *, operators=("×", "="), transform=None, formula=None, output_columns=None):
    step = f"pipeline-step-{title[0]}"
    is_sum = operators == ("+", "=")
    if len(matrices) == 1:
        roles = ("concat",)
    elif len(matrices) == 2:
        roles = ("left", "product")
    elif len(matrices) == 4:
        roles = ("left", "right", "bias", "product")
    else:
        roles = ("left", "right", "product")
    figures = []
    for index, ((name, values, rows, columns, axes, kind), role) in enumerate(zip(matrices, roles)):
        if index:
            op = operators[index - 1]
            figures.append(f'<span class="pipeline-operator" aria-hidden="true">{op}</span>')
        shown_columns = output_columns if role in {"right", "bias", "product"} else None
        figures.append(_matrix(name, values, rows, columns, axes, kind, role, shown_columns=shown_columns))

    styles = []
    if len(matrices) > 1:
        output = matrices[-1][1]
        rows, columns = (_visible_indices(size) for size in output.shape)
        if output_columns is not None:
            columns = output_columns

        def highlight(selector, targets):
            styles.append(
                f'#{step}:has(.product td{selector}:is(:hover,:focus-visible)) '
                f':is({targets}) {{background:#cee0ff;color:#17202c}}'
            )

        if is_sum or transform == "elementwise":
            for row in rows:
                for column in columns:
                    if row is not None and column is not None:
                        cell = f'[data-row="{row}"][data-col="{column}"]'
                        highlight(cell, f".left {cell}, .right {cell}")
        else:
            for row in rows:
                if row is not None:
                    selector = f'[data-row="{row}"]'
                    highlight(selector, f".left {selector}")
            for column in columns:
                if transform is None and column is not None:
                    selector = f'[data-col="{column}"]'
                    targets = f".right {selector}, .bias {selector}"
                    highlight(selector, targets)
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.latex(equation)
        if formula:
            st.latex(formula)
        st.html(
            MATRIX_STYLE + "<style>" + "".join(styles) + "</style>"
            + f'<div id="{step}" class="pipeline-matrices">' + "".join(figures) + "</div>"
        )


def render_pipeline_tab(ctx):
    """Show six steps from the normalized input to the updated residual stream."""
    layer, head, window = head_picker(ctx)
    matrices = attention_matrices(ctx, layer - 1, head - 1, window)
    inputs, wq, q, kt, scores, weights, v, single, concat, wo, bias, output, residual, updated = matrices
    tokens = [token_label(i + 1, text) for i, text in enumerate(ctx.labels)]
    features = [f"Feature {i + 1}" for i in range(inputs.shape[1])]
    head_features = [f"Feature {i + 1}" for i in range(q.shape[1])]
    channels = [f"Head {h + 1} · Feature {i + 1}" for h in range(ctx.heads) for i in range(q.shape[1])]
    q_name, k_name, v_name = f"Q_{{{head}}}", f"K_{{{head}}}", f"V_{{{head}}}"
    wq_name, single_name = rf"W_{{Q}}^{{({head})}}", rf"\mathrm{{head}}_{{{head}}}"
    input_name, output_name = r"\mathrm{Input}", r"\mathrm{Output}"
    concat_name = r"\mathrm{Concat}"
    score_name, attention_name = f"S_{{{head}}}", f"A_{{{head}}}"
    scale = "" if ctx.is_neo else rf" / \sqrt{{{HEAD}}}"

    st.caption(
        "Input is the residual stream after the layer’s attention input normalization. "
        "Output is the attention projection before the residual addition and MLP. "
        "Hover over a result cell to highlight the corresponding operands."
    )
    matrix_step("1 · Project into the selected head", rf"{input_name}\, {wq_name} + b_Q^{{({head})}} = {q_name}"
          if not ctx.is_neo else rf"{input_name}\, {wq_name} = {q_name}", [
        (input_name, inputs, tokens, features, ("Token", "Model feature"), "Input / output"),
        (wq_name, wq, features, head_features, ("Model feature", "Query feature"), "Weights"),
        (q_name, q, tokens, head_features, ("Query token", "Query feature"), "Activation"),
    ])
    st.caption("Keys and values use the same input with their own learned projections.")
    matrix_step("2 · Score queries against keys", rf"\left({q_name}{k_name}^{{\mathsf{{T}}}}\right){scale} = {score_name}", [
        (q_name, q, tokens, head_features, ("Query token", "Query feature"), "Activation"),
        (rf"{k_name}^{{\mathsf{{T}}}}", kt, head_features, tokens, ("Key feature", "Key token"), "Activation"),
        (score_name, scores, tokens, tokens, ("Query token", "Key token"), "Activation"),
    ])
    if ctx.is_neo:
        st.caption("GPT-Neo uses unscaled query–key scores.")
    matrix_step("3 · Apply masking and softmax, then weight the values",
          rf"\underbrace{{\operatorname{{softmax}}_{{\text{{row}}}}({score_name} + M)}}_{{{attention_name}}}\,{v_name} = {single_name}", [
        (attention_name, weights, tokens, tokens, ("Query token", "Key token"), "Activation"),
        (v_name, v, tokens, head_features, ("Key token", "Value feature"), "Activation"),
        (single_name, single, tokens, head_features, ("Query token", "Head feature"), "Activation"),
    ])
    matrix_step("4 · Concatenate the heads", rf"\operatorname{{concat}}(\mathrm{{head}}_1,\ldots,\mathrm{{head}}_{{{ctx.heads}}}) = {concat_name}", [
        (concat_name, concat, tokens, channels, ("Query token", "Head and feature"), "Activation"),
    ])
    matrix_step("5 · Project back to model width", rf"{concat_name}\, W_O + b_O = {output_name}", [
        (concat_name, concat, tokens, channels, ("Query token", "Head and feature"), "Activation"),
        (r"W_O", wo, channels, features, ("Head and feature", "Model feature"), "Weights"),
        (r"b_O", bias, ["Broadcast"], features, ("Bias row", "Model feature"), "Weights"),
        (output_name, output, tokens, features, ("Query token", "Model feature"), "Input / output"),
    ], operators=("×", "+", "="))
    st.caption("The same output bias row is added to every token.")
    matrix_step("6 · Add the residual",
          rf"R_{{\mathrm{{in}}}} + {output_name} = R_{{\mathrm{{attn}}}}", [
        (r"R_{\mathrm{in}}", residual, tokens, features, ("Token", "Model feature"), "Input / output"),
        (output_name, output, tokens, features, ("Token", "Model feature"), "Input / output"),
        (r"R_{\mathrm{attn}}", updated, tokens, features, ("Token", "Model feature"), "Input / output"),
    ], operators=("+", "="))
    st.caption("The skip connection uses the block input before normalization. The updated residual feeds the MLP sublayer.")

