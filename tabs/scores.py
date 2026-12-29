"""Query–key scores tab: renders the clickable Layer/Head heatmap with the Softmax pre/post toggle."""
import streamlit as st
import torch

from diagrams import arc_diagram, score_matrix, token_page
from model import head_vectors
from tabs.common import head_picker, key_picker


def head_scores(ctx, layer, head):
    """Return the selected head’s vectors, scores, eligibility, and probabilities."""
    q, k = head_vectors(ctx.model, ctx.steps, layer - 1, head - 1, ctx.heads)
    logits = (q @ k.T) / ctx.divisor
    if ctx.is_neo:
        attention = ctx.model.transformer.h[layer - 1].attn.attention
        eligible = attention.bias[0, 0, : len(ctx.labels), : len(ctx.labels)]
    else:
        positions = torch.arange(len(ctx.labels), device=logits.device)
        eligible = positions[:, None] >= positions
    probabilities = logits.masked_fill(~eligible, -torch.inf).softmax(dim=-1)
    return q, k, logits, eligible, probabilities


def render_scores_tab(ctx):
    """Render the clickable query-by-key score/attention heatmap for one head."""
    key_slot = st.container(border=True, gap="xsmall")
    layer, head, window = head_picker(ctx)
    key, _ = key_picker(ctx, key_slot, window)
    columns = rows = range(len(ctx.labels))
    if len(ctx.labels) > 64:
        rows = token_page("Query rows", len(ctx.labels), ctx.query, "matrix_columns")
        columns = token_page("Key columns", len(ctx.labels), key, "matrix_rows")
    q, k, logits, eligible, probabilities = head_scores(ctx, layer, head)
    post = st.toggle(
        "Softmax",
        value=True,
        key="scores_post_softmax",
        persist_state="session",
        help="Turn off to see pre-softmax scores.",
    )
    if post:
        values = probabilities
        title = "Post-softmax attention"
        caption = "Each row sums to 100% across all eligible keys before rounding."
        legend = "Circle area shows the attention percentage."
    else:
        values = logits.masked_fill(~eligible, 0)
        title = "Pre-softmax scores"
        caption = (
            "GPT-Neo uses Q·K directly."
            if ctx.is_neo
            else "GPT-2 scales Q·K by dividing by √d_head."
        )
        legend = "Mark area shows score magnitude. Blue circles are positive and red squares are negative."
    st.markdown("Hover over a cell to inspect its coordinates. Click to pin the breakdown, and click away to dismiss it.")
    with st.card(f"Attention arcs · Layer {layer}, head {head}"):
        weights = {
            position: float(probabilities[ctx.query, position])
            for position in eligible[ctx.query].nonzero().flatten().tolist()
        }
        arc_diagram(ctx.labels, ctx.query, weights)
    details = {
        "scope": [ctx.model_name, layer, head, *ctx.context],
        "labels": ctx.labels,
        "queries": {str(row): q[row].tolist() for row in rows},
        "keys": k[list(columns)].tolist(),
        "firstColumn": columns[0],
        "rows": {
            str(row): {
                "first": first,
                "probabilities": probabilities[row, first : row + 1].tolist(),
            }
            for row in rows
            for first in [max(0, row + 1 - window) if window else 0]
        },
        "divisor": ctx.divisor,
    }
    with st.card(f"Layer {layer} · Head {head} · {title}", caption=caption):
        score_matrix(
            values,
            ctx.labels,
            ctx.query,
            key,
            columns,
            rows,
            "head_matrix",
            window,
            probability=post,
            details=details,
        )
    st.caption(f"{legend} × marks a key this query cannot attend to.")
