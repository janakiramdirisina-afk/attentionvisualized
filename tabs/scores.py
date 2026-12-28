"""Query–key scores tab: renders the clickable Layer/Head heatmap with the Softmax pre/post toggle."""
import streamlit as st
import torch

from diagrams import score_matrix, token_page
from model import head_vectors
from tabs.common import head_picker


def render_scores_tab(ctx):
    """Render the clickable query-by-key score/attention heatmap for one head."""
    columns = rows = range(len(ctx.labels))
    if len(ctx.labels) > 64:
        rows = token_page("Query rows", len(ctx.labels), ctx.query, "matrix_columns")
        columns = token_page("Key columns", len(ctx.labels), ctx.key, "matrix_rows")
    layer, head, window = head_picker(ctx)
    q, k = head_vectors(ctx.model, ctx.steps, layer - 1, head - 1, ctx.heads)
    logits = (q @ k.T) / ctx.divisor
    if ctx.is_neo:
        attention = ctx.model.transformer.h[layer - 1].attn.attention
        eligible = attention.bias[0, 0, : len(ctx.labels), : len(ctx.labels)]
    else:
        positions = torch.arange(len(ctx.labels), device=logits.device)
        eligible = positions[:, None] >= positions
    post = st.toggle(
        "Softmax",
        value=True,
        key="scores_post_softmax",
        persist_state="session",
        help="Turn off to see pre-softmax scores.",
    )
    if post:
        values = logits.masked_fill(~eligible, -torch.inf).softmax(dim=-1)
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
    st.markdown("Rows are queries and columns are keys. Click a cell to select that pair.")
    with st.card(f"Layer {layer} · Head {head} · {title}", caption=caption):
        score_matrix(
            values,
            ctx.labels,
            ctx.query,
            ctx.key,
            columns,
            rows,
            "head_matrix",
            window,
            probability=post,
        )
    st.caption(f"{legend} × marks a key this query cannot attend to.")
