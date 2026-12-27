"""Attention tab: renders 'Attention back to tokens' arcs and 'Query → key connections' percentages."""
import streamlit as st

from diagrams import arc_diagram, link_diagram
from interpretability import contributions
from model import token_label
from tabs.common import head_picker


def render_attention_tab(ctx):
    """Render the per-head attention arc and link views for the selected query."""
    layer, head, _ = head_picker(ctx)
    edges = contributions(ctx.model, ctx.run, layer - 1, head - 1, ctx.query)
    weights = dict(zip(edges.positions.tolist(), edges.weights.tolist(), strict=True))
    st.markdown(
        f"Where **{token_label(ctx.query + 1, ctx.labels[ctx.query])}** looks in layer {layer}, head {head}. "
        "Darker, thicker lines carry more attention. Click any token to make it the query."
    )
    a, b = st.columns([3, 2])
    with a, st.card(
        "Attention back to tokens",
        caption="Tokens in reading order. Each arc runs from the query back to a token it can see.",
    ):
        arc_diagram(ctx.labels, ctx.query, weights)
    with b, st.card(
        "Query → key connections",
        caption="The same weights as a list, for comparing exact percentages.",
    ):
        link_diagram(ctx.labels, ctx.query, weights)
    st.caption(
        "Softmax turns each head’s scores for eligible keys into attention weights that sum to 100%."
    )
