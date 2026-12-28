"""Inside a query–key score tab: renders the Key token strip, 'Query and key coordinates' bars, and 'Attention by key' list."""
import streamlit as st

from diagrams import neuron_view, token_strip
from model import head_vectors
from tabs.common import head_picker


def render_coordinates_tab(ctx):
    """Render the key selector strip and coordinate-wise Q/K dot-product view."""
    layer, head, window = head_picker(ctx)
    q, k = head_vectors(ctx.model, ctx.steps, layer - 1, head - 1, ctx.heads)
    first_key = max(0, ctx.query + 1 - window) if window else 0
    key = st.session_state.key = max(first_key, ctx.key)
    with st.container(border=True, gap="xsmall"):
        st.markdown(
            "**Key token** · Click the token to compare with the query. Only keys visible to this head can be selected."
        )
        token_strip(ctx.labels, key, "key", "key_strip", enabled=ctx.query + 1, first=first_key)
    with st.card(
        f"Query and key coordinates · Layer {layer}, head {head}",
        caption=(
            "Multiply matching coordinates and sum them"
            + (
                " to get GPT-Neo’s score before softmax."
                if ctx.is_neo
                else ", then divide by the square root of dimension of query/key to get the score before softmax."
            )
            + " Blue is positive product and red is negative product. All of the product bars are"
            " added together to get the query–key dot product."
        ),
    ):
        neuron_view(ctx.labels, ctx.query, key, q[ctx.query], k, ctx.divisor, first_key)
