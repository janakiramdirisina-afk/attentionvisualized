"""Shared app state (ExplorerContext) and the Layer/Head segmented picker used across the first four tabs."""
from dataclasses import dataclass

import streamlit as st

from diagrams import token_strip


@dataclass(frozen=True)
class ExplorerContext:
    """Active model, run state, and selection indices shared across explorer tabs."""

    model_name: str
    tokenizer: object
    model: object
    run: dict
    steps: list
    current: dict
    context: list
    labels: list
    layers: int
    heads: int
    is_neo: bool
    divisor: float
    query: int
    key: int
    ranked: object
    full: object
    nucleus: object
    cutoff: float
    count: int


def layer_picker(ctx):
    """Render the shared layer selector."""
    return st.segmented_control(
        "Layer",
        range(1, ctx.layers + 1),
        default=1,
        required=True,
        key="layer",
        persist_state="session",
        size="small",
        width="stretch",
    )


def head_picker(ctx):
    """Render the layer and head selectors and return (layer, head, window_size)."""
    a, b = st.columns(2)
    with a:
        layer = layer_picker(ctx)
    with b:
        head = st.segmented_control(
            "Head",
            range(1, ctx.heads + 1),
            default=1,
            required=True,
            key="head",
            persist_state="session",
            size="small",
            width="stretch",
        )
    window = None
    if ctx.is_neo:
        kind = ctx.model.config.attention_layers[layer - 1]
        window = ctx.model.config.window_size if kind == "local" else None
        st.caption(f"Local attention · {window}-token window" if window else "Global attention")
    return layer, head, window


def key_picker(ctx, slot, window):
    """Render eligible keys in the reserved slot above the layer and head controls."""
    first_key = max(0, ctx.query + 1 - window) if window else 0
    key = st.session_state.key = max(first_key, ctx.key)
    with slot:
        st.markdown(
            "**Key token** · Click the token to compare with the query. Only keys visible to this head can be selected."
        )
        token_strip(ctx.labels, key, "key", "key_strip", enabled=ctx.query + 1, first=first_key)
    return key, first_key
