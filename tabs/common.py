"""Shared app state (ExplorerContext) and the Layer/Head segmented picker used across the first four tabs."""
from dataclasses import dataclass

import streamlit as st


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


def head_picker(ctx):
    """Render the layer and head selectors and return (layer, head, window_size)."""
    a, b = st.columns(2)
    with a:
        layer = st.segmented_control(
            "Layer",
            range(1, ctx.layers + 1),
            default=1,
            required=True,
            key="layer",
            persist_state="session",
            size="small",
            width="stretch",
        )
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
