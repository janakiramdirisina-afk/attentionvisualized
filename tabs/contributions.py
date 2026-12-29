"""Compare next-token predictions before and after source-token ablation."""
import streamlit as st

from ablation import (
    ablated_logits,
    all_layers_ablated_logits,
    contributions,
    layer_ablated_logits,
)
from model import token_label
from tabs.next_token import render_ablation_predictions


def render_ablation_tab(ctx):
    """Render causal edge/layer/full-model ablation controls and probability deltas."""
    query = len(ctx.labels) - 1
    st.subheader(f"Ablate a source token → token {token_label(query + 1, ctx.labels[query])}")
    st.caption(
        "By removing a source token’s contribution from a head, you can see how much it changed the probability "
        "of a given token from being predicted as next in the sequence."
    )
    scope = st.segmented_control(
        "Scope",
        ["Single head", "All heads in one layer", "All layers and all heads"],
        default="All heads in one layer",
        required=True,
        key="ablation_scope",
    )
    single_head = scope == "Single head"
    all_layers = scope == "All layers and all heads"
    if single_head:
        st.latex(r"H_q^{(-k)}=H_q-A_{qk}V_k,\qquad \Delta p_t=p_t^{(-k)}-p_t")
        all_eq_a, all_eq_b = st.columns(2)
        all_eq_a.caption("`H_q^{(-k)}` — Head output with source token `k`’s contribution subtracted.")
        all_eq_b.caption(
            "`Δp_t` — Change in the target token’s post-softmax probability (percentage points; "
            "negative means `k` helped boost it)."
        )
    elif all_layers:
        st.latex(
            r"H_{q,\ell}^{(-k)}=\operatorname{concat}_h\!\left(H_{q,\ell}^{(h)}-A_{qk,\ell}^{(h)}V_{k,\ell}^{(h)}\right)"
            r"\ \forall\,\ell,\qquad \Delta p_t=p_t^{(-k)}-p_t"
        )
        all_eq_a, all_eq_b = st.columns(2)
        all_eq_a.caption(
            "`H_{q,ℓ}^{(-k)}` — Every layer’s output with source token `k` removed from every head. "
            "`k`'s contribution is subtracted from each layer's output before sending"
            " it to the next layer (sequential recomputation)."
        )
        all_eq_b.caption(
            "`Δp_t` — Change in the target token’s post-softmax probability (percentage points; "
            "negative means `k` helped boost it)."
        )
    else:
        st.latex(
            r"H_{q,\ell}^{(-k)}=\operatorname{concat}_h\!\left(H_{q,\ell}^{(h)}-A_{qk,\ell}^{(h)}V_{k,\ell}^{(h)}\right),"
            r"\qquad \Delta p_t=p_t^{(-k)}-p_t"
        )
        all_eq_a, all_eq_b = st.columns(2)
        all_eq_a.caption("`H_{q,ℓ}^{(-k)}` — Layer output with source token `k` removed from every head in layer `ℓ`.")
        all_eq_b.caption(
            "`Δp_t` — Change in the target token’s post-softmax probability (percentage points; "
            "negative means `k` helped boost it)."
        )

    if single_head:
        c1, ch, c2 = st.columns(3)
        with c1:
            ablate_layer = st.selectbox("Layer", range(1, ctx.layers + 1), index=0, key="ablate_layer")
        with ch:
            ablate_head = st.selectbox("Head", range(1, ctx.heads + 1), index=0, key="ablate_head")
    elif all_layers:
        c2 = st.container()
        ablate_layer = ablate_head = None
    else:
        c1, c2 = st.columns(2)
        with c1:
            ablate_layer = st.selectbox("Layer", range(1, ctx.layers + 1), index=0, key="ablate_layer")
        ablate_head = None
    with c2:
        all_source = st.selectbox(
            "Source token (k)",
            range(len(ctx.context)),
            index=min(ctx.key, len(ctx.context) - 1),
            key="all_heads_source",
            format_func=lambda i: token_label(i + 1, ctx.labels[i]),
        )
    if not all_layers:
        ablate_window = (
            ctx.model.config.window_size
            if ctx.is_neo and ctx.model.config.attention_layers[ablate_layer - 1] == "local"
            else None
        )
        if ablate_window is not None and all_source < max(0, query + 1 - ablate_window):
            st.caption(
                f"Token {token_label(all_source + 1, ctx.labels[all_source])} is outside layer {ablate_layer}’s "
                f"{ablate_window}-token local window, so removing it has no effect."
            )
    elif ctx.is_neo and any(kind == "local" for kind in ctx.model.config.attention_layers):
        st.caption("Local sliding-window layers only ablate this token where it is inside that layer’s window.")

    all_signature = (scope, ablate_layer, ablate_head, all_source)
    button_label = (
        "Test without this token in this head"
        if single_head
        else "Test without this token across all layers & heads"
        if all_layers
        else "Test without this token across all heads"
    )
    if st.button(button_label, key="all_heads_ablate"):
        if single_head:
            ablate_edges = contributions(ctx.model, ctx.run, ablate_layer - 1, ablate_head - 1, query)
            edge_positions = ablate_edges.positions.tolist()
            if all_source in edge_positions:
                logits = ablated_logits(
                    ctx.model,
                    ctx.run,
                    ctx.current,
                    ablate_layer - 1,
                    ablate_head - 1,
                    ablate_edges.weighted_values[edge_positions.index(all_source)],
                )
            else:
                logits = ctx.current["logits"]
        elif all_layers:
            logits = all_layers_ablated_logits(ctx.model, ctx.run, ctx.current, all_source)
        else:
            logits = layer_ablated_logits(ctx.model, ctx.run, ctx.current, ablate_layer - 1, all_source)
        ctx.current["ablation_all_heads"] = (all_signature, logits)

    all_result = ctx.current.get("ablation_all_heads")
    if all_result and all_result[0] == all_signature:
        source = token_label(all_source + 1, ctx.labels[all_source])
        render_ablation_predictions(ctx, all_result[1], source)
