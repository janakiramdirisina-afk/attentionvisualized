"""Token contributions tab: renders 'Ablate a source token', 'Head totals' table, and 'Inspect head total vector'."""
import html

import pandas as pd
import streamlit as st

from diagrams import contribution_table
from interpretability import (
    ablated_logits,
    all_layers_ablated_logits,
    contributions,
    layer_ablated_logits,
)
from model import MODELS, token_label, visible, vocabulary_labels
from tabs.common import head_picker


def _render_ablation_section(ctx):
    """Render causal edge/layer/full-model ablation controls and probability deltas."""
    st.subheader(f"Ablate a source token → token {token_label(ctx.query + 1, ctx.labels[ctx.query])}")
    st.caption(
        "By removing a source token’s contribution from a head, you can see how much it changed the probability "
        "of a given token from being predicted as next in the sequence."
    )
    if ctx.query != len(ctx.context) - 1:
        last_token = html.escape(token_label(len(ctx.labels), ctx.labels[-1]))
        st.html(
            f'<p style="font-size:1.25rem;font-weight:600;color:#c5281c">'
            f"Select the last token in this pass ({last_token}) to see how the "
            "next-token probability changes.</p>"
        )
        return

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

    vocabulary = vocabulary_labels(MODELS[ctx.model_name], ctx.tokenizer)
    if single_head:
        c1, ch, c2, c3 = st.columns(4)
        with c1:
            ablate_layer = st.selectbox("Layer", range(1, ctx.layers + 1), index=0, key="ablate_layer")
        with ch:
            ablate_head = st.selectbox("Head", range(1, ctx.heads + 1), index=0, key="ablate_head")
    elif all_layers:
        c2, c3 = st.columns(2)
        ablate_layer = ablate_head = None
    else:
        c1, c2, c3 = st.columns(3)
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
    with c3:
        all_target = st.selectbox(
            "Next-token prediction to track",
            range(len(vocabulary)),
            index=int(ctx.ranked[0]),
            key="all_heads_target",
            format_func=vocabulary.__getitem__,
        )

    if not all_layers:
        ablate_window = (
            ctx.model.config.window_size
            if ctx.is_neo and ctx.model.config.attention_layers[ablate_layer - 1] == "local"
            else None
        )
        if ablate_window is not None and all_source < max(0, ctx.query + 1 - ablate_window):
            st.caption(
                f"Token {token_label(all_source + 1, ctx.labels[all_source])} is outside layer {ablate_layer}’s "
                f"{ablate_window}-token local window, so removing it has no effect."
            )
    elif ctx.is_neo and any(kind == "local" for kind in ctx.model.config.attention_layers):
        st.caption("Local sliding-window layers only ablate this token where it is inside that layer’s window.")

    all_signature = (scope, ablate_layer, ablate_head, all_source, all_target)
    button_label = (
        "Test without this token in this head"
        if single_head
        else "Test without this token across all layers & heads"
        if all_layers
        else "Test without this token across all heads"
    )
    if st.button(button_label, key="all_heads_ablate"):
        if single_head:
            ablate_edges = contributions(ctx.model, ctx.run, ablate_layer - 1, ablate_head - 1, ctx.query)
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
        ablated_prob = float(logits.softmax(-1)[all_target])
        ctx.current["ablation_all_heads"] = (all_signature, ablated_prob)

    all_result = ctx.current.get("ablation_all_heads")
    if all_result and all_result[0] == all_signature:
        base_prob = float(ctx.current["logits"].softmax(-1)[all_target])
        delta_prob = all_result[1] - base_prob
        prediction = token_label(all_target, visible(all_target, ctx.tokenizer))
        source = token_label(all_source + 1, ctx.labels[all_source])
        with st.grid(3):
            st.metric(f"Original probability of {prediction}", f"{base_prob:.2%}")
            st.metric(f"Probability of {prediction} without {source}", f"{all_result[1]:.2%}")
            st.metric("Change (percentage pts)", f"{delta_prob:+.2%}")


def _render_head_totals_section(ctx):
    """Render the per-key contribution table and combined residual-stream write vector."""
    layer, head, _ = head_picker(ctx)
    edges = contributions(ctx.model, ctx.run, layer - 1, head - 1, ctx.query)
    positions = edges.positions.tolist()
    head_write = edges.head_write
    st.subheader(
        f"Head totals · Layer {layer}, head {head} → token {token_label(ctx.query + 1, ctx.labels[ctx.query])}"
    )
    st.caption(
        "Each key’s weight scales its value vector. The output projection maps that vector into the "
        "residual stream, the selected token’s running representation. A high weight can still yield a small contribution."
    )
    st.latex(rf"\left\|\sum_k A_{{qk}} V_k W_h^O\right\|_2={head_write.norm():.6f}")
    contribution_defs = {
        "k": "Position of the source token in the sequence.",
        "Token": "The visible source token at position k.",
        "Match": "Raw match score between the selected token’s query and this token’s key, before "
        + ("softmax." if ctx.is_neo else "scaling and softmax."),
        "Attention": "Share of this head’s attention given to this source token after softmax (sums to 1).",
        "Value norm": "Overall size (length) of this token’s value vector after attention weighting.",
        "Update norm": "Overall size (length) of what this token adds to the selected token’s "
        "current embedding through this head.",
    }
    contribution_table(positions, ctx.labels, edges, contribution_defs)
    with st.expander("Inspect head total vector (all visible tokens combined)"):
        total_defs = {
            "Embedding channel": f"Which of the {len(head_write)} numbers in the selected token’s current embedding "
            "this row describes.",
            "Σₖ A[q,k] V[k] Wᴼ[h]": "How much all visible source tokens together add to this embedding channel "
            "through this head.",
        }
        st.dataframe(
            pd.DataFrame(
                dict(zip(total_defs, [range(1, len(head_write) + 1), head_write.tolist()], strict=True))
            ),
            hide_index=True,
            alt="Combined contribution from all visible sources by embedding channel",
            column_config={
                name: st.column_config.NumberColumn(help=description)
                for name, description in total_defs.items()
            },
        )
        for name, description in total_defs.items():
            st.caption(f"`{name}` — {description}")


def render_contributions_tab(ctx):
    """Render ablation controls and per-head residual-stream contribution breakdowns."""
    _render_ablation_section(ctx)
    st.divider()
    _render_head_totals_section(ctx)
