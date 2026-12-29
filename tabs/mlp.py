"""Walk through the token-wise feed-forward network in one transformer block."""

import streamlit as st
import torch

from model import token_label
from tabs.common import layer_picker
from tabs.pipeline import attention_matrices, matrix_step


@torch.inference_mode()
def mlp_matrices(ctx, layer):
    """Use the selected block's actual normalization, projections, and activation."""
    window = (
        ctx.model.config.window_size
        if ctx.is_neo and ctx.model.config.attention_layers[layer] == "local"
        else None
    )
    residual = attention_matrices(ctx, layer, 0, window)[-1]
    block = ctx.model.transformer.h[layer]
    mlp = block.mlp
    normalized = block.ln_2(residual)
    expanded = mlp.c_fc(normalized)
    activated = mlp.act(expanded)
    update = mlp.c_proj(activated)

    up, down = mlp.c_fc.weight, mlp.c_proj.weight
    if ctx.is_neo:
        up, down = up.T, down.T
    return residual, normalized, up, mlp.c_fc.bias[None], expanded, activated, down, mlp.c_proj.bias[None], update


def render_mlp_tab(ctx):
    """Describe each MLP operation with its real matrices and axis labels."""
    layer = layer_picker(ctx)
    residual, normalized, up, up_bias, expanded, activated, down, down_bias, update = mlp_matrices(ctx, layer - 1)
    tokens = [token_label(i + 1, text) for i, text in enumerate(ctx.labels)]
    features = [f"Feature {i + 1}" for i in range(residual.shape[1])]
    units = [f"Unit {i + 1}" for i in range(expanded.shape[1])]
    activation = ctx.model.config.activation_function
    activation_label = activation.replace("_", r"\_")
    activation_tex = (
        r"\operatorname{GELU}_{\tanh}" if activation == "gelu_new"
        else rf"\operatorname{{{activation_label}}}"
    )
    st.caption(
        f"{len(tokens)} tokens × {len(features):,} model features per residual matrix. "
        f"The MLP expands each token to {len(units):,} intermediate units and projects it back. "
        "Hover over a result cell to see which entries feed it."
    )
    residual_matrix = (r"R_{\mathrm{attn}}", residual, tokens, features, ("Token", "Model feature"), "Input / output")
    normalized_matrix = ("X", normalized, tokens, features, ("Token", "Model feature"), "Activation")
    expanded_matrix = ("Z", expanded, tokens, units, ("Token", "MLP unit"), "Activation")
    activated_matrix = ("H", activated, tokens, units, ("Token", "MLP unit"), "Activation")
    update_matrix = (r"\Delta R", update, tokens, features, ("Token", "Model feature"), "Activation")

    layer_norm = (
        r"X_{ij}=\gamma_j\frac{R_{\mathrm{attn},ij}-\mu_i}{\sqrt{\sigma_i^2+\varepsilon}}+\beta_j"
        r",\quad \mu_i=\frac{1}{d_{\mathrm{model}}}\sum_j R_{\mathrm{attn},ij}"
        r",\quad \sigma_i^2=\frac{1}{d_{\mathrm{model}}}\sum_j(R_{\mathrm{attn},ij}-\mu_i)^2"
    )
    matrix_step("1 · Normalize each token", r"\operatorname{LayerNorm}_{\mathrm{MLP}}(R_{\mathrm{attn}})=X", [
        residual_matrix, normalized_matrix,
    ], operators=("→",), transform="row", formula=layer_norm)
    st.caption("Layer normalization uses the mean and variance across each token’s model features, then applies learned scale and shift.")

    matrix_step("2 · Expand to MLP width", r"X W_{\mathrm{up}} + b_{\mathrm{up}} = Z", [
        normalized_matrix,
        (r"W_{\mathrm{up}}", up, features, units, ("Model feature", "MLP unit"), "Weights"),
        (r"b_{\mathrm{up}}", up_bias, ["Broadcast"], units, ("Bias row", "MLP unit"), "Weights"),
        expanded_matrix,
    ], operators=("×", "+", "="))

    gelu_formula = None
    if activation == "gelu_new":
        gelu_formula = (
            r"\operatorname{GELU}_{\tanh}(z)=\frac{z}{2}"
            r"\left[1+\tanh\left(\sqrt{\frac{2}{\pi}}\left(z+0.044715z^3\right)\right)\right]"
        )
    elif activation == "gelu":
        gelu_formula = r"\operatorname{GELU}(z)=\frac{z}{2}\left[1+\operatorname{erf}\left(\frac{z}{\sqrt{2}}\right)\right]"
    title = "3 · Apply GELU" if gelu_formula else "3 · Apply the activation"
    matrix_step(title, rf"{activation_tex}(Z)=H", [
        expanded_matrix, activated_matrix,
    ], operators=("→",), transform="elementwise", formula=gelu_formula)

    matrix_step("4 · Project back to model width", r"H W_{\mathrm{down}} + b_{\mathrm{down}} = \Delta R", [
        activated_matrix,
        (r"W_{\mathrm{down}}", down, units, features, ("MLP unit", "Model feature"), "Weights"),
        (r"b_{\mathrm{down}}", down_bias, ["Broadcast"], features, ("Bias row", "Model feature"), "Weights"),
        update_matrix,
    ], operators=("×", "+", "="))

    matrix_step("5 · Add the residual", r"R_{\mathrm{attn}}+\Delta R=R_{\mathrm{out}}", [
        residual_matrix,
        update_matrix,
        (r"R_{\mathrm{out}}", residual + update, tokens, features, ("Token", "Model feature"), "Input / output"),
    ], operators=("+", "="))
    st.caption("The skip connection carries the post-attention residual around the MLP. The sum is the block output.")
