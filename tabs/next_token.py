"""Next-token prediction charts: renders the top-6 'Raw logits' scatter plot and 'Probabilities' (full softmax vs. top-p) bar chart."""
import pandas as pd
import streamlit as st
import torch

from model import layer_residuals, shortlist, token_label, visible
from tabs.pipeline import matrix_step


def _prediction_charts(ctx, logits, ranked, full, nucleus, count, *, key, colors):
    """Render the ranked candidates with the same layout for either run."""
    top = ranked[:6]
    data = pd.DataFrame(
        {
            "Token": [visible(i, ctx.tokenizer) for i in top],
            "Logit": logits[top].tolist(),
            "Full softmax": full[:6].tolist(),
            "Top-p": nucleus[:6].tolist(),
        }
    )
    names = {"type": "category", "inverse": True, "axisTick": {"show": False}}
    grid = {"left": 12, "right": 45, "top": 40, "bottom": 30}
    a, b = st.columns(2)
    with a, st.card(
        "Raw logits",
        caption="The model's score for each token before softmax. Only the gaps "
        "matter, so the axis does not start at zero.",
    ):
        st.echarts_chart(
            {
                "textStyle": {"fontFamily": "Helvetica, Arial, sans-serif"},
                "dataset": {"source": data},
                "tooltip": {"valueFormatter": "%.3f"},
                "grid": grid,
                "xAxis": {
                    "type": "value",
                    "scale": True,
                    "name": "Logit",
                    "nameLocation": "middle",
                    "nameGap": 28,
                },
                "yAxis": names,
                "series": [
                    {
                        "type": "scatter",
                        "name": "Logit",
                        "symbolSize": 13,
                        "color": colors[0],
                        "encode": {"x": "Logit", "y": "Token", "tooltip": ["Logit"]},
                        "label": {"show": True, "position": "right", "formatter": "%.2f"},
                    }
                ],
            },
            height=340,
            key=f"{key}_logits",
            alt=f"{data.Token[0]} has the highest logit, {data.Logit[0]:.2f}",
        )
    with b, st.card(
        "Probabilities",
        caption=f"Full softmax, then top-p: the smallest set reaching {ctx.cutoff:.0%} "
        f"({count:,} tokens), rescaled to 100%.",
    ):
        st.echarts_chart(
            {
                "textStyle": {"fontFamily": "Helvetica, Arial, sans-serif"},
                "dataset": {"source": data},
                "legend": {"top": 0},
                "grid": grid,
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "xAxis": {
                    "type": "value",
                    "axisLabel": {"formatter": "percent"},
                    "name": "Probability",
                    "nameLocation": "middle",
                    "nameGap": 28,
                },
                "yAxis": names,
                "series": [
                    {
                        "type": "bar",
                        "name": name,
                        "color": color,
                        "barMaxWidth": 14,
                        "encode": {"x": name, "y": "Token"},
                    }
                    for name, color in (("Full softmax", colors[0]), ("Top-p", colors[1]))
                ],
            },
            height=340,
            key=f"{key}_probabilities",
            alt=f"{data.Token[0]} is most likely at {full[0]:.1%}, or {nucleus[0]:.1%} after top-p",
        )


@torch.inference_mode()
def _logit_projection(ctx):
    """Recover the final normalized token vector and the language-model head."""
    residual = ctx.current.get("final_residual")
    if residual is None:
        _, residual = layer_residuals(ctx.model, ctx.steps, ctx.context, ctx.layers - 1)
        residual = residual[-1:]
    features = ctx.model.transformer.ln_f(residual.reshape(-1, residual.shape[-1])[-1:])
    return features, ctx.model.lm_head.weight.T


def _render_logit_projection(ctx):
    vector, weights = _logit_projection(ctx)
    logits = ctx.current["logits"][None]
    width, vocab = weights.shape
    candidates = ctx.ranked[:6].tolist()
    columns = [*candidates, None] if len(candidates) < vocab else candidates
    labels = {i: token_label(i, visible(i, ctx.tokenizer)) for i in candidates}
    features = [f"Feature {i + 1}" for i in range(width)]
    token = [token_label(len(ctx.labels), ctx.labels[-1])]
    matrix_step("1 · Project the final token to vocabulary logits",
        rf"\underbrace{{h_{{\mathrm{{last}}}}}}_{{1\times {width}}}\,"
        rf"\underbrace{{W_{{\mathrm{{vocab}}}}}}_{{{width}\times {vocab}}}"
        rf"=\underbrace{{\ell}}_{{1\times {vocab}}}", [
            (r"h_{\mathrm{last}}", vector, token, features, ("Final token", "Model feature"), "Input / output"),
            (r"W_{\mathrm{vocab}}", weights, features, labels, ("Model feature", "Vocabulary token"), "Weights"),
            (r"\ell", logits, token, labels, ("Final token", "Vocabulary logit"), "Activation"),
        ], output_columns=columns)
    st.caption(
        "The final token’s vector comes from the last block after the model’s final layer norm. "
        "Each vocabulary column produces one logit by dot product. The displayed columns are the highest-ranked predictions."
    )


def render_next_token_tab(ctx):
    """Render the projection and six highest-ranked predictions."""
    _render_logit_projection(ctx)
    st.markdown(
        f"The distribution predicts what follows the final input token, **{token_label(len(ctx.labels), ctx.labels[-1])}**. "
        "The charts show the six highest-ranked predictions."
    )
    _prediction_charts(
        ctx, ctx.current["logits"], ctx.ranked, ctx.full, ctx.nucleus, ctx.count,
        key="original", colors=("#0057E7", "#008744"),
    )


def render_ablation_predictions(ctx, ablated_logits, source):
    """Render the ablated run's own six highest-ranked predictions."""
    ranked, full, nucleus, count = shortlist(ablated_logits, ctx.cutoff)
    st.subheader(f"Predictions after ablating {source}")
    _prediction_charts(
        ctx, ablated_logits, ranked, full, nucleus, count,
        key="ablated", colors=("#D62D20", "#FFA700"),
    )
