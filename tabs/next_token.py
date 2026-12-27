"""Next token tab: renders the top-6 'Raw logits' scatter plot and 'Probabilities' (full softmax vs. top-p) bar chart."""
import pandas as pd
import streamlit as st

from model import token_label, visible


def render_next_token_tab(ctx):
    """Render the top-6 next-token logits and probabilities following the final token."""
    top = ctx.ranked[:6]
    data = pd.DataFrame(
        {
            "Token": [visible(i, ctx.tokenizer) for i in top],
            "Logit": ctx.current["logits"][top].tolist(),
            "Full softmax": ctx.full[:6].tolist(),
            "Top-p": ctx.nucleus[:6].tolist(),
        }
    )
    st.markdown(
        f"The distribution predicts what follows the final input token, **{token_label(len(ctx.labels), ctx.labels[-1])}**. "
        "The charts show the six highest-ranked predictions."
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
                        "color": "#0057E7",
                        "encode": {"x": "Logit", "y": "Token", "tooltip": ["Logit"]},
                        "label": {"show": True, "position": "right", "formatter": "%.2f"},
                    }
                ],
            },
            height=340,
            key="logit_chart",
            alt=f"{data.Token[0]} has the highest logit, {data.Logit[0]:.2f}",
        )
    with b, st.card(
        "Probabilities",
        caption=f"Full softmax, then top-p: the smallest set reaching {ctx.cutoff:.0%} "
        f"({ctx.count:,} tokens), rescaled to 100%.",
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
                    for name, color in (("Full softmax", "#0057E7"), ("Top-p", "#008744"))
                ],
            },
            height=340,
            key="probability_chart",
            alt=f"{data.Token[0]} is most likely at {ctx.full[0]:.1%}, or {ctx.nucleus[0]:.1%} after top-p",
        )
