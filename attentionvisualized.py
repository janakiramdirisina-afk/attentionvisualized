# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch>=2.6,<3", "transformers==4.57.1", "streamlit>=1.69,<2"]
# ///
"""Main Streamlit app: renders the sidebar, the top Query token strip, and the explorer tabs.

Run with: uv run attentionvisualized.py

Note: uv automatically installs dependencies and starts a local web server. If it doesn't open a browser automatically,
manually open the URL printed in the terminal (everything is still local).
"""
import sys

if __name__ == "__main__" and "--viewer" not in sys.argv:
    from streamlit.web import cli

    sys.argv = ["streamlit", "run", __file__, "--", "--viewer"]
    raise SystemExit(cli.main())

import streamlit as st

from diagrams import token_strip
from model import (
    MODELS,
    generate,
    load_model,
    process_prompt,
    reset_model_state,
    shortlist,
    visible,
)
from tabs import (
    ExplorerContext,
    render_ablation_tab,
    render_next_token_tab,
    render_mlp_tab,
    render_movement_tab,
    render_overview_tab,
    render_pipeline_tab,
    render_scores_tab,
)

from tabs.overview import ATTENTION_VIEW, MLP_VIEW, SCORES_VIEW

st.set_page_config(page_title="Attention explorer", layout="wide")
st.html(
    """
<style>
html { zoom: 0.8; }
[data-testid="stMain"] { height: 100%; }
[data-testid="stAppViewContainer"] > :has(> [data-testid="stMain"]) { height: 100%; }
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p,
[data-testid="stCardCaption"],
[data-testid="stCardCaption"] p {
    font-size: 0.9375rem;
    color: #0057E7;
}
</style>
"""
)

# Sidebar: model selection, prompt entry, generation controls, and memory readout.
with st.sidebar:
    model_name = st.selectbox("Model", MODELS.keys(), key="model_name", on_change=reset_model_state)
    st.session_state.setdefault("prompt", "The cat sat on the")
    prompt = st.text_area("Input text", key="prompt", height=100)
    with st.spinner(f"Loading {model_name}…"):
        try:
            tokenizer, model = load_model(MODELS[model_name])
        except OSError as error:
            st.error(f"Could not load {model_name}: {error}")
            st.stop()
    layers = model.config.num_hidden_layers
    heads = model.config.num_attention_heads
    is_neo = model.config.model_type == "gpt_neo"
    divisor = 1 if is_neo else (model.config.hidden_size // heads) ** 0.5
    st.button(
        "Process prompt",
        key="process",
        disabled=not prompt,
        width="stretch",
        on_click=process_prompt,
        args=(tokenizer, model),
    )
    if prompt and "run" not in st.session_state and not st.session_state.get("too_long"):
        process_prompt(tokenizer, model)
    if st.session_state.get("too_long"):
        st.error(f"This prompt exceeds the {model.config.max_position_embeddings}-token context.")
    if "run" not in st.session_state:
        st.stop()

    run = st.session_state.run
    generate_slot = st.container()
    greedy = st.toggle(
        "Greedy decoding",
        value=False,
        help="On: always take the most likely token. Off: sample from the top-p set.",
    )
    cutoff = st.slider("Top-p threshold", 0.01, 1.0, 0.90, 0.01)
    if len(run["steps"]) > 1:
        st.html('<div style="color:#000;font-size:0.875rem">Move to an earlier forward pass:</div>')
        step = st.pagination(len(run["steps"]), key="step", max_visible_pages=5)
    else:
        step = 1

steps = run["steps"][:step]
current = steps[-1]
context = run["ids"][: current["end"]]
labels = [visible(t, tokenizer) for t in context]
ranked, full, nucleus, count = shortlist(current["logits"], cutoff)
latest = step == len(run["steps"])
ended = step > 1 and context[-1] == tokenizer.eos_token_id
at_limit = len(context) >= model.config.max_position_embeddings

with generate_slot:
    st.button(
        "Generate next token",
        type="primary",
        key="generate",
        on_click=generate,
        args=(model, run, greedy, nucleus, ranked),
        disabled=not latest or ended or at_limit,
        width="stretch",
    )
    if not latest:
        st.html(
            '<p style="color:#D62D20;font-size:0.9375rem;margin:0">Select the latest forward pass to continue generation.</p>'
        )
    elif ended or at_limit:
        st.caption("Generation reached the end token or context limit.")

with st.sidebar:
    bytes_used = 2 * layers * model.config.hidden_size * len(context) * current["logits"].element_size()
    st.subheader("Memory:")
    st.table(
        {
            "KV cache": f"{len(context)} positions / head",
            "Cache size": f"{bytes_used/1024:,.0f} KiB",
        },
        alt="Size and result of this forward pass",
    )
    st.subheader("Full text:")
    st.code(tokenizer.decode(context, clean_up_tokenization_spaces=False), language=None, wrap_lines=True)

# Clicks in the diagrams write these two values.
query = st.session_state.query = min(max(st.session_state.query, 0), len(context) - 1)
key = st.session_state.key = min(max(st.session_state.get("key", query), 0), query)

st.header(f"{model_name} · Attention explorer")
ctx = ExplorerContext(
    model_name=model_name,
    tokenizer=tokenizer,
    model=model,
    run=run,
    steps=steps,
    current=current,
    context=context,
    labels=labels,
    layers=layers,
    heads=heads,
    is_neo=is_neo,
    divisor=divisor,
    query=query,
    key=key,
    ranked=ranked,
    full=full,
    nucleus=nucleus,
    cutoff=cutoff,
    count=count,
)

views = [
    (":material/account_tree: Transformer overview", render_overview_tab),
    (ATTENTION_VIEW, render_pipeline_tab),
    (SCORES_VIEW, render_scores_tab),
    (MLP_VIEW, render_mlp_tab),
    (":material/moving: Embedding movement", render_movement_tab),
    (":material/bar_chart: Next-token prediction", render_next_token_tab),
    (":material/call_split: Ablation", render_ablation_tab),
]
tabs = st.tabs([label for label, _ in views], key="view", on_change="rerun")
for tab, (_, render) in zip(tabs, views):
    if tab.open:
        with tab:
            if render in (render_overview_tab, render_scores_tab, render_movement_tab):
                with st.container(border=True, gap="xsmall"):
                    st.markdown(
                        "**Query token** · The query is the token whose attention you inspect. Keys are the tokens it can attend to. "
                        "A middle dot (·) marks a space."
                    )
                    token_strip(labels, query, "query", "query_strip")
            render(ctx)
