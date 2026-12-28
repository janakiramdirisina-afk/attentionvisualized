# Attention Explorer

An interactive visualizer for poking around inside **GPT-2 Small** or **GPT-Neo 1.3B** (much slower, working on it still) to see what their attention heads are actually doing to a very low-level (as in, you can see how each channel of each embedding is modified by a single token in a single head.)

I mainly built this for learning (my own learning and other's learning) how transformer attention works under the hood in a more hands-on manner. It could als be used for some very introductory mechanistic interpretability, as you can trace where heads look, how query–key scores add up, how much each token writes to the residual stream, and what happens to the next-token prediction when you remove a token's contribution.
For example, you can very easily discover attention sinks by looking at how the first column of the query-key matrix typically has the highest average attention percentage when averaged across all heads. Or, in the "Token contributions" tab, you can remove contribution of different source tokens from the forward pass and observe that removing particular tokens is more influential (compared to removing other source tokens) on the probability of the predicted next token.

I would highly, highly recommend learning about attention through 3blue1brown's video(s) on this topic and trying to through the actual Attention is All You Need paper to fully understand how attention in a transformer so that you can identify things you learned in the videos/paper when you are playing around with this visualizer.

## Running it

```bash
uv run attentionvisualized.py
```

`uv` handles the dependencies and spins up a local Streamlit server for you. (If you already have `torch`, `transformers`, and `streamlit` installed locally, `python attentionvisualized.py` works too.)

## What's inside

- **Attention**: arrows pointing back to previous tokens and attention percentages show where a query token looks in a given layer and head
- **Query–key scores**: clickable matrix that is heatmap-style so that every query–key dot product can be further explored. there is also a toggle between weights after applying softmax and raw/scaled scores before applying softmax.
- **Inside a query–key score**: For each coordinate on the matrix in the above tab (so each query-key pair), we can breakdown `Q`, `K`, and `Q × K` to see which dimensions drove the final attention weight.
- **Token contributions**: The magnitude of the additive contribution by a particular source token to the residual stream (`‖A_qk V_k W_h^O‖₂`) plus causal ablation to test how removing a token from one head, one layer, or the whole model shifts next-token probabilities.
- **Next token**: Top-6 predicted tokens with raw logits and full-softmax vs. top-p probabilities.

## Project layout

- `attentionvisualized.py': Main Streamlit app, sidebar controls, query strip, and tab routing
- `model.py`: Model loading, tokenization, KV-cache forward passes, and Q/K projections
- `interpretability.py`: Attention contribution math and ablations
- `canvas.py`: HTML/CSS/JS component bridge for the interactive visuals
- `diagrams.py`: Arrows diagram, token-to-token linking list, coordinate bars, score heatmap, and contribution table
- `tabs/`: one module per tab (`attention`, `scores`, `coordinates`, `contributions`, `next_token`, plus `common`)
- `test_interpretability.py`: sanity checks verifying the math against PyTorch forward hooks

## Running tests

```bash
uv run --with "torch>=2.6,<3" --with "transformers==4.57.1" python -m unittest test_interpretability.py -v
```
