# Attention Visualizer

[Try the app on Streamlit](https://attentionvisualized.streamlit.app/)

Generate text one token at a time with **GPT-2 Small** or **GPT-Neo 1.3B** and inspect how the model reaches its next-token prediction. GPT-Neo is slower to load and run.

I built this to learn how transformer attention works by inspecting real model behavior. You can follow query–key scores down to individual coordinates, see how a full transformer block changes token representations, and measure how much a source token’s attention contribution affects the next prediction.

![Screenshot of the Attention Visualizer](image.png)

## Running locally

Use Python 3.10–3.13.

```bash
git clone https://github.com/janakiramdirisina-afk/attentionvisualizer.git
cd attentionvisualizer
```

**With uv**

```bash
uv run attentionvisualized.py
```

**macOS and Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python attentionvisualized.py
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python attentionvisualized.py
```

The first run downloads the selected model. Enter a prompt and click **Process prompt**. Use **Generate next token** to extend it, and use the forward-pass selector to revisit earlier steps. Toggle **Greedy decoding** to always choose the highest-probability token, or adjust the **Top-p threshold** to control sampling.

## Explore the model

1. **Transformer overview** follows embeddings through attention, residual connections, and the MLP. Click the attention matrix to open Query–key scores, **Attention output** to open the Attention walkthrough, or **MLP** to open its walkthrough.
2. **Attention walkthrough** shows the query projection, query–key scores, masked softmax, weighted values, head concatenation, and output projection with bias. The last step adds the attention output to the input residual. Hover over a result cell to trace its operands.
3. **Query–key scores** shows red attention arcs for the selected layer and head. Toggle **Softmax** to switch between scores and attention weights. Hover over a matrix cell to inspect the query, key, and coordinate-wise product. Click to pin the breakdown and click away to dismiss it.
4. **MLP walkthrough** shows layer normalization, expansion, GELU, projection back to model width, and residual addition. The labeled matrices show the dimensions and values at each step.
5. **Embedding movement** plots every token before and after each full block, including the MLP. Red dots mark inputs, blue dots mark outputs, and orange arrows connect them. Hide token 1 to refit PCA without it, share a PCA basis across blocks, or switch to the full-space update norm and cosine views.
6. **Next-token prediction** shows how the final normalized token vector is projected into vocabulary logits, then plots the top six logits and their full-softmax and top-p probabilities.
7. **Ablation** subtracts a source token’s weighted value contribution to the final token in one head, all heads in one layer, or all layers. The sequence keeps its original positions. The charts show the ablated run’s own top six predictions.

For background, see [3Blue1Brown’s attention walkthrough](https://www.3blue1brown.com/lessons/attention) and [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

## File structure

- `attentionvisualized.py` handles the Streamlit layout, sidebar controls, and tab routing.
- `model.py` loads models, tokenizes input, and runs incremental forward passes with the KV cache.
- `ablation.py` computes attention contributions and runs ablations.
- `canvas.py` and `diagrams.py` provide the interactive diagram and matrix components.
- `tabs/` contains the individual views and shared controls.
- `test_interpretability.py` checks the math against PyTorch forward hooks.

Run the tests from the activated virtual environment:

```bash
python -m unittest test_interpretability.py -v
```
