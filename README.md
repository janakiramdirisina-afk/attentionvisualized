# Attention Visualizer

Link: https://attentionvisualized.streamlit.app/

This was built as a learning tool (for myself and others) for live observation of the lowest-level linear algebra underlying transformers, with no abstractions. 
I took inspiration from many sources: 3B1B's video on attention (https://www.youtube.com/watch?v=eMlx5fFNoYc), Transformer Explainer (https://poloclub.github.io/transformer-explainer/), BertViz(https://github.com/jessevig/bertviz), and the actual Attention is All You Need paper.

You can see how a single dimension of a single embedding of a single token changes, while generating text one token at a time with **GPT-2 Small** or **GPT-Neo 1.3B** (much slower, working on it).

<img width="863" height="272" alt="image" src="https://github.com/user-attachments/assets/87e2b873-8317-4eb8-85de-63b2b1df05ba" />
<img width="1246" height="449" alt="image" src="https://github.com/user-attachments/assets/3f5cdb51-357a-47d4-bd6b-e83fd6fd19fa" />
<img width="1177" height="388" alt="image" src="https://github.com/user-attachments/assets/95099ee7-b33a-4cc7-9cb5-21ac118a4737" />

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

## Tabs

1. **Transformer overview** follows embeddings through attention, residual connections, and the MLP. Click the attention matrix to open Query–key scores, **Attention output** to open the Attention walkthrough, or **MLP** to open its walkthrough.
2. **Attention walkthrough** shows the query projection, query–key scores, masked softmax, weighted values, head concatenation, and output projection with bias. The last step adds the attention output to the input residual. Hover over a result cell to trace its operands.
3. **Query–key scores** shows red attention arcs for the selected layer and head. Toggle **Softmax** to switch between scores and attention weights. Hover over a matrix cell to inspect the query, key, and coordinate-wise product. Click to pin the breakdown and click away to dismiss it.
4. **MLP walkthrough** shows layer normalization, expansion, GELU, projection back to model width, and residual addition. The labeled matrices show the dimensions and values at each step.
5. **Embedding movement** plots every token before and after each full block, including the MLP. Red dots mark inputs, blue dots mark outputs, and orange arrows connect them. Hide token 1 to refit PCA without it (this gets rid of visualization issues caused by attention sinks), share a PCA basis across blocks, or switch to the full-space update norm and cosine views.
6. **Next-token prediction** shows how the final normalized token vector is projected into vocabulary logits, then plots the top six logits and their full-softmax and top-p probabilities.
7. **Ablation** subtracts a source token’s weighted value contribution to the final token in one head, all heads in one layer, or all layers. The charts show the ablated run’s own top six predictions. Note that token positions are still maintained.

## File structure

- `attentionvisualized.py` handles the Streamlit layout, sidebar controls, and tab routing.
- `model.py` loads models, tokenizes input, and runs incremental forward passes with the KV cache.
- `ablation.py` computes attention contributions and runs ablations.
- `canvas.py` and `diagrams.py` provide the interactive diagram and matrix components.
- `tabs/` contains the individual views and shared controls.
- `test_interpretability.py` checks math against PyTorch forward hooks.
    run the tests:
    ```bash
    python -m unittest test_interpretability.py -v
    ```
