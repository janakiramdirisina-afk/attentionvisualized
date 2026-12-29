# Attention Visualizer

Try it here: https://attentionvisualized.streamlit.app/

An interactive visualizer where you can generate text token-by-token using **GPT-2 Small** or **GPT-Neo 1.3B** (much slower, working on it still) to see what their attention heads are actually doing to a very low level (as in, you can see how each dimension of each embedding is modified by a single source token in a single head.)

I mainly built this for learning (my own learning and other's learning) how transformer attention works under the hood in a more hands-on manner. It can also be used for some very introductory mechanistic interpretability, as you can trace where heads look, how query–key scores add up, how much each token writes to the residual stream, and what happens to the next-token prediction when you remove a token's contribution.
For example, you can very easily discover attention sinks by looking at how the first column of the query-key matrix typically has the highest average attention percentage when averaged across all heads. Or, in the "Token contributions" tab, you can remove contribution of different source tokens from the forward pass and observe that removing particular tokens is more influential (compared to removing other source tokens) on the probability of the predicted next token.

I would highly, highly recommend learning about attention through 3blue1brown's video(s) on this topic and trying to through the actual Attention is All You Need paper to fully understand how attention in a transformer so that you can identify things you learned in the videos/paper when you are playing around with this visualizer.

## Running it LOCALLY

Use Python 3.10–3.13 for the virtual environment.

```bash
git clone https://github.com/janakiramdirisina-afk/attentionvisualizer.git
cd attentionvisualizer
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "torch>=2.6,<3" "transformers==4.57.1" "streamlit>=1.69,<2"
python attentionvisualized.py
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install "torch>=2.6,<3" "transformers==4.57.1" "streamlit>=1.69,<2"
python attentionvisualized.py
```

**You can also use uv to manage the dependencies and virtual environment:**

```bash
# macOS, Linux (install then restart terminal)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows PowerShell (install then restart PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# Run
uv run attentionvisualized.py
```

## Description
<img width="235" height="307" alt="image" src="https://github.com/user-attachments/assets/bef11c11-8e7e-45e4-bb4d-ec8a72f601eb" />
<img width="1084" height="326" alt="image" src="https://github.com/user-attachments/assets/198767b0-279a-40af-a4c7-4445c8d895a5" />
<img width="1084" height="168" alt="image" src="https://github.com/user-attachments/assets/789ecced-60e3-4a27-bc3c-c4f029b52255" />
<img width="1084" height="327" alt="image" src="https://github.com/user-attachments/assets/9fa985a6-2b72-4085-b611-77985a9d1e7e" />
<img width="1084" height="366" alt="image" src="https://github.com/user-attachments/assets/b5be4e4a-eb5c-41a0-94cf-e1ea48f309b7" />

- **Attention**: arrows pointing back to previous tokens and attention percentages show where a query token looks in a given layer and head
- **Query–key scores**: clickable matrix that is heatmap-style so that every query–key dot product can be further explored. there is also a toggle between weights after applying softmax and raw/scaled scores before applying softmax.
- **Inside a query–key score**: For each each query-key pair in the matrix described above, we can breakdown `Q`, `K`, and `Q × K` to see which dimensions drove the final attention weight.
- **Token contributions**: The magnitude of the additive contribution by a particular source token to the residual stream (`‖A_qk V_k W_h^O‖₂`) plus causal ablation to test how removing a token from one head, one layer, or the whole model shifts next-token probabilities.
- **Next token**: Top-6 predicted tokens with raw logits and full-softmax vs. top-p probabilities.

## File structure

- `attentionvisualized.py`: Main Streamlit app, sidebar controls, query strip, and tab routing
- `model.py`: Model loading, tokenization, KV-cache forward passes, and Q/K projections
- `ablation.py`: Attention contribution math and ablations
- `canvas.py`: HTML/CSS/JS component bridge for the interactive visuals
- `diagrams.py`: Arrows diagram, token-to-token linking list, coordinate bars, score heatmap, and contribution table
- `tabs/`: one module per tab (`attention`, `scores`, `insideQKscore`, `contributions`, `next_token`, and `common`)
- `test_interpretability.py`: sanity checks verifying the math against PyTorch forward hooks
      ```bash
      uv run --with "torch>=2.6,<3" --with "transformers==4.57.1" python -m unittest test_interpretability.py -v
      ```
