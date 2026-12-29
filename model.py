"""Model & state engine behind the Sidebar (model picker, prompt, generation, top-p) and Q/K vectors in Query–key scores / Inside a query–key score."""
import json
from threading import get_ident

import streamlit as st
import torch
from transformers import AutoModelForCausalLM, GPT2Tokenizer

MODELS = {
    "GPT-2 Small": "openai-community/gpt2",
    "GPT-Neo 1.3B": "EleutherAI/gpt-neo-1.3B",
}


def _gpt2_byte_decoder():
    """Invert GPT-2's byte-to-Unicode vocabulary mapping."""
    printable = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    decoder = {chr(byte): byte for byte in printable}
    remaining = (byte for byte in range(256) if byte not in printable)
    decoder.update((chr(codepoint), byte) for codepoint, byte in enumerate(remaining, 256))
    return decoder


_BYTE_DECODER = _gpt2_byte_decoder()


@st.cache_resource
def load_model(name):
    """Load and cache a causal LM and its tokenizer in evaluation mode."""
    return (
        GPT2Tokenizer.from_pretrained(name),
        AutoModelForCausalLM.from_pretrained(
            name, attn_implementation="eager", use_safetensors=True
        ).eval(),
    )


def visible(token_id, tokenizer):
    """Decode a token ID to a single-line string with visible whitespace markers."""
    raw = tokenizer.convert_ids_to_tokens(int(token_id))
    data = bytes(_BYTE_DECODER[c] for c in raw)
    return (
        data.decode("utf-8", errors="backslashreplace")
        .replace(" ", "·")
        .replace("\n", "↵")
        .replace("\t", "⇥")
    )


def token_label(index, text):
    """Format a 1-based token index and escaped text for display."""
    return f"{index}: {json.dumps(text, ensure_ascii=False)}"


@st.cache_data
def vocabulary_labels(model_id, _tokenizer):
    """Return formatted labels for every token in the model vocabulary."""
    return [token_label(i, visible(i, _tokenizer)) for i in range(len(_tokenizer))]


def is_neo_model(model):
    """Return True if the loaded model uses the GPT-Neo architecture."""
    return model.config.model_type == "gpt_neo"


def _forward_with_final_residual(backbone, **kwargs):
    """Capture the last block output at the input to the model's final norm."""
    thread = get_ident()
    final_residual = None

    def capture(_module, inputs):
        nonlocal final_residual
        if get_ident() == thread:
            final_residual = inputs[0]

    handle = backbone.ln_f.register_forward_pre_hook(capture)
    try:
        result = backbone(**kwargs)
    finally:
        handle.remove()
    return result, final_residual


@torch.inference_mode()
def advance(model, run, incoming):
    """Run an incremental forward pass over `incoming` tokens and append to `run`."""
    result, final_residual = _forward_with_final_residual(
        model.transformer,
        input_ids=torch.tensor([incoming]),
        past_key_values=run["cache"],
        use_cache=True,
        output_attentions=True,
        output_hidden_states=True,
    )
    # Keep just the new query rows. Incremental passes already include all prior keys.
    mean = sum(layer[0].mean(0) for layer in result.attentions) / len(result.attentions)
    run["ids"].extend(incoming)
    run["steps"].append(
        dict(
            end=len(run["ids"]),
            mean=mean,
            hidden=result.hidden_states[:-1],
            final_residual=final_residual,
            logits=model.lm_head(result.last_hidden_state[0, -1]),
        )
    )
    run["cache"] = result.past_key_values


@torch.inference_mode()
def layer_residuals(model, steps, token_ids, layer):
    """Return per-token residuals around one complete, zero-indexed block."""
    before = torch.cat([step["hidden"][layer][0] for step in steps])
    if layer + 1 < len(steps[0]["hidden"]):
        after = torch.cat([step["hidden"][layer + 1][0] for step in steps])
    elif all("final_residual" in step for step in steps):
        after = torch.cat([step["final_residual"][0] for step in steps])
    else:
        # Sessions created before final-residual capture can still inspect the last block.
        _, residual = _forward_with_final_residual(
            model.transformer, input_ids=torch.tensor([token_ids]), use_cache=False
        )
        after = residual[0]
    return before.float(), after.float()


def project_qk(model, steps, layer):
    """Project cached pre-attention hidden states into full-width Q and K matrices."""
    block = model.transformer.h[layer]
    hidden = block.ln_1(torch.cat([step["hidden"][layer][0] for step in steps]))
    if is_neo_model(model):
        attention = block.attn.attention
        return attention.q_proj(hidden), attention.k_proj(hidden)
    q, k, _ = block.attn.c_attn(hidden).chunk(3, dim=-1)
    return q, k


@torch.inference_mode()
def head_vectors(model, steps, layer, head, heads):
    """Return the (query, key) coordinate matrices for a single layer and head."""
    q, k = project_qk(model, steps, layer)
    width = q.shape[-1] // heads
    section = slice(head * width, (head + 1) * width)
    return q[:, section], k[:, section]


def shortlist(logits, cutoff):
    """Sort vocabulary probabilities and compute the normalized top-p (nucleus) set."""
    p, ids = logits.softmax(-1).sort(descending=True)
    count = (
        len(p)
        if cutoff == 1
        else min(len(p), int(torch.searchsorted(p.double().cumsum(0), cutoff)) + 1)
    )
    retained = torch.zeros_like(p)
    retained[:count] = p[:count] / p[:count].sum()
    return ids, p, retained, count


def process_prompt(tokenizer, model):
    """Tokenize the sidebar prompt and run the initial forward pass."""
    ids = tokenizer.encode(st.session_state.prompt, add_special_tokens=False)
    if len(ids) > model.config.max_position_embeddings:
        st.session_state.too_long = True
        return
    st.session_state.too_long = False
    run = dict(ids=[], cache=None, steps=[])
    advance(model, run, ids)
    st.session_state.run = run
    st.session_state.step = 1
    st.session_state.query = st.session_state.key = len(ids) - 1


def generate(model, run, greedy, nucleus, ranked):
    """Sample or greedily pick the next token and advance the model state."""
    idx = 0 if greedy else int(torch.multinomial(nucleus, 1))
    advance(model, run, [int(ranked[idx])])
    st.session_state.step = len(run["steps"])
    st.session_state.query = st.session_state.key = len(run["ids"]) - 1


def reset_model_state():
    """Clear cached run and UI selection keys when switching models."""
    for name in (
        "run",
        "too_long",
        "query",
        "key",
        "step",
        "layer",
        "head",
        "attention_page",
        "attention_page_focus",
    ):
        st.session_state.pop(name, None)
