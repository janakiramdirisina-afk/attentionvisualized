"""Attention-breakdown and causal-ablation math for the Attention tab and Token contributions tab (Head totals & Ablate a source token)."""
from copy import copy
from dataclasses import dataclass

import torch
from transformers import DynamicCache


def mean_attention(steps):
    """Assemble the sequence-wide mean attention matrix across incremental steps."""
    end = steps[-1]["end"]
    return torch.cat([torch.nn.functional.pad(s["mean"], (0, end - s["end"])) for s in steps])


def _layer_attention(model, layer, hidden, past, start):
    """Run one layer's self-attention module and return (attn, output, weights, projection)."""
    block = model.transformer.h[layer]
    neo = model.config.model_type == "gpt_neo"
    if neo:
        attn = block.attn.attention
        output, weights = attn(hidden, layer_past=past, output_attentions=True)
        projection = attn.out_proj.weight.T
    else:
        attn = block.attn
        positions = torch.arange(start + hidden.shape[1], device=hidden.device)
        eligible = positions[start:, None] >= positions
        mask = hidden.new_zeros(eligible.shape).masked_fill(~eligible, -torch.inf)
        output, weights = attn(
            hidden, past_key_values=past, attention_mask=mask[None, None], output_attentions=True
        )
        projection = attn.c_proj.weight
    return attn, output, weights, projection


@dataclass
class Contributions:
    """Per-key attention weights, weighted value vectors, and output projection slice for one head."""

    positions: torch.Tensor
    scores: torch.Tensor
    weights: torch.Tensor
    weighted_values: torch.Tensor
    projection: torch.Tensor

    @property
    def write_norms(self):
        # ||xW||² = x (WWᵀ) xᵀ. The intermediate is only head-width.
        gram = self.projection @ self.projection.T
        squared = ((self.weighted_values @ gram) * self.weighted_values).sum(dim=1)
        return squared.clamp_min(0).sqrt()

    def projected_write(self, row):
        return self.weighted_values[row] @ self.projection

    @property
    def head_write(self):
        return self.weighted_values.sum(dim=0) @ self.projection


@torch.inference_mode()
def contributions(model, run, layer, head, query):
    """Replay one attention layer to extract per-key contributions for a single head and query."""
    # Replay only the attention module for the chunk that originally computed q.
    step = next(s for s in run["steps"] if s["end"] > query)
    block = model.transformer.h[layer]
    hidden = block.ln_1(step["hidden"][layer])
    start = step["end"] - hidden.shape[1]
    row = query - start
    cache_layer = run["cache"].layers[layer]
    past = DynamicCache()
    if start:
        past.update(cache_layer.keys[:, :, :start], cache_layer.values[:, :, :start], layer)
    attn, _, weights, projection = _layer_attention(model, layer, hidden, past, start)
    queries = (
        attn.q_proj(hidden)
        if model.config.model_type == "gpt_neo"
        else attn.c_attn(hidden).split(attn.split_size, dim=-1)[0]
    )

    width = attn.head_dim
    channels = slice(head * width, (head + 1) * width)
    positions = (
        attn.bias[0, 0, query, : query + 1].nonzero().flatten()
        if model.config.model_type == "gpt_neo"
        else torch.arange(query + 1, device=hidden.device)
    )
    keys = cache_layer.keys[0, head, positions]
    values = cache_layer.values[0, head, positions]
    weights = weights[0, head, row, positions]
    weighted = weights[:, None] * values
    return Contributions(
        positions,
        keys @ queries[0, row, channels],
        weights,
        weighted,
        projection[channels].detach(),
    )


class RemoveEdge(torch.nn.Module):
    """Projection wrapper that subtracts a head (or full-layer) weighted value at the final token."""

    def __init__(self, projection, head, weighted_value):
        super().__init__()
        self.projection = projection
        self.channels = (
            slice(None)
            if head is None
            else slice(head * weighted_value.numel(), (head + 1) * weighted_value.numel())
        )
        self.weighted_value = weighted_value

    def forward(self, inputs):
        edited = inputs.clone()
        edited[0, -1, self.channels] -= self.weighted_value
        return self.projection(edited)


def with_private_projection(module, path, replacement):
    """Shallow-copy module dictionaries along one branch while sharing parameters read-only."""
    if not path:
        return replacement
    private = copy(module)
    private._modules = module._modules.copy()
    name, *rest = path
    private._modules[name] = with_private_projection(module._modules[name], rest, replacement)
    return private


@torch.inference_mode()
def ablated_logits(model, run, step, layer, head, weighted_value):
    """Recompute next-token logits after subtracting `weighted_value` from one head or layer."""
    backbone = model.transformer
    path = ["h", str(layer), "attn"]
    path += ["attention", "out_proj"] if model.config.model_type == "gpt_neo" else ["c_proj"]
    projection = backbone.get_submodule(".".join(path))
    private = with_private_projection(backbone, path, RemoveEdge(projection, head, weighted_value))

    end = step["end"]
    start = end - len(step["mean"])
    # DynamicCache appends by concatenation. Its private layers can safely read prefix views.
    prefix = (
        DynamicCache((c.keys[:, :, :start], c.values[:, :, :start]) for c in run["cache"].layers)
        if start
        else None
    )
    ids = torch.tensor([run["ids"][start:end]], device=model.device)
    output = private(input_ids=ids, past_key_values=prefix, use_cache=True)
    return model.lm_head(output.last_hidden_state[0, -1])


@torch.inference_mode()
def layer_ablated_logits(model, run, step, layer, source_pos):
    """Ablate one source token's contribution across all heads in a single layer."""
    end = step["end"]
    query = end - 1
    block = model.transformer.h[layer]
    hidden = block.ln_1(step["hidden"][layer])
    start = end - hidden.shape[1]
    row = query - start
    cache_layer = run["cache"].layers[layer]
    past = DynamicCache()
    if start:
        past.update(cache_layer.keys[:, :, :start], cache_layer.values[:, :, :start], layer)
    attn, _, weights, _ = _layer_attention(model, layer, hidden, past, start)

    if source_pos > query or (model.config.model_type == "gpt_neo" and not attn.bias[0, 0, query, source_pos]):
        return step["logits"]

    values = cache_layer.values[0, :, source_pos]
    w = weights[0, :, row, source_pos]
    weighted_all_heads = (w[:, None] * values).reshape(-1)
    return ablated_logits(model, run, step, layer, None, weighted_all_heads)


@torch.inference_mode()
def all_layers_ablated_logits(model, run, step, source_pos):
    """Ablate one source token's contribution from every head in every layer."""
    end = step["end"]
    query = end - 1
    hidden = step["hidden"][0].clone()
    start = end - hidden.shape[1]
    row = query - start
    past = DynamicCache()
    if start:
        for layer, cache_layer in enumerate(run["cache"].layers):
            past.update(cache_layer.keys[:, :, :start], cache_layer.values[:, :, :start], layer)

    for layer, block in enumerate(model.transformer.h):
        residual = hidden
        normed = block.ln_1(hidden)
        attn, attn_output, weights, projection = _layer_attention(model, layer, normed, past, start)

        if source_pos <= query and (model.config.model_type != "gpt_neo" or attn.bias[0, 0, query, source_pos]):
            values = past.layers[layer].values[0, :, source_pos]
            w = weights[0, :, row, source_pos]
            weighted_all_heads = (w[:, None] * values).reshape(-1)
            attn_output = attn_output.clone()
            attn_output[0, -1] -= weighted_all_heads @ projection

        hidden = residual + attn_output
        hidden = hidden + block.mlp(block.ln_2(hidden))

    return model.lm_head(model.transformer.ln_f(hidden)[0, -1])
