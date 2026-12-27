"""Offline regression tests verifying interpretability.py (Attention weights, Token contributions table, and Ablate a source token) against PyTorch hooks."""
import unittest

import torch
from transformers import DynamicCache, GPT2Config, GPT2LMHeadModel, GPTNeoConfig, GPTNeoForCausalLM

from interpretability import (
    ablated_logits, all_layers_ablated_logits, contributions, layer_ablated_logits, mean_attention,
)


class ContributionTest(unittest.TestCase):
    @torch.inference_mode()
    def check_model(self, model):
        model.eval()
        model.set_attn_implementation("eager")
        run = {"ids": [], "steps": [], "cache": None}
        neo = model.config.model_type == "gpt_neo"
        for incoming in ([3, 8, 3, 4, 6], [7]):
            start = len(run["ids"])
            ids = torch.tensor([incoming])
            captures = {}

            def capture(layer):
                def save(module, args, output):
                    captures[layer] = args[0], output
                return save

            projections = [b.attn.attention.out_proj if neo else b.attn.c_proj for b in model.transformer.h]
            hooks = [proj.register_forward_hook(capture(i)) for i, proj in enumerate(projections)]
            result = model(ids, past_key_values=run["cache"], output_attentions=True,
                           output_hidden_states=True, use_cache=True)
            for hook in hooks:
                hook.remove()
            run["ids"].extend(incoming)
            end = len(run["ids"])
            query = end-1
            step = dict(end=end, hidden=result.hidden_states[:-1],
                        mean=torch.stack(result.attentions).mean(dim=(0, 1, 2)))
            run["steps"].append(step)
            run["cache"] = result.past_key_values
            saved_cache = [(c.keys.clone(), c.values.clone()) for c in run["cache"].layers]
            baseline = result.logits[0, -1]
            full = model(torch.tensor([run["ids"]]), output_attentions=True)
            torch.testing.assert_close(baseline, full.logits[0, -1])
            torch.testing.assert_close(mean_attention(run["steps"]), torch.stack(full.attentions).mean((0, 1, 2)))
            for layer, proj in enumerate(projections):
                inputs, output = captures[layer]
                total = torch.zeros_like(output[0, -1])
                for head in range(model.config.num_attention_heads):
                    edges = contributions(model, run, layer, head, query)
                    reference = result.attentions[layer][0, head, -1]
                    torch.testing.assert_close(edges.weights, reference[edges.positions])
                    torch.testing.assert_close(edges.weights.sum(), torch.tensor(1.))
                    width = edges.weighted_values.shape[-1]
                    section = slice(head*width, (head+1)*width)
                    torch.testing.assert_close(edges.weighted_values.sum(0), inputs[0, -1, section])
                    writes = torch.stack([edges.projected_write(i) for i in range(len(edges.positions))])
                    torch.testing.assert_close(edges.write_norms, writes.norm(dim=1))
                    torch.testing.assert_close(edges.head_write, writes.sum(0))
                    total += writes.sum(0)
                    if neo and layer == 1:
                        self.assertEqual(edges.positions.tolist(), list(range(max(0, end-model.config.window_size), end)))
                if proj.bias is not None:
                    total += proj.bias
                torch.testing.assert_close(total, output[0, -1])
            # Independent intervention on a fresh full sequence, using native weights and V.
            value = full.past_key_values.layers[layer].values[0, head, edges.positions[0]]
            removed = full.attentions[layer][0, head, -1, edges.positions[0]] * value

            def remove_edge(module, args):
                modified = args[0].clone()
                modified[0, -1, section] -= removed
                return (modified,)

            with proj.register_forward_pre_hook(remove_edge):
                expected = model(torch.tensor([run["ids"]])).logits[0, -1]
            actual = ablated_logits(model, run, step, layer, head, edges.weighted_values[0])
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(ablated_logits(model, run, step, layer, head, removed*0), baseline)
            # Independent all-heads ablation on a fresh full sequence for the same layer and source position.
            source_pos = int(edges.positions[0])
            all_removed = (full.attentions[layer][0, :, -1, source_pos, None]
                           * full.past_key_values.layers[layer].values[0, :, source_pos]).reshape(-1)

            def remove_all_heads(module, args):
                modified = args[0].clone()
                modified[0, -1, :] -= all_removed
                return (modified,)

            with proj.register_forward_pre_hook(remove_all_heads):
                expected_all = model(torch.tensor([run["ids"]])).logits[0, -1]
            actual_all = layer_ablated_logits(model, run, step, layer, source_pos)
            torch.testing.assert_close(actual_all, expected_all)
            # Check all-layers, all-heads ablation runs cleanly, returns finite logits, and leaves cache untouched.
            all_layers_out = all_layers_ablated_logits(model, run, step, source_pos)
            self.assertEqual(all_layers_out.shape, baseline.shape)
            self.assertTrue(torch.isfinite(all_layers_out).all())
            for c, (k, v) in zip(run["cache"].layers, saved_cache):
                self.assertTrue(torch.equal(c.keys, k) and torch.equal(c.values, v))
            if start:
                past = contributions(model, run, layer, head, 1)
                torch.testing.assert_close(past.weights, full.attentions[layer][0, head, 1, :2])
                torch.testing.assert_close(ablated_logits(model, run, run["steps"][0], layer, head, removed*0),
                                           model(torch.tensor([run["ids"][:start]])).logits[0, -1])
            next_id = baseline.argmax().reshape(1, 1)
            full_next = model(torch.cat([torch.tensor([run["ids"]]), next_id], dim=1)).logits[0, -1]
            # Use an independent cache for this probe so the following test step is still valid.
            cached_next = model(next_id, past_key_values=DynamicCache(saved_cache)).logits[0, -1]
            torch.testing.assert_close(cached_next, full_next)
            self.assertEqual(cached_next.argmax(), full_next.argmax())

    def test_gpt2(self):
        model = GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=2, n_embd=16, vocab_size=32))
        with torch.no_grad():
            for block in model.transformer.h:
                block.attn.c_proj.bias.fill_(0.125)
        self.check_model(model)

    def test_neo(self):
        self.check_model(GPTNeoForCausalLM(GPTNeoConfig(num_layers=2, num_heads=2, hidden_size=16,
                         vocab_size=32, window_size=3, attention_types=[[["global", "local"], 1]])))


if __name__ == "__main__":
    unittest.main()
