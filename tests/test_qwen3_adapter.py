# Wiring: Exercises the Qwen3 adapter in econ_interp.shared.models and econ_interp.shared.config via
# scripts/validate_local.py and unittest discovery; no network, checkpoints or study data.
"""Qwen3 configuration, thinking-off rendering and wide-head capture."""
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
import yaml
from support import ByteTokenizer
from econ_interp.shared.config import ModelConfig, load
from econ_interp.shared.models.adapters import tokenize, wrap

MODELS = Path(__file__).resolve().parents[1]/"config/models"
ROW = {"body": "Pick one.\nAnswer:", "spans": {}, "labels": ["A", "B"]}


class Qwen3Tokenizer(ByteTokenizer):
    """Follows the published template: earlier answers carry no thinking block."""
    def __init__(self, honors_switch=True): self.honors_switch = honors_switch
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False,
                            continue_final_message=False, enable_thinking=True):
        text = ""
        for i, m in enumerate(messages):
            last = i == len(messages)-1
            think = "<think>\n\n</think>\n\n" if last and m["role"] == "assistant" else ""
            text += f"<|im_start|>{m['role']}\n{think}{m['content']}"
            if not (last and continue_final_message): text += "<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
            if self.honors_switch and enable_thinking is False: text += "<think>\n\n</think>\n\n"
        return text


class Qwen3Adapter(unittest.TestCase):
    config = SimpleNamespace(chat_template="instruct", leading_space=False, enable_thinking=False)

    def test_answer_position_follows_closed_thinking_block(self):
        encoding = tokenize(Qwen3Tokenizer(), ROW, self.config, assistant_prefill=None)
        self.assertTrue(encoding["text"].endswith("assistant\n<think>\n\n</think>\n\n"))
        self.assertEqual(encoding["answer_position"], len(encoding["input_ids"])-1)
        start = encoding["body_start"]
        self.assertEqual(encoding["text"][start:start+9], "Pick one.")

    def test_two_step_history_keeps_one_thinking_block(self):
        history = [{"role": "user", "content": "First"}, {"role": "assistant", "content": "C"}]
        text = tokenize(Qwen3Tokenizer(), ROW, self.config, assistant_prefill=None, history=history)["text"]
        self.assertEqual(text.count("<think>"), 1)
        self.assertTrue(text.endswith("</think>\n\n"))

    def test_answer_prefill_renders_with_thinking_off(self):
        text, _ = wrap(Qwen3Tokenizer(), ROW, "instruct", enable_thinking=False)
        self.assertTrue(text.endswith("</think>\n\nAnswer:"))

    def test_template_that_ignores_the_switch_is_refused(self):
        with self.assertRaisesRegex(ValueError, "thinking off"):
            tokenize(Qwen3Tokenizer(honors_switch=False), ROW, self.config, assistant_prefill=None)

    def test_config_requires_thinking_off(self):
        value = yaml.safe_load((MODELS/"exploratory-qwen3-8b.yaml").read_text())
        self.assertIs(ModelConfig.model_validate(value).model_dump()["enable_thinking"], False)
        value.pop("enable_thinking")
        with self.assertRaisesRegex(ValueError, "enable_thinking"): ModelConfig.model_validate(value)

    def test_existing_model_identities_are_unchanged(self):
        for path in sorted(MODELS.glob("*.yaml")):
            if "qwen3" not in path.name:
                with self.subTest(model=path.name):
                    self.assertEqual(load(path, ModelConfig).model_dump(), yaml.safe_load(path.read_text()))

    def test_head_sites_when_heads_are_wider_than_the_model(self):
        # Qwen3 32B: 64 heads x 128 = 8,192, wider than its 5,120 residual stream.
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from econ_interp.shared.components import shape, sites
        cfg = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=8)
        model = Qwen3ForCausalLM(cfg)
        config = SimpleNamespace(architecture="qwen3", n_layers=1, d_model=16, n_heads=4, head_dim=8,
                                 layer_module_path="model.layers", attn_module_path="self_attn", o_proj_path="self_attn.o_proj")
        shapes = {s.name: shape(s, 3, model, config) for s in sites(config, ["residual", "qkv", "heads"])}
        self.assertEqual(shapes["layer.0.q.pre_rope"], [1, 3, 32])
        self.assertEqual(shapes["layer.0.k.attention_input"], [1, 2, 3, 8])
        self.assertEqual(shapes["layer.0.heads.contributions"], [1, 3, 4, 16])
        self.assertEqual(shapes["layer.0.output"], [1, 3, 16])


if __name__ == "__main__":
    unittest.main()
