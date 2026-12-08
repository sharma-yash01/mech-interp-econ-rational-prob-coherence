# Wiring: Exercises econ_interp.shared.io, econ_interp.shared.models.resolve via scripts/validate_local.py and unittest
# discovery; checks this part of the experiment before target acceptance.
"""Offline metadata-resolution checks; no downloads or model weights."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import yaml
from support import ByteTokenizer, merging_label_tokenizer
from econ_interp.shared.io import read_json
from econ_interp.shared.models.resolve import resolve_checkpoint


class ModelResolution(unittest.TestCase):
    def resolve(self, root, tokenizer, leading_space):
        source=Path(__file__).resolve().parents[1]/"config/models/qwen2.5-7b-instruct.yaml"
        output=root/"config/models/exploratory-resolved.yaml"
        metadata=SimpleNamespace(model_type="qwen2",num_hidden_layers=2,hidden_size=8,
                                 num_attention_heads=2,head_dim=4)
        with patch("econ_interp.shared.models.resolve.verify_sources"), \
                patch("huggingface_hub.HfApi") as api, \
                patch("transformers.AutoConfig.from_pretrained",return_value=metadata), \
                patch("transformers.AutoTokenizer.from_pretrained",return_value=tokenizer), \
                patch("transformers.AutoModelForCausalLM.from_pretrained") as weights:
            api.return_value.model_info.return_value.sha="a"*40
            try:
                return resolve_checkpoint(root,source,output,"a"*40,leading_space)
            finally:
                weights.assert_not_called()

    def test_resolves_all_label_sets_with_bpe_merges_without_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            report=self.resolve(root,merging_label_tokenizer(),False)
            output=yaml.safe_load((root/"config/models/exploratory-resolved.yaml").read_text())
            self.assertFalse(output["leading_space"])
            self.assertEqual(output["verified_label_ids"],
                             {"binary":[65,66],"numeric":[49,50],"ternary":[65,66,67]})
            self.assertEqual(report["label_readout"],"single_next_token_on_fixed_prompt_prefix")
            self.assertEqual(read_json(root/"reports/model_resolution/exploratory-resolved.json"),report)

    def test_invalid_labels_never_write_resolved_config(self):
        class ChangesBoundary(ByteTokenizer):
            def decode(self,ids,**kwargs):
                return super().decode(ids,**kwargs).replace(":A",": A")
        for tokenizer,spacing,error in (
                (ByteTokenizer(),True,"not exactly one token"),
                (ChangesBoundary(),False,"exact next-token continuation")):
            with self.subTest(error=error),tempfile.TemporaryDirectory() as directory:
                root=Path(directory)
                with self.assertRaisesRegex(ValueError,error):self.resolve(root,tokenizer,spacing)
                self.assertFalse((root/"config/models/exploratory-resolved.yaml").exists())
                self.assertFalse((root/"reports/model_resolution").exists())
