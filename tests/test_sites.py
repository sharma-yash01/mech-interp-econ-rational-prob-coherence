# Wiring: Exercises econ_interp.stage0.stimuli.generate, econ_interp.shared.templates, econ_interp.shared.models.adapters via
# scripts/validate_local.py and unittest discovery; checks this part of the experiment before
# target acceptance.
from types import SimpleNamespace
import unittest
from support import ByteTokenizer,fixture_config
from econ_interp.stage0.stimuli.generate import generate
from econ_interp.shared.templates import variants
from econ_interp.shared.models.adapters import tokenize


class Sites(unittest.TestCase):
    def test_all_frames_orders_and_numeric_spans(self):
        config=fixture_config()
        prompts=list(variants(generate(config)["problems"][0],config))
        self.assertEqual(len(prompts),9)  # Eight presentation variants plus linked CE.
        for p in prompts:
            if not p["labels"]: continue
            for mode in ["base","instruct"]:
                e=tokenize(ByteTokenizer(),p,SimpleNamespace(chat_template=mode,leading_space=False))
                self.assertEqual(e["answer_position"],len(e["input_ids"])-1)
                for role in ["a","b"]:
                    for i in e["sites"][role]["numbers"]:
                        self.assertIn(chr(e["input_ids"][i]),"0123456789-/.")

    def test_terminal_punctuation_merged_with_newline(self):
        class Merged(ByteTokenizer):
            def __call__(self,text,**kwargs):
                base=super().__call__(text,**kwargs)
                i=text.index(".\n",text.index("Option A"))
                base["offset_mapping"][i]=(i,i+2)
                return base
        cfg=fixture_config(); p=next(variants(generate(cfg)["problems"][0],cfg))
        e=tokenize(Merged(),p,SimpleNamespace(chat_template="base",leading_space=False))
        a,b=e["offsets"][e["sites"]["a"]["final"]]
        self.assertEqual(e["text"][a:b],".\n")
