# Wiring: Exercises econ_interp.shared.models.adapters, econ_interp.stage0.stimuli.generate, econ_interp.shared.templates via
# scripts/validate_local.py and unittest discovery; checks this part of the experiment before
# target acceptance.
from types import SimpleNamespace
import unittest
from support import ByteTokenizer,fixture_config,merging_label_tokenizer
from econ_interp.shared.models.adapters import label_ids,tokenize,choose_leading_space,validate_labels
from econ_interp.stage0.stimuli.generate import generate
from econ_interp.shared.templates import variants


class Tokenization(unittest.TestCase):
    def test_single_token_labels(self):
        t=ByteTokenizer()
        for labels in [["A","B"],["1","2"],["A","B","C"]]:
            self.assertEqual(len(label_ids(t,labels,False,"Answer:")),len(labels))
        with self.assertRaises(ValueError):label_ids(t,["A","B"],True)

    def test_pilot_only_space_selection(self):
        rows=[dict(split="pilot",prompt_id="p",leading_space=s,valid_mass=v) for s,v in [(False,.6),(True,.8)]]
        self.assertTrue(choose_leading_space(rows))
        rows[0]["split"]="test"
        with self.assertRaises(ValueError):choose_leading_space(rows)

    def test_bpe_merge_does_not_change_next_token_choice_readout(self):
        tokenizer=merging_label_tokenizer()
        cfg=fixture_config()
        for mode in ("base","instruct"):
            for prompt in variants(generate(cfg)["problems"][0],cfg):
                if not prompt["labels"]: continue
                encoded=tokenize(tokenizer,prompt,SimpleNamespace(chat_template=mode,leading_space=False))
                prefix=tokenizer.encode(encoded["text"],add_special_tokens=False)
                self.assertEqual(encoded["input_ids"],prefix)
                self.assertEqual(encoded["answer_position"],len(prefix)-1)
                self.assertEqual(encoded["label_ids"],[ord(x) for x in prompt["labels"]])
                for label,token in zip(prompt["labels"],encoded["label_ids"]):
                    if label in "ABC":
                        self.assertNotEqual(tokenizer.encode(encoded["text"]+label),prefix+[token])
                    self.assertEqual(tokenizer.decode(prefix+[token],clean_up_tokenization_spaces=False),encoded["text"]+label)
        for labels in (["A","B"],["1","2"],["A","B","C"]):
            self.assertEqual(label_ids(tokenizer,labels,False,"Answer:"),[ord(x) for x in labels])
        with self.assertRaisesRegex(ValueError,"not exactly one token"):
            label_ids(tokenizer,["1","2"],True,"Answer:")

    def test_inexact_decoded_continuation_is_rejected(self):
        class ChangesBoundary(ByteTokenizer):
            def decode(self,ids,**kwargs):
                text=super().decode(ids,**kwargs)
                return text.replace(":A",": A")
        with self.assertRaisesRegex(ValueError,"exact next-token continuation"):
            label_ids(ChangesBoundary(),["A","B"],False,"Answer:")

    def test_special_colliding_and_stale_label_ids_are_rejected(self):
        tokenizer=ByteTokenizer()
        tokenizer.all_special_ids=[ord("A")]
        with self.assertRaisesRegex(ValueError,"special token"):
            label_ids(tokenizer,["A"],False,"Answer:")
        class Collides(ByteTokenizer):
            def encode(self,text,**kwargs):return [ord("A")]
        with self.assertRaisesRegex(ValueError,"collide"):
            label_ids(Collides(),["A","B"],False)
        config=SimpleNamespace(label_sets={"binary":["A","B"]},leading_space=False,
                               verified_label_ids={"binary":[ord("B"),ord("A")]})
        with self.assertRaisesRegex(ValueError,"not verified"):
            validate_labels(ByteTokenizer(),config,"Answer:")

    def test_chat_preserves_alignment(self):
        cfg=fixture_config(); problem=generate(cfg)["problems"][0]
        for p in variants(problem,cfg):
            if not p["labels"]: continue
            e=tokenize(ByteTokenizer(),p,SimpleNamespace(chat_template="instruct",leading_space=False))
            self.assertEqual(e["text"][e["offsets"][e["sites"]["a"]["final"]][0]],".")
            self.assertTrue(e["text"].endswith("<assistant>Answer:"))
