# Wiring: Exercises econ_interp.shared.models.adapters, econ_interp.shared.models.continuations, econ_interp.shared.readout.teacher_forced via
# scripts/validate_local.py and unittest discovery; checks this part of the experiment before
# target acceptance.
"""Offline regressions for scoring and recording the same fixed-prefix tokens."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

from support import ByteTokenizer, merging_label_tokenizer
from econ_interp.shared.models.adapters import tokenize, wrap
from econ_interp.shared.models.continuations import CONTINUATION_TOKENIZATION, encode_continuation
from econ_interp.shared.readout.teacher_forced import encode_candidates
from econ_interp.shared.recording import prepare_trajectories


class Continuations(unittest.TestCase):
    def test_complete_menus_preserve_prefix_and_offsets_for_both_spacing_modes(self):
        tokenizer=merging_label_tokenizer()
        candidates=["0","1","100","-10.5",".5","1/2","$10","10%"]
        for mode in ("base","instruct"):
            text,_=wrap(tokenizer,{"body":"Question about 100 dollars\nAnswer:"},mode)
            prefix=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
            for space in (False,True):
                with self.subTest(mode=mode,space=space):
                    menus=encode_candidates(tokenizer,text,candidates,space)
                    self.assertEqual([t["candidate"] for t in menus],candidates)
                    self.assertEqual(len({t["id"] for t in menus}),len(candidates))
                    self.assertTrue(any(t["input_ids"]!=tokenizer.encode(t["rendered_text"]) for t in menus))
                    for t in menus:
                        k=t["prefix_length"]
                        suffix=(" " if space else "")+t["candidate"]
                        continuation=tokenizer(suffix,add_special_tokens=False,return_offsets_mapping=True)
                        self.assertEqual(t["input_ids"][:k],prefix["input_ids"])
                        self.assertEqual(t["input_ids"][k:],continuation["input_ids"])
                        self.assertEqual(t["offsets"][:k],[list(s) for s in prefix["offset_mapping"]])
                        self.assertEqual(t["offsets"][k:],[[a+len(text),b+len(text)] for a,b in continuation["offset_mapping"]])
                        self.assertEqual(tokenizer.decode(t["input_ids"],clean_up_tokenization_spaces=False),text+suffix)
                        self.assertEqual(t["tokenization"],CONTINUATION_TOKENIZATION)

    def test_unicode_offsets_are_character_offsets_not_byte_or_token_offsets(self):
        from tokenizers import Tokenizer, models, pre_tokenizers, decoders
        from transformers import PreTrainedTokenizerFast
        vocab={c:i for i,c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
        backend=Tokenizer(models.BPE(vocab=vocab,merges=[]))
        backend.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)
        backend.decoder=decoders.ByteLevel()
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=backend)
        text="Question: €100 → π\nAnswer:"
        suffix="−1.5"
        t=encode_continuation(tokenizer,text,suffix)
        k=t["prefix_length"]
        self.assertEqual(tokenizer.decode(t["input_ids"],clean_up_tokenization_spaces=False),text+suffix)
        self.assertNotEqual(k,len(text))
        self.assertTrue(all(len(text)<=a<=b<=len(text+suffix) for a,b in t["offsets"][k:]))
        self.assertEqual(t["offsets"][k][0],len(text))
        self.assertEqual(t["offsets"][-1][1],len(text+suffix))

    def test_empty_duplicate_special_and_invalid_offsets_are_rejected(self):
        for menu in ([],[""],["1","1"]):
            with self.subTest(menu=menu),self.assertRaises(ValueError):
                encode_candidates(ByteTokenizer(),"Answer:",menu,False)
        tokenizer=ByteTokenizer()
        tokenizer.all_special_ids=[ord("1")]
        with self.assertRaisesRegex(ValueError,"special token"):
            encode_candidates(tokenizer,"Answer:",["1"],False)
        class BadOffsets(ByteTokenizer):
            def __call__(self,text,**kwargs):
                value=super().__call__(text,**kwargs)
                value["offset_mapping"][-1]=(0,len(text)+1)
                return value
        with self.assertRaisesRegex(ValueError,"offset outside"):
            encode_candidates(BadOffsets(),"Answer:",["10"],False)
        class MissingOffsets(ByteTokenizer):
            def __call__(self,text,**kwargs):
                value=super().__call__(text,**kwargs)
                value["offset_mapping"].pop()
                return value
        with self.assertRaisesRegex(ValueError,"counts disagree"):
            encode_candidates(MissingOffsets(),"Answer:",["10"],False)

    def test_archive_replays_piecewise_ids_and_rejects_altered_metadata(self):
        tokenizer=merging_label_tokenizer()
        record=dict(id="exploratory-p",problem_id="p",ledger_id="ledger",split="pilot",
                    family="gain",analysis="exploratory",body="Question about 100\nAnswer:",
                    spans={},labels=[],candidates=["0","-10.5","100"])
        config=SimpleNamespace(chat_template="instruct",leading_space=False,
                               revision="a"*40,tokenizer_revision="b"*40)
        encoding=tokenize(tokenizer,record,config)
        menus=encode_candidates(tokenizer,encoding["text"],record["candidates"],False)
        run=SimpleNamespace(recording=SimpleNamespace(trajectories="all_candidates"),
                            purpose="exploratory",context_mode="independent")
        def prepare(selected):
            return prepare_trajectories([record],[encoding],[selected],tokenizer,config,run,"run")
        metadata,joins=prepare(menus)
        self.assertEqual(len(metadata),1+len(menus))
        for t in menus:
            archived=metadata[joins[record["id"]][t["id"]]]
            self.assertEqual(archived["input_ids"],t["input_ids"])
            self.assertEqual(archived["offsets"],t["offsets"])
            self.assertEqual(archived["rendered_text"],t["rendered_text"])
            self.assertEqual(archived["candidate_prefix_length"],len(encoding["input_ids"]))
            self.assertEqual(archived["attention_mask"],[1]*len(t["input_ids"]))
            self.assertEqual(archived["continuation_tokenization"],CONTINUATION_TOKENIZATION)
        for field in ("input_ids","offsets","prefix_length","rendered_text","tokenization"):
            bad=deepcopy(menus)
            if field=="input_ids":bad[0][field][0]=ord("X")
            elif field=="offsets":bad[0][field][-1]=[0,1]
            elif field=="prefix_length":bad[0][field]-=1
            else:bad[0][field]="changed"
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,"replay tokenization/offset mismatch"):
                prepare(bad)
        run.recording.trajectories="prompt"
        metadata,joins=prepare(menus)
        self.assertEqual(len(metadata),1)
        self.assertEqual(set(joins[record["id"]]),{None})
