# Wiring: Exercises econ_interp.shared.config, econ_interp.shared.io, econ_interp.shared.joint via scripts/validate_local.py and unittest
# discovery; checks this part of the experiment before target acceptance.
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO
from support import ByteTokenizer
from econ_interp.shared.config import RunConfig
from test_local_collection import run_settings
from econ_interp.shared.io import RecordStore,read_json,write_json,digest
from econ_interp.shared.joint import validate_schedule,collect_sequences
from econ_interp.shared.response_protocol import PROTOCOL
from econ_interp.shared.guards import Blocked


class ChatTokenizer(ByteTokenizer):
    def apply_chat_template(self,messages,tokenize=False,add_generation_prompt=False,continue_final_message=False):
        text=''.join('<'+m['role']+'>'+m['content']+('' if continue_final_message and i==len(messages)-1 else '</'+m['role']+'>') for i,m in enumerate(messages))
        return text+('<assistant>' if add_generation_prompt else '')


def fixtures():
    records=[dict(id=f'p{i}',problem_id=f'p{i}',ledger_id=f'l{i}',split='pilot',analysis='exploratory',family='gain',body='Question '+str(i)+'\nAnswer:',spans={},labels=['A','B'] if i==0 else [],candidates=[] if i==0 else ['10','20'],response_protocol=PROTOCOL) for i in range(2)]
    schedule=dict(schema_version=1,independent_baseline='exploratory-baseline',maximum_turns=2,maximum_context_tokens=512,
                  sequences=[dict(id='seq',prompt_ids=['p0','p1'])],analysis_grouping='sequence_and_turn')
    return records,schedule


class Joint(unittest.TestCase):
    def test_full_history_candidate_isolation_resume(self):
        records,raw=fixtures(); schedule=validate_schedule(raw,records)
        cfg=SimpleNamespace(chat_template='instruct',leading_space=False,revision='a'*40,tokenizer_revision='b'*40)
        run=SimpleNamespace(purpose='exploratory'); calls=[]
        def evaluate(r,e,menus,key,existing):
            if existing: return
            calls.append(e['messages'])
            if r['labels']: return {'label_logits':[1,1],'conditional_probabilities':[.5,.5],'valid_label_mass':1},[]
            return {'summed_log_probabilities':[-2,-1],'probabilities':[.3,.7]},[]
        with tempfile.TemporaryDirectory() as d:
            store=RecordStore(d,{'fixture':True})
            rows=collect_sequences(records,schedule,ChatTokenizer(),cfg,run,store,evaluate)
            self.assertEqual(calls[1],[{'role':'user','content':'Question 0'},{'role':'assistant','content':'A'},{'role':'user','content':'Question 1'}])
            self.assertEqual(rows[1]['next_history'][-1]['content'],'20')
            self.assertEqual(rows[0]['selected_response']['tied_indices'],[0,1])
            self.assertEqual(rows,collect_sequences(records,schedule,ChatTokenizer(),cfg,run,store,evaluate))
            self.assertEqual(len(calls),2)
            store.path(rows[0]['id']).unlink()
            with self.assertRaisesRegex(ValueError,'missing parent'): collect_sequences(records,schedule,ChatTokenizer(),cfg,run,store,evaluate)

    def test_context_and_split_protection(self):
        records,raw=fixtures(); records[1]['split']='test'
        with self.assertRaises(Blocked): validate_schedule(raw,records)
        records[1]['split']='pilot'; raw['maximum_context_tokens']=1
        cfg=SimpleNamespace(chat_template='instruct',leading_space=False)
        with tempfile.TemporaryDirectory() as d,self.assertRaisesRegex(Blocked,'context bound'):
            collect_sequences(records,validate_schedule(raw,records),ChatTokenizer(),cfg,SimpleNamespace(purpose='exploratory'),RecordStore(d,{}),lambda *a:None)

    def test_real_hf_joint_preflight_collection_resume_and_export(self):
        for capture in ("off", "residual", "components"):
            with self.subTest(capture=capture): self.roundtrip(capture)

    def roundtrip(self,capture):
        from transformers import Qwen2Config,Qwen2ForCausalLM
        from econ_interp.shared.collection import execute
        from econ_interp.shared.release import verify_joint_handoff
        records,raw=fixtures(); tokenizer=ChatTokenizer()
        cfg=Qwen2Config(vocab_size=256,hidden_size=16,intermediate_size=24,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=512)
        cfg._attn_implementation='eager'; model=Qwen2ForCausalLM(cfg).eval().requires_grad_(False)
        settings=run_settings(); settings.update(capture='off',recording={},response_protocol=PROTOCOL,output_path='exploratory-baseline')
        base=RunConfig.model_validate(settings)
        config=SimpleNamespace(chat_template='instruct',leading_space=False,revision='a'*40,tokenizer_revision='b'*40,
            architecture='qwen2',n_layers=2,d_model=16,n_heads=2,head_dim=8,layer_module_path='model.layers',attn_module_path='self_attn',o_proj_path='self_attn.o_proj',
            model_dump=lambda:{'revision':'a'*40,'name':'fixture'},label_sets={},verified_label_ids={})
        selection={'selected_prompt_ids':['p0','p1'],'units':{f'p{i}':{'split':'pilot'} for i in range(2)}}
        def inputs(root,run): return config,records,{'run':run.model_dump(exclude={'resume'}),'selection':selection,'stimuli_manifest':'c'*64}
        with tempfile.TemporaryDirectory() as d,patch('econ_interp.shared.collection.inputs',side_effect=inputs),patch('econ_interp.shared.collection.load_tokenizer',return_value=tokenizer),patch('econ_interp.shared.collection.load_model',return_value=(model,tokenizer)),patch('econ_interp.shared.collection.inspect_runtime',return_value={'fixture':'cpu'}),redirect_stdout(StringIO()):
            root=Path(d)
            self.assertEqual(execute(root,base,preflight=True)['status'],'PASS')
            execute(root,base)
            write_json(root/'sequence.json',raw)
            recording=run_settings()['recording'] if capture!='off' else {}
            if capture=='components': recording['components']=['residual','qkv','mlp','attention','heads','normalization']
            joint=RunConfig.model_validate({**settings,'capture':capture,'recording':recording,'output_path':'exploratory-joint','context_mode':'joint','sequence_manifest':'sequence.json'})
            self.assertEqual(execute(root,joint,preflight=True)['status'],'PASS')
            with patch('econ_interp.shared.joint.score',side_effect=KeyboardInterrupt('fixture interruption')):
                with self.assertRaises(KeyboardInterrupt): execute(root,joint)
            self.assertEqual(read_json(root/joint.output_path/'progress.json')['completed'],1)
            self.assertFalse((root/joint.output_path/'complete.json').exists())
            self.assertEqual(execute(root,joint)['prompt_count'],2)
            self.assertEqual(execute(root,joint)['prompt_count'],2)
            self.assertEqual(verify_joint_handoff(root/joint.output_path)['status'],'SEMANTICALLY_VERIFIED')
            if capture!='off':
                from econ_interp.shared.io import read_parquet
                captured=list(read_parquet(root/joint.output_path/'scores_exploratory.parquet'))
                self.assertTrue(all(len(row['archive_records'])==3 for row in captured))


class AfriatResets(unittest.TestCase):
    def test_eight_budget_blocks_preserve_both_full_traversals(self):
        from econ_interp.shared.joint import schedule_from_records

        rows = [{"id": f"budget-{i}", "problem_id": f"problem-{i}", "item_index": i,
                 "family": "afriat", "template": "canonical", "frame": "canonical",
                 "order": "forward", "split": "profile",
                 "formal": {"kind": "afriat", "dataset_id": "D15-fixture"}}
                for i in range(100)]
        schedule = schedule_from_records(rows, "fixture", group_by="profile_dataset",
                                         sort_by=["item_index"], maximum_turns=100,
                                         maximum_context_tokens=8192, analysis_grouping="fixture",
                                         sequence_orders=["forward", "reverse"], profile_afriat_block_turns=8)
        for direction in ("forward", "reverse"):
            blocks = [s for s in schedule["sequences"] if f":{direction}:" in s["id"]]
            self.assertEqual([len(s["prompt_ids"]) for s in blocks], [8]*12+[4])
            expected = [row["id"] for row in rows]
            if direction == "reverse":
                expected.reverse()
            self.assertEqual([p for s in blocks for p in s["prompt_ids"]], expected)
