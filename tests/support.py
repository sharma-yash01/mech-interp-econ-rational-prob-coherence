# Wiring: Provides tiny models, tokenizers and synthetic configs imported by tests; isolates
# software checks from production study collection.
from types import SimpleNamespace
import torch
from econ_interp.shared.config import StimuliConfig


class ByteTokenizer:
    pad_token_id=0
    eos_token_id=0
    is_fast=True
    def encode(self,text,add_special_tokens=False): return list(text.encode("ascii"))
    def decode(self,ids,**kwargs): return bytes(ids).decode("ascii")
    def __call__(self,text,**kwargs):
        return {"input_ids":self.encode(text),"offset_mapping":[(i,i+1) for i in range(len(text))]}
    def convert_ids_to_tokens(self,i): return chr(i)
    def apply_chat_template(self,messages,**kwargs):
        return "<user>"+messages[0]["content"]+"</user><assistant>"+messages[1]["content"]


def merging_label_tokenizer():
    """Offline HF/BPE fixture with label, numeric and punctuation boundary merges."""
    from tokenizers import Tokenizer, models, decoders
    from transformers import PreTrainedTokenizerFast
    vocab={chr(i):i for i in range(128)}
    merges=[(":",x) for x in "ABC01-.$ "]+[("1","0"),("10","0")]
    for a,b in merges:
        vocab[a+b]=len(vocab)
    backend=Tokenizer(models.BPE(vocab=vocab,merges=merges))
    backend.decoder=decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=backend,pad_token="\x00",
        chat_template="{% for message in messages %}<{{ message['role'] }}>{{ message['content'] }}{% endfor %}")


class Block(torch.nn.Module):
    def __init__(self,width):
        super().__init__()
        self.attn=torch.nn.Linear(width,width,bias=False)
        self.post_attention_layernorm=torch.nn.LayerNorm(width)
        self.mlp=torch.nn.Linear(width,width,bias=False)
    def forward(self,hidden_states):
        h=hidden_states+self.attn(hidden_states)
        return h+self.mlp(self.post_attention_layernorm(h))


class TinyModel(torch.nn.Module):
    """Local fixture only; not a study model or a substitute HF validation."""
    def __init__(self,width=8,layers=2):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=width, use_cache=False)
        with torch.random.fork_rng():
            torch.manual_seed(8)
            self.model=torch.nn.Module()
            self.model.embed_tokens=torch.nn.Embedding(256,width)
            self.model.layers=torch.nn.ModuleList([Block(width) for _ in range(layers)])
            self.model.norm=torch.nn.LayerNorm(width)
            self.lm_head=torch.nn.Linear(width,256,bias=False)
        self.eval().requires_grad_(False)
    @property
    def device(self):
        return self.model.embed_tokens.weight.device

    def forward(self,input_ids,attention_mask=None,use_cache=False):
        h=self.model.embed_tokens(input_ids)
        for layer in self.model.layers: h=layer(h)
        return SimpleNamespace(logits=self.lm_head(self.model.norm(h)))


def fixture_config():
    return StimuliConfig.model_validate({"schema_version":1,"purpose":"fixture","master_seed":43,
        "templates":[{"id":"canonical","prefix":"Choose one of two gambles. Each is played once.","instruction":"Answer with only the {label_kind} {labels}.","few_shot":""}],
        "frames":["canonical","units","fraction","labels"],"orders":["forward","reverse"],
        "families":[{"name":"gain","set_id":"fixture-gain","split":"fixture","count":2,"selection":"seeded_stratified_without_replacement","continuous_distribution":"none","max_attempts_per_stratum":4,
        "strata":[{"id":"probability-sweep","quota":2,"levels":{"a_p":["1/2","4/5"]},"continuous":{},"fixed":{"a_hi":100,"a_lo":0,"b_p":1,"b_hi":40,"b_lo":40},"varies":["a_p"],"held_fixed":["a_hi","a_lo","b_p","b_hi","b_lo"],"exclusions":[]}]}]})
