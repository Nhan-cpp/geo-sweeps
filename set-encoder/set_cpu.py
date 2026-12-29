"""Small inference-only CPU path for webis/set-encoder-base, Apache-2.0.

See README.md for sources.
Use real documents only (sample_missing_docs=False). No stochastic padding.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json, math, time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer
from fetch_model import WEIGHTS, verify

QMAX, DMAX = 32, 140

class SetScorer:
    def __init__(self, weights=WEIGHTS, threads=4):
        if threads < 1:
            raise ValueError("Positive thread count required")
        torch.set_num_threads(threads)
        torch.set_float32_matmul_precision("highest")
        self.path = Path(weights)
        for name in ("model.safetensors", "tokenizer.json", "config.json"):
            verify(self.path/name, name)
        self.tk = Tokenizer.from_file(str(self.path/"tokenizer.json"))
        self.tk.no_padding()
        self.tk.no_truncation()
        self.cls, self.inter, self.sep, self.pad = [self.tk.token_to_id(x)
              for x in ["[CLS]","[DOC]","[SEP]","[PAD]"]]
        if (self.cls,self.inter,self.sep,self.pad)!=(101,30522,102,0):
            raise ValueError("Unexpected tokenizer")
        self.w = load_file(str(self.path/"model.safetensors"), device="cpu")
        self.cfg = json.loads((self.path/"config.json").read_bytes())
        if self.cfg["backbone_model_type"]!="electra" or not self.cfg["add_extra_token"]:
            raise ValueError("Unsupported backbone")
        if not all(t.dtype == torch.float32 and t.device.type=="cpu" for t in self.w.values()):
            raise ValueError("Only float32 on CPU")
        self.heads = self.cfg["num_attention_heads"]
        self.dim = self.cfg["hidden_size"]
        self.layers = self.cfg["num_hidden_layers"]

    def tokenize(self, query, documents):
        # Keep actual WordPieces, never decode and re-tokenize truncated words.
        enc = self.tk.encode_batch([query,*documents], add_special_tokens=False)
        q = enc[0].ids[:QMAX]
        common = [self.cls,self.inter,*q,self.sep]
        items = [common+t.ids[:DMAX]+[self.sep] for t in enc[1:]]
        return items, len(common), len(enc[0].ids)

    def tensors(self, samples, boundary):
        b, l = len(samples), max(map(len,samples))
        if b<1 or b>100 or l>512 or boundary<3:
            raise ValueError("Unexpected shape")
        ids = torch.tensor([x+[self.pad]*(l-len(x)) for x in samples],dtype=torch.long)
        col = torch.arange(l)[None,:]
        active = col < torch.tensor(list(map(len,samples)))[:,None]
        seg = (active & (col>=boundary)).long()
        return ids, active, seg

    def _norm(self, a, name):
        return F.layer_norm(a,(self.dim,),self.w[name+".weight"],self.w[name+".bias"],
                            self.cfg["layer_norm_eps"])

    def _dense(self, x, name):
        return F.linear(x,self.w[name+".weight"],self.w[name+".bias"])

    def _heads(self, x):
        return x.view(x.size(0),x.size(1),self.heads,-1).transpose(1,2)

    @staticmethod
    def _extend(x):
        # A linear map and selecting [DOC] commute. Project each value only once.
        return torch.cat([x,x[:,:,1].transpose(0,1).unsqueeze(0).expand(x.size(0),-1,-1,-1)],dim=2)

    @torch.inference_mode()
    def logits(self, samples, boundary, interact=True, reference=False):
        ids, active, seg = self.tensors(samples,boundary)
        b,l = ids.shape
        pos = torch.arange(l)[None,:]
        w = self.w
        x = (w["embeddings.word_embeddings.weight"][ids] + w["embeddings.token_type_embeddings.weight"][seg]
             + w["embeddings.position_embeddings.weight"][pos])
        x = self._norm(x,"embeddings.LayerNorm")
        valid = active if not interact else torch.cat([active,~torch.eye(b,dtype=torch.bool)],dim=1)
        mask = torch.zeros_like(valid,dtype=x.dtype).masked_fill_(~valid,torch.finfo(x.dtype).min)[:,None,None,:]
        for layer in range(self.layers):
            p = f"encoder.layer.{layer}."
            a = p+"attention."
            q = self._heads(self._dense(x,a+"self.query"))
            # Slow path follows the authors' order: append the interaction vector first, then project.
            kv = x
            if reference and interact:
                kv = torch.cat([x,x[:,1].unsqueeze(0).expand(b,-1,-1)],dim=1)
            k = self._heads(self._dense(kv,a+"self.key"))
            v = self._heads(self._dense(kv,a+"self.value"))
            if interact and not reference:
                k,v = self._extend(k),self._extend(v)
            ctx = F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.)
            ctx = ctx.transpose(1,2).contiguous().view(b,l,self.dim)
            if layer==self.layers-1 and not reference:
                # No further token interactions, so only CLS uses the last FFN.
                ctx = ctx[:,:1]
                x = x[:,:1]
            x = self._norm(x+self._dense(ctx,a+"output.dense"), a+"output.LayerNorm")
            y = F.gelu(self._dense(x,p+"intermediate.dense"))
            x = self._norm(x+self._dense(y,p+"output.dense"),p+"output.LayerNorm")
        scores = self._dense(x[:,0], "linear")[:,0]
        if not torch.isfinite(scores).all():
            raise ArithmeticError("Nonfinite output")
        return scores.tolist()

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,default=4)
    a=parser.parse_args()
    m=SetScorer(threads=a.threads)
    print("torch",torch.__version__, "threads",torch.get_num_threads(),m.cls,m.inter,m.sep)
    short,boundary,_=m.tokenize("What is the capital of France?",
      ["Paris is the capital of France.","France is a country in Europe.","The Eiffel Tower is in Paris."])
    y=m.logits(short,boundary)
    print("example",y)
    assert y[0]>y[1]
    q="What is the city of Paris? "*6
    docs=[f"The city of Paris in the year {1900+i} was a center of cultural life. "*11 for i in range(20)]
    xs,b,_=m.tokenize(q,docs)
    print("input",len(xs),max(map(len,xs)))
    t=time.perf_counter()
    fast=m.logits(xs,b)
    print("seconds per window",time.perf_counter()-t,flush=True)
    other=m.logits(xs,b,reference=True)
    rev=m.logits(xs[::-1],b)[::-1]
    print("max implementation and permutation difference",
       max(abs(u-v) for u,v in zip(fast,other)),max(abs(u-v) for u,v in zip(fast,rev)))
    assert max(abs(u-v) for u,v in zip(fast,other))<1e-4
