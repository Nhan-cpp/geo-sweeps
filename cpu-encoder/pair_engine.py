"""Deterministic paired cross-encoder inference and regression checks on public datasets."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[var]="1"

from collections import defaultdict
from pathlib import Path
import hashlib
import html
import json
import math
import re

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def require(ok,context):
    if not ok:raise ValueError(context)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def clean(text):
    return " ".join(re.sub(r"https?://\S+"," ",html.unescape(re.sub(r"<[^>]*>"," ",text))).split())


def variants(text,parts=None):
    if parts is None:
        a,b=text.split("\n",1)
        return list(map(clean,(text,a,b)))
    words=clean(text).split()
    n,m=len(words),len(parts)
    require(2<=m<=6 and n>=m,"Bad multi-view input")
    return [" ".join(words),*map(clean,parts),*[" ".join(words[n*i//m:n*(i+1)//m]) for i in range(m)]]


def init(token_file,graph):
    tokenizer=Tokenizer.from_file(str(token_file))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.inter_op_num_threads=1
    opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    opts.add_session_config_entry("session.intra_op.allow_spinning","0")
    session=ort.InferenceSession(str(graph),sess_options=opts,providers=["CPUExecutionProvider"])
    require(session.get_providers()==["CPUExecutionProvider"],"Unexpected provider")
    return tokenizer,session


def collate(batch):
    lengths=[len(q)+len(d)+3 for q,d in batch]
    longest=max(lengths)
    require(1<=len(batch)<=12 and longest<=239,"Input budget violation")
    tokens=np.zeros((len(batch),longest),dtype=np.int64)
    active=np.zeros_like(tokens)
    segment=np.zeros_like(tokens)
    for i,(q,d) in enumerate(batch):
        require(len(q)<=96 and len(d)<=140,"Length error")
        tokens[i,:lengths[i]]=[101,*q,102,*d,102]
        active[i,:lengths[i]]=1
        segment[i,2+len(q):lengths[i]]=1
    return {"input_ids":tokens,"attention_mask":active,"token_type_ids":segment}


def compute(session,qs,docs,panel):
    """Reuse the exact query/token-length/doc-id ordering on all platforms."""
    require(len(panel)==len(qs) and len(qs)>=1,"View alignment")
    job=sorted((len(qs[v])+len(docs[d]),d,v) for v,p in enumerate(panel) for d in p)
    require(len(job)==len(set(job)),"Duplicated pair")
    store=[{} for _ in qs]
    for t in range(0,len(job),12):
        block=job[t:t+12]
        out=session.run(["logits"],collate([(qs[v],docs[d]) for _,d,v in block]))[0]
        require(out.shape==(len(block),1) and np.isfinite(out).all(),"Bad prediction")
        for (_,d,v),val in zip(block,out[:,0].tolist(),strict=True):
            store[v][d]=val
    return [[store[v][d] for d in seq] for v,seq in enumerate(panel)],len(job)


def score(session,tokenizer,views,docs,case):
    encoded=tokenizer.encode_batch(views,add_special_tokens=False)
    lengths=[len(v.ids) for v in encoded]
    qs=[v.ids[:96] for v in encoded]
    base=case["base"]
    require(base==sorted(set(base)) and len(base)>=60,"Broken parent list")
    if "parts" in case:
        count=case["parts"]
        require(len(qs)==1+2*count,"Incorrect query count")
        panel=[base]+[case["parts_ids"]]*count+[case["chunk_ids"]]*count
    else:
        panel=[base,case["field_ids"],case["field_ids"]]
    require(all(set(x)<=set(base) and len(x)==len(set(x)) for x in panel),"Invalid cross-view panel")
    logits,n=compute(session,qs,docs,panel)
    result=dict(logits=logits,pairs=n,qwp=lengths,dwp=[len(docs[d]) for d in base],
                input_hash=fingerprint([qs,[[d,docs[d]] for d in base]]))
    if "additional" in case:
        other=case["additional"]
        require(not set(base)&set(other) and other==sorted(set(other)),"Duplicate control")
        anchor=case["repeat"]
        require(anchor in base,"Unknown repeated ID")
        chosen=sorted(other+[anchor],key=lambda d:(len(docs[d]),d)) if other else []
        values,nn=compute(session,qs[:1],docs,[chosen])
        tab=dict(zip(chosen,values[0],strict=True))
        result["increment"]=dict(n=nn,extra={d:tab[d] for d in other},control=tab.get(anchor),
                      d_lengths={d:len(docs[d]) for d in other},qlen=len(qs[0]),
                      input_hash=fingerprint([qs[0],[[d,docs[d]] for d in chosen]]))
        groups=defaultdict(list)
        for d in base:groups[tuple(docs[d])].append(d)
        result["equal_excerpt"]=[v for v in groups.values() if len(v)>1]
    return result


def test_graph(tokenizer,session):
    q,p,n=tokenizer.encode_batch(["What is the capital of France?","Paris is the capital of France.",
                           "A hedgehog eats insects."],add_special_tokens=False)
    req=collate([(q.ids,p.ids),(q.ids,n.ids)])
    a=session.run(["logits"],req)[0]
    b=session.run(["logits"],req)[0]
    require(a.shape==(2,1) and np.isfinite(a).all() and np.array_equal(a,b) and a[0,0]>a[1,0],
            "Cross-encoder sanity check failed")
    return a[:,0].tolist()
