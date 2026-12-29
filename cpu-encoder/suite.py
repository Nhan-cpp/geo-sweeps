"""CPU integration and throughput tests, strictly bound to the selected fixture."""
from pair_engine import clean,compute,fingerprint,init,require,score,test_graph,variants
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from time import monotonic,sleep
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import platform
import sys
from urllib.request import Request,urlopen

import numpy
import pyarrow.parquet as pq
import onnxruntime
import tokenizers


def sha(file):
    with file.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def verify(file,n,target):
    require(file.stat().st_size==n,"Length mismatch")
    if len(target)==64:
        result=sha(file)
    else:
        h=hashlib.sha1(f"blob {n}\0".encode())
        with file.open("rb") as f:
            for x in iter(lambda:f.read(2**20),b""):h.update(x)
        result=h.hexdigest()
    require(result==target,"Public resource digest mismatch")


def get(name,sources,cache,local):
    size,digest,url=sources[name]
    if local:
        file=Path(local[name])
        verify(file,size,digest)
        return file
    require(url.startswith(("https://raw.githubusercontent.com/EIT-NLP/Query-Decompose/",
               "https://huggingface.co/cross-encoder/ms-marco-MiniLM-L2-v2/",
               "https://huggingface.co/datasets/tempo26/Tempo/")),"Unexpected source")
    cache.mkdir(exist_ok=True,parents=True)
    file=cache/digest
    if file.is_file():
        verify(file,size,digest)
        return file
    for attempt in range(4):
        tmp=file.with_suffix(f".{attempt}.part")
        try:
            req=Request(url,headers={"User-Agent":"cpu-cross-encoder-tests/1.0"})
            with urlopen(req,timeout=80) as stream,tmp.open("wb") as f:
                total=0
                for buf in iter(lambda:stream.read(2**20),b""):
                    total+=len(buf)
                    require(total<=size,"Unexpected download length")
                    f.write(buf)
            verify(tmp,size,digest)
            tmp.replace(file)
            return file
        except (ValueError,OSError) as e:
            print("retry",name,attempt+1,type(e).__name__,getattr(e,"code",""),flush=True)
            if attempt<3:sleep(1+2*attempt)
    raise RuntimeError("Could not verify "+name)


def rows(file):
    csv.field_size_limit(16_777_216)
    with file.open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)


def docs_for(file,corpus):
    if corpus=="tempo":
        for part in pq.ParquetFile(file,memory_map=True,pre_buffer=False).iter_batches(
                batch_size=192,columns=["id","content"],use_threads=False):
            yield from zip(part.column(0).to_pylist(),part.column(1).to_pylist(),strict=True)
    else:
        for r in rows(file):
            yield r["id"],((r.get("title") or "")+" "+(r.get("content") or "")).strip()


def load(corpus,domain,panel,source,tk):
    def file(key):return source("/".join((corpus,domain,key)))
    need={r["qid"] for r in panel}
    require(len(need)==len(panel),"Repeated query ID")
    if corpus=="tempo":
        queries=pq.ParquetFile(file("examples")).read(columns=["id","query"],use_threads=False).to_pylist()
        prepared={r["id"]:variants(r["query"]) for r in queries if r["id"] in need}
        docfile=file("documents")
    else:
        require(corpus=="multi","Unsupported source")
        parents={}
        parts=defaultdict(list)
        for r in rows(file("query")):
            name=r.get("query_id") or r.get("id")
            if name in need:parents[name]=r.get("query_content") or r.get("content") or ""
        for r in rows(file("sub")):
            name=r.get("query_id") or r.get("id")
            key,marker,_=name.partition("_subq_")
            value=r.get("query_content") or r.get("content") or ""
            if marker and key in need and value.strip():parts[key].append(value)
        prepared={k:variants(v,parts[k]) for k,v in parents.items()}
        docfile=file("document")
    require(prepared.keys()==need,"Missing query")
    wanted=set().union(*(set(x["base"])|set(x.get("additional",[])) for x in panel))
    table={}
    buf=[]
    def flush():
        enc=tk.encode_batch([clean(x) for _,x in buf],add_special_tokens=False)
        for (d,_),s in zip(buf,enc,strict=True):table[d]=s.ids[:140]
        buf.clear()
    for d,text in docs_for(docfile,corpus):
        if d in wanted:
            buf.append((d,text))
            if len(buf)==64:flush()
    if buf:flush()
    require(table.keys()==wanted,"Missing input")
    return prepared,table


def fixture(root,shard):
    index=json.loads((root/"shards.json").read_bytes())
    require(sha(root/"sources.json")==index["inputs"],"Invalid source list")
    meta=index["shards"][shard]
    f=root/f"shard-{shard:02d}.jsonl.gz"
    require(meta["file"]==f.name and sha(f)==meta["sha256"],"Invalid suite")
    with gzip.open(f,"rt",encoding="utf8") as stream: cases=list(map(json.loads,stream))
    require(len(cases)==meta["rows"],"Case count mismatch")
    return meta,cases


def details():
    model=platform.processor()
    if sys.platform=="linux":
        with open("/proc/cpuinfo",encoding="utf8") as desc:
            model=next((t.split(":",1)[1].strip() for t in desc if t.startswith("model name")),"unknown")
    return dict(os=platform.system(),python=platform.python_version(),cpu=model,
                numpy=numpy.__version__,onnxruntime=onnxruntime.__version__,tokenizers=tokenizers.__version__,
                provider="CPUExecutionProvider",threads=2,batch=12,source=sha(Path(__file__).with_name("pair_engine.py")),
                suite=sha(Path(__file__)),run=os.getenv("GITHUB_RUN_ID"),commit=os.getenv("GITHUB_SHA"))


def run(args):
    start=monotonic()
    meta,cases=fixture(args.fixtures,args.shard)
    if args.limit:cases=cases[:args.limit]
    sources=json.loads((args.fixtures/"sources.json").read_bytes())
    local=json.loads(args.local.read_bytes()) if args.local else {}
    source=lambda key:get(key,sources,args.cache,local)
    tk,session=init(source("tokenizer.json"),source("model.onnx"))
    info=details()
    info.update(shard=args.shard,fixture=meta["sha256"],check=test_graph(tk,session))
    print("device",info["cpu"],"provider",info["provider"],"suite",args.shard,len(cases),flush=True)
    args.out.mkdir(exist_ok=True,parents=True)
    path=args.out/f"results-{args.shard:02d}.jsonl.gz"
    report=args.out/f"check-{args.shard:02d}.json"
    count=total=0
    try:
        with path.open("xb") as base,gzip.GzipFile(fileobj=base,mode="wb",filename="",mtime=0,compresslevel=5) as target:
            for (corpus,domain),group in groupby(cases,key=lambda r:(r["collection"],r["domain"])):
                panel=list(group)
                questions,docs=load(corpus,domain,panel,source,tk)
                for r in panel:
                    values=score(session,tk,questions[r["qid"]],docs,r)
                    key=fingerprint(r)
                    item={"key":key,**values}
                    total+=values["pairs"]+values.get("increment",{}).get("n",0)
                    target.write((json.dumps(item,separators=(",",":"),allow_nan=False)+"\n").encode())
                    count+=1
                    elapsed=monotonic()-start
                    if count==1 or count%20==0 or count==len(cases):
                        print("finished",count,"of",len(cases),"pairs",total,"elapsed",round(elapsed,1),
                              "pairs/s",round(total/elapsed,1),flush=True)
                    if args.seconds and elapsed>args.seconds and count!=len(cases):
                        raise TimeoutError("Time limit reached after a complete example")
                del docs,questions
        if not args.limit:
            require((total,count)==(meta["pairs"],meta["rows"]),"Workload changed")
    finally:
        info.update(completed=count,pairs=total,elapsed=monotonic()-start,
                    complete=count==meta["rows"] and total==meta["pairs"],sha256=sha(path) if path.is_file() else None)
        with report.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--shard",required=True,type=int,choices=range(11))
    p.add_argument("--out",type=Path,default=Path("output"))
    p.add_argument("--fixtures",type=Path,default=Path("fixtures"))
    p.add_argument("--cache",type=Path,default=Path("testdata"))
    p.add_argument("--local",type=Path)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--seconds",type=int,default=0)
    run(p.parse_args())
