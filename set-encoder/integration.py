"""CPU integration suite for Set-Encoder and upstream tournament scheduling."""
import argparse,gzip,hashlib,html,json,math,os,platform,re
from pathlib import Path
from time import monotonic,sleep
from urllib.request import Request,urlopen
from blitz_adapter import schedule,require,SEED,check_consistent
from fetch_model import fetch,WEIGHTS
from set_cpu import SetScorer
import torch,numpy,pyarrow,tokenizers,safetensors,networkx
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent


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
    require(url.startswith("https://huggingface.co/datasets/tempo26/Tempo/"),"Unexpected source")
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


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def clean(text):
    return " ".join(re.sub(r"https?://\S+"," ",html.unescape(re.sub(r"<[^>]*>"," ",text))).split())


def read_panel(index):
    source=HERE/"fixtures"
    layout=json.loads((source/"panels.json").read_bytes())
    require(sha(source/"resources.json")==layout["resources"],"Public resources")
    data=json.loads((source/"resources.json").read_bytes())
    p=source/f"panel-{index:02d}.json"
    meta=layout["panels"][index]
    rows=json.loads(p.read_bytes())
    require(sha(p)==meta["hash"] and len(rows)==meta["rows"] and all(
            t["domain"]==meta["domain"] and len(t["ids"])==len(set(t["ids"]))==60 for t in rows),"Fixture changed")
    return meta,rows,data


def texts(domain,requests,cache,sources,local):
    def file(s):return get("tempo/"+domain+"/"+s,sources,cache,local)
    targets={r["qid"] for r in requests}
    chosen={z for r in requests for z in r["ids"]}
    raw=pq.ParquetFile(file("examples")).read(columns=["id","query"],use_threads=False).to_pylist()
    qs={row["id"]:clean(row["query"]) for row in raw if row["id"] in targets}
    docs={}
    for group in pq.ParquetFile(file("documents"),memory_map=True,pre_buffer=False).iter_batches(
            batch_size=192,columns=["id","content"],use_threads=False):
        for key,text in zip(group[0].to_pylist(),group[1].to_pylist(),strict=True):
            if key in chosen:docs[key]=clean(text)
    require(set(qs)==targets and len(requests)==len(qs) and set(docs)==chosen,"Missing public ID")
    for r in requests:yield r,qs[r["qid"]],[docs[key] for key in r["ids"]]


def inputs(model,r,query,docs):
    seqs,at,_=model.tokenize(query,docs)
    require(fingerprint([r["ids"],seqs,at])==r["tokens"],"Token mismatch")
    return seqs,at


def run_calls(run_one):
    available={}
    def rank(group):
        seq=tuple(group)
        require(len(seq)==len(set(seq)) and 1<=len(seq)<=60 and set(seq)<=set(range(60)),"List identity")
        if seq not in available:
            v=run_one(list(seq))
            require(len(v)==len(group) and all(math.isfinite(x) for x in v),"Non-finite or missing")
            available[seq]=v
        s=dict(zip(seq,available[seq]))
        return sorted(seq,key=lambda i:(-s[i],i))
    pool=list(range(60))
    initial=[pool[j:j+20] for j in (0,20,40)]
    for seq in initial:rank(seq)
    full=rank(pool)
    scores={k:v for seq in initial for k,v in zip(seq,available[tuple(seq)],strict=True)}
    raw=sorted(pool,key=lambda k:(-scores[k],k))
    moving=list(pool)
    for j in (40,30,20,10,0):moving[j:j+20]=rank(moving[j:j+20])
    graph=schedule(rank)
    trace=[(list(seq),scores) for seq,scores in available.items()]
    return dict(blitz=graph,raw=raw[:10],sliding=moving[:10],full=full[:10],trace=trace)


def test_backend(m,s,b):
    x=s[:12]
    fast=m.logits(x,b)
    slow=m.logits(x,b,reference=True)
    rev=m.logits(x[::-1],b)[::-1]
    delta=lambda a,c:max(abs(u-v) for u,v in zip(a,c,strict=True))
    drift=delta(fast,slow)
    require(drift<1e-4 and fast==m.logits(x,b),"CPU regression")
    return dict(reordered=delta(fast,rev),reference=drift)


def environment():
    device=platform.processor()
    if platform.system()=="Linux":
        with open("/proc/cpuinfo",encoding="utf8") as cpu:
            device=next((l.split(":",1)[1].strip() for l in cpu if l.startswith("model name")),"unknown")
    files=["integration.py","set_cpu.py","fetch_model.py","blitz_adapter.py","sources/blitz_manifest.json"]
    return dict(source={k:sha(HERE/k) for k in files},os=platform.system(),cpu=device,python=platform.python_version(),
                torch=torch.__version__,numpy=numpy.__version__,tokenizers=tokenizers.__version__,
                pyarrow=pyarrow.__version__,safetensors=safetensors.__version__,networkx=networkx.__version__,
                threads=torch.get_num_threads(),seed=SEED,run=os.getenv("GITHUB_RUN_ID"),
                attempt=os.getenv("GITHUB_RUN_ATTEMPT"),commit=os.getenv("GITHUB_SHA"))


def run(o,selection=None):
    start=monotonic()
    check_consistent(3)
    torch.manual_seed(SEED)
    fetch(o.weights)
    model=SetScorer(o.weights,o.threads)
    meta,panel,sources=read_panel(o.panel)
    settings=environment()
    local=json.loads(o.local.read_bytes()) if o.local else {}
    print("Environment",settings,flush=True)
    path=o.output/f"calls-{o.panel:02d}.jsonl.gz"
    report=o.output/f"check-{o.panel:02d}.json"
    path.parent.mkdir(exist_ok=True,parents=True)
    n=slots=0
    if selection is not None:
        require(sorted(set(selection))==selection and 0<=min(selection)<=max(selection)<len(panel),"Bad subset")
        panel=[panel[j] for j in selection]
    if o.limit:panel=panel[:o.limit]
    with path.open("xb") as buf,gzip.GzipFile(fileobj=buf,mode="wb",mtime=0,filename="") as f:
        for r,q,docs in texts(meta["domain"],panel,o.cache,sources,local):
            seqs,at=inputs(model,r,q,docs)
            if not n:settings["check"]=test_backend(model,seqs,at)
            result=run_calls(lambda ids:model.logits([seqs[i] for i in ids],at))
            slots+=sum(len(v) for v,z in result["trace"])
            row={"key":fingerprint(r),**result}
            f.write((json.dumps(row,separators=(",",":"),allow_nan=False)+"\n").encode())
            n+=1
            print("Done",n,"/",len(panel),"seconds",round(monotonic()-start,1),"checked positions",slots,flush=True)
    require(n==len(panel),"Missing rows")
    settings.update(panel=o.panel,fixture=meta["hash"],rows=n,complete=n==meta["rows"],sha256=sha(path),
                    slots=slots,elapsed=monotonic()-start)
    with report.open("x",encoding="utf8",newline="\n") as f:f.write(json.dumps(settings,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--panel",type=int,required=True,choices=range(20))
    p.add_argument("--local",type=Path)
    p.add_argument("--cache",type=Path,default=Path("data"))
    p.add_argument("--weights",type=Path,default=WEIGHTS)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--limit",type=int)
    p.add_argument("--output",type=Path,default=Path("output"))
    run(p.parse_args())
