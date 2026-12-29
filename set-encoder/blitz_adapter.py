"""Adapter for ContextualAI/BlitzRank. Schedules are produced by the pinned upstream code."""
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
from urllib.request import urlopen
import argparse,json,os,random,sys,time
from dataclasses import asdict

MANIFEST=Path(__file__).resolve().parent/"sources"/"blitz_manifest.json"
DEFAULT=Path(__file__).resolve().parent/"graph"
REV="076018cf6153608203029e29562c36f50273b348"
SEED=20261229


def require(ok,reason):
    if not ok:raise ValueError(reason)


def fetch(folder=DEFAULT):
    target=Path(folder)/"official_bt"
    meta=json.loads(MANIFEST.read_bytes())
    require(meta["repo"]=="ContextualAI/BlitzRank" and meta["commit"]==REV,"Upstream changed")
    names={"tournament_graph.py","tournament_graph_sort.py","compare_oracle.py","types.py","LICENSE"}
    require({Path(k).name for k in meta["files"]}==names and len(meta["files"])==5,"Unknown modules")
    target.mkdir(exist_ok=True,parents=True)
    for src,expected in meta["files"].items():
        name=Path(src).name
        require(src==("LICENSE" if name=="LICENSE" else "blitzrank/engine/algorithms/tournament_graph/"+name),"Invalid source")
        p=target/name
        if not p.exists():
            url=f"https://raw.githubusercontent.com/ContextualAI/BlitzRank/{REV}/{src}"
            for j in range(3):
                try:
                    with urlopen(url,timeout=35) as res:b=res.read(400000)
                    require(sha256(b).hexdigest()==expected,"Unexpected source hash")
                    with p.open("xb") as f:f.write(b)
                    break
                except OSError:
                    if j==2:raise
                    time.sleep(2**j)
        require(sha256(p.read_bytes()).hexdigest()==expected,"Upstream module changed")
    i=target/"__init__.py"
    if not i.exists():i.touch(exist_ok=False)
    require(i.read_bytes()==b"","Unexpected package initialization")
    require({p.name for p in target.iterdir()}<=names|{"__init__.py","__pycache__"},"Unexpected package files")
    return target


@lru_cache(maxsize=1)
def setup(folder=DEFAULT):
    require(os.getenv("PYTHONHASHSEED")==str(SEED),"Start Python with PYTHONHASHSEED=20261229")
    import networkx
    require(networkx.__version__=="3.6","Use networkx==3.6")
    root=fetch(folder)
    sys.path.insert(0,str(root.parent))
    try:
        from official_bt import compare_oracle,tournament_graph_sort
        from official_bt.types import TournamentGraphSortConfig
    finally:sys.path.pop(0)
    require(all(Path(m.__file__).resolve().parent==root.resolve() for m in (compare_oracle,tournament_graph_sort)),"Unexpected adapter")
    config=TournamentGraphSortConfig()
    require(config.sort_strategy.name=="ASCENDING_OUT_REACH" and not config.enforce_tournament and
            config.max_num_rounds==50 and config.on_round_complete is None,"Non-default strategy")
    return compare_oracle,tournament_graph_sort.tournament_graph_sort


def schedule(rank,folder=DEFAULT):
    interface,run=setup(folder)
    ids=[interface.Item(str(i)) for i in range(60)]
    record=[]
    class Callback(interface.CompareOracle):
        async def _compare_k_async(self,items):
            group=[int(o.id) for o in items]
            require(len(group)==len(set(group)) and 1<=len(group)<=20,"Call width")
            perm=list(rank(list(group)))
            require(sorted(group)==sorted(perm),"Expected a permutation")
            record.append(group)
            return interface.OracleResult(edges=interface.make_edges_from_linear_order([ids[i] for i in perm]))
    oracle=Callback(20)
    z=run(ids,oracle,10)
    ordered=[int(t.id) for t in z.results[:10]]
    require(len(ordered)==len(set(ordered))==10 and set(ordered)<=set(range(60)),"Malformed top ten")
    require(len(record)==z.num_oracle_calls==oracle.get_num_calls() and z.num_rounds<=50,"Call count")
    return dict(order=ordered,groups=record,rounds=z.num_rounds,calls=z.num_oracle_calls,
                items=sum(map(len,record)),scc=asdict(z.get_scc_stats()))


def check_consistent(n=100,folder=DEFAULT):
    rng=random.Random(SEED)
    base=list(range(60))
    peak=0
    for i in range(n):
        order=list(base)
        if i==1:order.reverse()
        elif i>1:rng.shuffle(order)
        rank=lambda group:sorted(group,key=order.index)
        sample=schedule(rank,folder)
        require(sample["order"]==order[:10] and sample["scc"]["max_scc_size"]==1,"Incorrect noiseless result")
        require(sample==schedule(rank,folder),"Unstable replay")
        peak=max(peak,sample["items"])
    print("Verified",n,"consistent orders twice. Maximum slots in this sample",peak,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--cache",type=Path,default=DEFAULT)
    ap.add_argument("--n",type=int,default=100)
    args=ap.parse_args()
    check_consistent(args.n,args.cache)
