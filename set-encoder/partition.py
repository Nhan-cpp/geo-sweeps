"""Deterministic partition of the remaining ordered public test cases."""
from collections import Counter
from pathlib import Path
import argparse,json
from types import SimpleNamespace


def plan(counts):
    """Panel 5 was already started, so do not retest it. No results or labels used."""
    if len(counts)!=20 or sum(counts)!=338 or counts[5]!=18:raise ValueError("Unexpected input panel counts")
    names=[p for p in range(20) if p!=5]
    allocation={p:(counts[p]+1)//2 for p in names}
    while sum(allocation.values())<219:
        k=min(names,key=lambda p:(allocation[p]/counts[p],p))
        allocation[k]+=1
    pairs=[]
    single=[]
    for p,n in allocation.items():
        m=counts[p]-n
        pairs.extend((p,[j,counts[p]-1-j]) for j in range(m))
        single.extend((p,[j]) for j in range(m,counts[p]-m))
    expected=Counter((p,i) for p in names for i in range(counts[p]))
    schedule={}
    for owner in range(11):
        n=19 if owner==0 else 20
        count=0 if owner==0 else 10+int(owner==10)
        pieces=pairs[:count]+single[:n-count]
        pairs=pairs[count:]
        single=single[n-count:]
        if len(pieces)!=n:raise ValueError("Unbalanced allocation")
        schedule[owner]=sorted(pieces,key=lambda x:(x[0],x[1][0]))
    if pairs or single or Counter((p,i) for rows in schedule.values() for p,seq in rows for i in seq)!=expected:
        raise ValueError("Coverage")
    return schedule


def run():
    import integration as base
    parser=argparse.ArgumentParser()
    parser.add_argument("--group",type=int,required=True,choices=range(11))
    parser.add_argument("--piece",type=int,required=True,choices=range(20))
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--local",type=Path)
    parser.add_argument("--weights",type=Path,default=base.WEIGHTS)
    parser.add_argument("--output",type=Path,default=Path("output"))
    o=parser.parse_args()
    layout=json.loads((base.HERE/"fixtures/panels.json").read_bytes())
    requested=plan([x["rows"] for x in layout["panels"]])[o.group]
    p,indices=requested[o.piece]
    args=SimpleNamespace(panel=p,weights=o.weights,local=o.local,cache=Path("data"),threads=o.threads,
                         limit=None,output=o.output)
    base.run(args,selection=indices)
    report=o.output/f"check-{p:02d}.json"
    meta=json.loads(report.read_bytes())
    base.require(meta["rows"]==len(indices),"Incomplete test group")
    meta.update(group=o.group,piece=o.piece,indices=indices,complete_piece=True,
                partition_source=base.sha(Path(__file__)))
    report.write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":run()
