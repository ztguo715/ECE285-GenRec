import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluate import OUT,ROOT,methods,tag,rank_metrics,save_json,sha,frozen_files

SEEDS=(11,22,33)
def paired(a,b):
    # Each row is a user, averaged over the same three projector seeds.
    d=a-b
    generator=np.random.default_rng(285273)
    draws=np.concatenate([d[generator.integers(len(d),size=(100,len(d)))].mean(1) for _ in range(30)])
    return [float(x) for x in [d.mean(),*np.quantile(draws,[.025,.975])]]

def main():
    manifest=json.loads((OUT/"frozen_inputs.json").read_text())
    assert all(sha(p)==manifest[str(p.relative_to(ROOT))] for p in frozen_files())
    z=np.load(OUT/"predictions.npz")
    panel=np.load(OUT/"panels.npz")
    y=z["target"]
    assert len(y)==4096 and len(set(z["user"]))==len(y) and np.array_equal(z["user"],panel["test"])
    timing=json.loads((OUT/"timing.json").read_text())
    stats=json.loads((OUT/"data_stats.json").read_text())
    table={}
    perseed=[]
    byuser={}
    for m,s,r in methods():
        k=tag(m,s)
        per=[]
        for n in SEEDS:
            prefix=f"{n}_{k}_"
            ids=z[prefix+"top10"]
            assert all(len(set(row[row>=0]))==(row>=0).sum() for row in ids)
            r10,ndcg=rank_metrics(ids,y)
            hit=z[prefix+"stage1"]
            raw=z[prefix+"raw"]
            union=z[prefix+"union"]
            size=z[prefix+"size"]
            assert np.all(size==np.minimum(union,300)) and np.all(union<=raw)
            assert np.all(~r10|hit) and np.all(~hit|(z["bankok"] & z["gateok"]))
            metrics=dict(recall300=hit.mean(),recall10=r10.mean(),ndcg10=ndcg.mean(),size=size.mean(),
                         raw=raw.mean(),union=union.mean(),dup=(1-union/raw).mean())
            perseed.append(dict(method=k,seed=n,**metrics))
            per.append(metrics)
            byuser.setdefault(k,[]).append(np.array([hit,r10,ndcg]))
        table[k]={key:float(np.mean([a[key] for a in per])) for key in per[0]}
        table[k]["recall300_seed_sd"]=float(np.std([a["recall300"] for a in per],ddof=1))
        byuser[k]=np.array(byuser[k])
    for k in ("popularity","beam"):
        r,n=rank_metrics(z[k],y)
        table[k]=dict(recall10=r.mean(),ndcg10=n.mean())
    for k,t in timing["times_ms"].items():
        key="beam" if k=="beam_S1" else k
        ms=np.array(t)
        assert len(ms)==48 and (ms>0).all()
        table[key].update(median_ms=np.median(ms),p95_ms=np.quantile(ms,.95),qps=8000/ms.mean())
    comparisons={}
    for a,b in [("cvae_S4","det_S1"),("cvae_S4","noise_S4"),("noise_S4","det_S1"),
                ("cvae_S4","wide_S1"),("cvae_S8","cvae_S1")]:
        u,v=byuser[a],byuser[b]
        compared={name:paired(u[:,i].mean(0),v[:,i].mean(0)) for i,name in enumerate(("recall300","recall10","ndcg10"))}
        compared["gained_users_per_seed"]=((u[:,0]>v[:,0]).sum(1)).tolist()
        compared["lost_users_per_seed"]=((u[:,0]<v[:,0]).sum(1)).tolist()
        comparisons[a+" minus "+b]=compared
    diag=dict(test=len(y),bank=int(z["bankok"].sum()),gate=int(z["gateok"].sum()),
              both=int((z["bankok"]&z["gateok"]).sum()))
    save_json(OUT/"summary.json",dict(data=stats,diagnostics=diag,metrics=table,paired=comparisons))
    with (OUT/"metrics_by_seed.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=perseed[0].keys());w.writeheader();w.writerows(perseed)
    fig,ax=plt.subplots(1,2,figsize=(9,3.9),layout="constrained")
    for m,name,color in [("noise","Gaussian","#b45f06"),("cvae","CVAE","#25639c")]:
        data=[table[tag(m,s)] for s in (1,4,8)]
        ax[0].errorbar([1,4,8],[100*x["recall300"] for x in data],yerr=[100*x["recall300_seed_sd"] for x in data],
                       marker="o",capsize=3,color=color,label=name)
        ax[1].plot([x["median_ms"] for x in data],[100*x["ndcg10"] for x in data],"o-",color=color,label=name)
    for k,name,marker,color in [("det_S1","Deterministic","s","#3d775c"),("wide_S1","Wider deterministic","D","#854b77")]:
        d=table[k]
        ax[0].axhline(100*d["recall300"],linestyle="--" if k=="det_S1" else ":",color=color,label=name)
        ax[1].scatter(d["median_ms"],100*d["ndcg10"],marker=marker,color=color,label=name)
    ax[1].scatter(table["beam"]["median_ms"],100*table["beam"]["ndcg10"],marker="*",s=90,color="#333333",label="Direct beam")
    ax[0].set(xlabel="Directions per group",ylabel="Stage-1 Recall@300 (%)",xticks=[1,4,8])
    ax[1].set(xlabel="Median batch latency (ms, 8 queries)",ylabel="Final NDCG@10 (%)")
    for a in ax:
        a.legend(fontsize=8);a.grid(alpha=.18)
    fig.savefig(OUT/"instruments_results.png",dpi=210)
    print(json.dumps(dict(diag=diag,table=table,paired=comparisons["cvae_S4 minus det_S1"]),indent=2))
if __name__=="__main__": main()
