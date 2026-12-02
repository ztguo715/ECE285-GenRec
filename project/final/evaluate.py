import platform
from time import perf_counter
from retrieval import *

def methods():
    return [("det",1,64),("wide",1,256)]+[(m,s,64) for m in ("noise","cvae") for s in (1,4,8)]

def tag(method,s): return f"{method}_S{s}"

@torch.no_grad()
def verify_scores(teacher,h,candidates):
    # Position probabilities depend only on history and the preceding SID prefix.
    # Evaluate each distinct branching prefix once per history. Unary nodes contribute log(1).
    data=teacher.data
    lengths=np.array([len(x) for x in candidates])
    if not lengths.sum(): return [np.empty(0) for _ in candidates]
    items=np.concatenate(candidates)
    rows=np.repeat(np.arange(len(h)),lengths)
    codes=data.codes.numpy()[items]
    nodes=data.paths.numpy()[items]
    if not hasattr(data,"degree"):
        data.degree=np.array([len(x) for x in data.children])
    scores=np.zeros(len(items),np.float32)
    for p in range(4):
        ix=np.flatnonzero(data.degree[nodes[:,p]]>1)
        keys=rows[ix]*len(data.children)+nodes[ix,p]
        _,first,inv=np.unique(keys,return_index=True,return_inverse=True)
        representatives=ix[first]
        for j in chunks(len(first),512):
            rep=representatives[j]
            state=h[rows[rep]]
            for prev in range(p):
                state=teacher.advance(state,torch.from_numpy(codes[rep,prev]),prev)
            lp=teacher.logits(state,nodes[rep,p],p).log_softmax(-1).numpy()
            sub=np.flatnonzero((inv>=j.start)&(inv<j.stop))
            scores[ix[sub]]+=lp[inv[sub]-j.start,codes[ix[sub],p]]
    return np.split(scores,np.cumsum(lengths)[:-1])

def top_ten(ids,scores):
    top=ids[np.lexsort((ids,-scores))[:10]]
    return np.pad(top,(0,10-len(top)),constant_values=-1)

def bundle():
    data=Data()
    teacher=teacher_load(data)
    bank=torch.load(OUT/"bank.pt",weights_only=True)
    search=Search(data,bank["vec"],bank["valid"])
    history=json.loads((OUT/"projection_history.json").read_text())
    models={}
    for n in (11,22,33):
        for m in ("det","cvae"):
            proj=Projector(m).eval()
            proj.load_state_dict(torch.load(OUT/f"{m}_{n}.pt",weights_only=True)["state"])
            models[n,m]=proj
    return data,teacher,search,models,history

def get_candidates(method,s,r,n,teacher,search,models,history,h,lp,a,g):
    model=models[n,"cvae" if method=="cvae" else "det"]
    scale=history[f"det_{n}"]["noise"][str(s)]["scale"] if method=="noise" else 0
    return retrieve(teacher,search,model,h,lp,a,s,r,scale,g)

def frozen_files():
    return [ARCHIVE,OUT/"panels.npz",OUT/"teacher.pt",OUT/"bank.pt",OUT/"projection_history.json"] + [
        OUT/f"{m}_{n}.pt" for n in (11,22,33) for m in ("det","cvae")]

@torch.no_grad()
def evaluation():
    setup()
    data,teacher,search,models,history=bundle()
    hist,y,users=data.sets["test"]
    np.savez(OUT/"panels.npz",valid=data.sets["valid"][2].numpy(),test=users.numpy())
    save_json(OUT/"frozen_inputs.json",{str(p.relative_to(ROOT)):sha(p) for p in frozen_files()})
    yy=y.numpy()
    bankok=search.valid[yy]
    keys=[(n,m,s,r) for n in (11,22,33) for m,s,r in methods()]
    gens={k:rng(7091+k[0]) for k in keys}
    records={k:dict(stage1=[],top10=[],raw=[],union=[],size=[]) for k in keys}
    beam=[]
    gateok=[]
    for j in chunks(len(y),32):
        h=teacher.encode(hist[j])
        lp,a=gate(teacher,h)
        gateok.extend((a==data.codes[y[j],0,None]).any(1).tolist())
        beam.extend(teacher.beam(h))
        lists={}
        for k in keys:
            n,m,s,r=k
            ids,raw,union=get_candidates(m,s,r,n,teacher,search,models,history,h,lp,a,gens[k])
            lists[k]=ids
            rec=records[k]
            rec["raw"].extend(raw)
            rec["union"].extend(union)
            rec["size"].extend(map(len,ids))
            rec["stage1"].extend(t in candidates for t,candidates in zip(yy[j],ids))
        # Reuse identical verifier scores across methods for accuracy only. Timing runs each pipeline separately.
        pool=[np.unique(np.concatenate(x)) for x in zip(*lists.values())]
        scores=verify_scores(teacher,h,pool)
        if j.start==0:
            for q in (0,1,2):
                some=pool[q][:23]
                st=h[q:q+1].expand(len(some),-1)
                total=torch.zeros(len(some))
                for pos in range(4):
                    tok=data.codes[some,pos]
                    total+=teacher.logits(st,data.paths[some,pos],pos).log_softmax(-1).gather(1,tok[:,None]).flatten()
                    if pos<3: st=teacher.advance(st,tok,pos)
                np.testing.assert_allclose(total.numpy(),scores[q][:len(some)],atol=3e-5)
        for k in keys:
            records[k]["top10"].extend(top_ten(ids,v[np.searchsorted(i,ids)]) for ids,i,v in zip(lists[k],pool,scores))
    popularity=np.lexsort((np.arange(data.n),-data.pop))[:10]
    arr=dict(user=users.numpy(),target=yy,bankok=bankok,gateok=np.array(gateok),
             beam=np.array(beam),popularity=np.tile(popularity,(len(y),1)))
    for (n,m,s,r),rec in records.items():
        for field,v in rec.items(): arr[f"{n}_{tag(m,s)}_{field}"]=np.asarray(v)
    np.savez_compressed(OUT/"predictions.npz",**arr)
    print("accuracy pass complete",len(y),flush=True)

@torch.no_grad()
def timing():
    setup()
    data,teacher,search,models,history=bundle()
    hists=data.sets["test"][0]
    # Fixed query subset; randomized interleaving within each round; preparation excluded.
    prng=np.random.default_rng(842)
    subset=prng.choice(len(hists),192,replace=False)
    batches=list(np.array_split(subset,24))
    cases=[("beam",1,20)]+methods()
    gen=rng(820)
    def run(case,ix):
        m,s,r=case
        h=teacher.encode(hists[ix])
        if m=="beam": return teacher.beam(h)
        lp,a=gate(teacher,h)
        ids,_,_=get_candidates(m,s,r,11,teacher,search,models,history,h,lp,a,gen)
        scores=verify_scores(teacher,h,ids)
        return [top_ten(i,v) for i,v in zip(ids,scores)]
    for case in cases:
        for ix in batches[:2]: run(case,ix)
    times={tag(m,s):[] for m,s,_ in cases}
    for repeat in range(2):
        for ix in batches:
            for idx in prng.permutation(len(cases)):
                case=cases[idx]
                t=perf_counter()
                run(case,ix)
                times[tag(*case[:2])].append((perf_counter()-t)*1000)
    save_json(OUT/"timing.json",dict(cpu=platform.processor(),platform=platform.platform(),torch=str(torch.__version__),
              threads=torch.get_num_threads(),batch=8,seed=11,query_indices=subset.tolist(),rounds=2,times_ms=times))

if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--timing"]: timing()
    else: evaluation()
