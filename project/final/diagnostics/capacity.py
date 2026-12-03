"""Capacity-matched control: the vMF mixture network (two 192-unit layers) with K=1.
With one component the loss is kappa*(1-cos) and the item score is the cosine, i.e. cosine regression with the
mixture's architecture. Same training, validation selection and exhaustive scoring as mdn.py."""
from mdn import *
def main():
    setup(); data=Data(); teacher=teacher_load(data)
    bank=torch.load(OUT/"bank.pt",weights_only=True); vec,valid=bank["vec"],bank["valid"]; sl=Shortlist(data,vec,valid)
    hist,y,_=data.sets["train"]
    with torch.no_grad(): h=torch.cat([teacher.encode(hist[j]) for j in chunks(len(y),4096)])
    keep=valid[y]; x=context(teacher,h[keep],data.codes[y[keep],0]).detach(); target=vec[y[keep]]
    VH,VY,_=data.sets["valid"]; TH,TY,_=data.sets["test"]; res={}
    for n in (11,22,33):
        m,vb=train(1,n,x,target,teacher,sl,VH,VY)
        r=dict(val=vb, **{f"k8_M300_{k}":v for k,v in stage1(teacher,sl,m,TH,TY,8,300,True).items()},
               k32_M100=stage1(teacher,sl,m,TH,TY,32,100)["stage1"], ingroup=ingroup(teacher,data,vec,valid,m,TH,TY))
        res[n]=r; print(n,r,flush=True)
    agg={k:float(np.mean([res[n][k] for n in res])) for k in ("val","k8_M300_stage1","k8_M300_recall10","k8_M300_ndcg10","k32_M100")}
    agg["mrr"]=float(np.mean([res[n]["ingroup"]["mrr"] for n in res])); agg["top10"]=float(np.mean([res[n]["ingroup"]["top10"] for n in res]))
    res["mean"]=agg; print("mean",agg); save_json(ROOT/"ablation/capacity_k1.json",res)
main()
