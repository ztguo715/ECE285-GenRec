"""Final Recall@10/NDCG@10 after frozen-teacher reranking for d2 enumeration and the two-step prior (k=8, M=300)."""
from retrieval import *
from diag import gate_k
from d2_diag import D2Proj, ctx
from evaluate import verify_scores, top_ten
@torch.no_grad()
def lists_for(teacher,data,valid,vec,proj,h,k,m,lam):
    codes=data.codes; root=data.children[0]; lp,A=gate_k(teacher,h,k); out=[]
    for q in range(len(h)):
        I,S=[],[]
        for g in range(k):
            a=int(A[q,g]); ids=torch.where(valid&(codes[:,0]==a))[0]
            if not len(ids): continue
            h2=teacher.advance(h[q:q+1],torch.tensor([a]),0)
            lp2=teacher.logits(h2,torch.tensor([root[a]]),1).log_softmax(-1)[0]
            d2=codes[ids,1]; s=lp[q,g]+lp2[d2]
            if lam: s=s+lam*(proj(ctx(teacher,h[q].expand(len(ids),-1),torch.full((len(ids),),a),d2))*vec[ids]).sum(-1)
            I.append(ids); S.append(s)
        ids=torch.cat(I).numpy(); s=torch.cat(S).numpy(); out.append(ids[np.lexsort((ids,-s))[:m]])
    return out
def main():
    setup(); data=Data(); teacher=teacher_load(data)
    bank=torch.load(OUT/"bank.pt",weights_only=True); vec,valid=bank["vec"],bank["valid"]
    H,Y,_=data.sets["test"]; res={}
    cfgs=[("two_step_prior",None,0)]+[(f"d2_enum_{n}",n,4.0) for n in (11,22,33)]
    for name,n,lam in cfgs:
        proj=None
        if n: proj=D2Proj().eval(); proj.load_state_dict(torch.load(ROOT/f"ablation/d2proj_{n}.pt",weights_only=True))
        s1,r10,nd=[],[],[]
        for j in chunks(len(Y),64):
            h=teacher.encode(H[j]); L=lists_for(teacher,data,valid,vec,proj,h,8,300,lam)
            sc=verify_scores(teacher,h,L); top=np.stack([top_ten(i,s) for i,s in zip(L,sc)])
            hit,ndcg=rank_metrics(top,Y[j].numpy()); r10+=hit.tolist(); nd+=ndcg.tolist()
            s1+=[int(t) in i for t,i in zip(Y[j],L)]
        res[name]=dict(stage1=float(np.mean(s1)),recall10=float(np.mean(r10)),ndcg10=float(np.mean(nd)))
        print(name,res[name],flush=True)
    save_json(ROOT/"ablation/d2_final.json",res)
main()
