"""MDN follow-ups: (a) chance-level NMI by permuting component assignments within each group;
(b) validation K=64 (extends the K grid, seed 11); (c) final metrics + beam agreement for K=32 at k=32."""
from mdn import *
from common import rank_metrics
@torch.no_grad()
def nmi_check(teacher,data,vec,valid,model,H,Y,perms=20):
    keep=valid[Y]; H,Y=H[keep],Y[keep]; a=data.codes[Y,0]; d2=data.codes[Y,1]
    x=context(teacher,teacher.encode(H),a); v=vec[Y]; mu,lpi=model(x)
    resp=(lpi+KAPPA*(mu*v[:,None]).sum(-1)).argmax(-1).numpy()
    def H_(z): _,c=np.unique(z,return_counts=True); f=c/c.sum(); return -(f*np.log(f)).sum()
    def nmi(p,q):
        hp,hq=H_(p),H_(q); return 0.0 if hp==0 or hq==0 else (hp+hq-H_(p.astype(np.int64)*100000+q))/np.sqrt(hp*hq)
    groups=[torch.where(a==g)[0].numpy() for g in a.unique().tolist()]; groups=[ix for ix in groups if len(ix)>1]
    w=np.array([len(ix) for ix in groups]); d=d2.numpy(); g=np.random.default_rng(0)
    real=np.average([nmi(resp[ix],d[ix]) for ix in groups],weights=w)
    perm=np.mean([np.average([nmi(g.permutation(resp[ix]),d[ix]) for ix in groups],weights=w) for _ in range(perms)])
    # also: fraction of targets whose component is shared with no other d2 in the group's test targets is not needed
    return float(real),float(perm)
def main():
    setup(); data=Data(); teacher=teacher_load(data)
    bank=torch.load(OUT/"bank.pt",weights_only=True); vec,valid=bank["vec"],bank["valid"]; sl=Shortlist(data,vec,valid)
    TH,TY,_=data.sets["test"]; VH,VY,_=data.sets["valid"]; out={}
    beam=np.concatenate([teacher.beam(teacher.encode(TH[j])) for j in chunks(len(TY),256)])
    for n in (11,22,33):
        m=MDN(32).eval(); m.load_state_dict(torch.load(ROOT/f"ablation/mdn_K32_{n}.pt",weights_only=True))
        real,perm=nmi_check(teacher,data,vec,valid,m,TH,TY)
        r=dict(nmi=real,nmi_permuted=perm)
        for k,M in ((32,100),(32,300)):
            st,ag,rc,nd=[],[],[],[]
            for j in chunks(len(TY),128):
                h=teacher.encode(TH[j]); L=sl(teacher,m,h,k,M)
                sc=verify_scores(teacher,h,L); top=np.stack([top_ten(i,v) for i,v in zip(L,sc)])
                a_,b_=rank_metrics(top,TY[j].numpy()); rc+=a_.tolist(); nd+=b_.tolist()
                for q,(ids,t) in enumerate(zip(L,TY[j].tolist())):
                    S=set(ids.tolist()); st.append(t in S); ag.append(sum(int(b) in S for b in beam[j][q])/10)
            r[f"k{k}_M{M}"]=dict(stage1=float(np.mean(st)),agree10=float(np.mean(ag)),recall10=float(np.mean(rc)),ndcg10=float(np.mean(nd)))
        out[n]=r; print(n,r,flush=True)
    # (b) extend K grid on validation
    hist,y,_=data.sets["train"]
    with torch.no_grad(): h=torch.cat([teacher.encode(hist[j]) for j in chunks(len(y),4096)])
    keep=valid[y]; x=context(teacher,h[keep],data.codes[y[keep],0]).detach(); target=vec[y[keep]]
    _,v64=train(64,11,x,target,teacher,sl,VH,VY); out["val_K64"]=v64; print("val K64",v64,flush=True)
    save_json(ROOT/"ablation/mdn_extra.json",out)
if __name__=="__main__": main()
