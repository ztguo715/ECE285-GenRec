"""Final MDN runs with the validation-selected K=64 (grid {8,16,32,64}); same evaluation as mdn.py / mdn_extra.py."""
from mdn import *
from mdn_extra import nmi_check
def main():
    setup(); data=Data(); teacher=teacher_load(data)
    bank=torch.load(OUT/"bank.pt",weights_only=True); vec,valid=bank["vec"],bank["valid"]; sl=Shortlist(data,vec,valid)
    hist,y,_=data.sets["train"]
    with torch.no_grad(): h=torch.cat([teacher.encode(hist[j]) for j in chunks(len(y),4096)])
    keep=valid[y]; x=context(teacher,h[keep],data.codes[y[keep],0]).detach(); target=vec[y[keep]]
    VH,VY,_=data.sets["valid"]; TH,TY,_=data.sets["test"]
    beam=np.concatenate([teacher.beam(teacher.encode(TH[j])) for j in chunks(len(TY),256)]); res={}
    for n in (11,22,33):
        p=ROOT/f"ablation/mdn_K64_{n}.pt"
        if n==11 and p.exists():
            m=MDN(64).eval(); m.load_state_dict(torch.load(p,weights_only=True)); vb=0.26611328125
        else: m,vb=train(64,n,x,target,teacher,sl,VH,VY)
        r=dict(val=vb,ingroup=ingroup(teacher,data,vec,valid,m,TH,TY))
        r["nmi"],r["nmi_permuted"]=nmi_check(teacher,data,vec,valid,m,TH,TY)
        for k,M in ((8,300),(32,100),(32,300)):
            st,ag,rc,nd=[],[],[],[]
            for j in chunks(len(TY),128):
                hh=teacher.encode(TH[j]); L=sl(teacher,m,hh,k,M)
                sc=verify_scores(teacher,hh,L); top=np.stack([top_ten(i,v) for i,v in zip(L,sc)])
                a_,b_=rank_metrics(top,TY[j].numpy()); rc+=a_.tolist(); nd+=b_.tolist()
                for q,(ids,t) in enumerate(zip(L,TY[j].tolist())):
                    S=set(ids.tolist()); st.append(t in S); ag.append(sum(int(b) in S for b in beam[j][q])/10)
            r[f"k{k}_M{M}"]=dict(stage1=float(np.mean(st)),agree10=float(np.mean(ag)),recall10=float(np.mean(rc)),ndcg10=float(np.mean(nd)))
        res[n]=r; print(n,r,flush=True)
    save_json(ROOT/"ablation/mdn_k64.json",res)
if __name__=="__main__": main()
