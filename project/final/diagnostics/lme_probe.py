"""Within-true-group ranking with different multi-sample aggregators (max vs log-mean-exp)."""
import sys
from retrieval import *
@torch.no_grad()
def main(split):
    setup(); data=Data(); teacher=teacher_load(data)
    bank=torch.load(OUT/"bank.pt",weights_only=True); vec,valid=bank["vec"],bank["valid"]
    H,Y,_=data.sets[split]; keep=valid[Y]; H,Y=H[keep],Y[keep]
    a=data.codes[Y,0]; c=context(teacher,teacher.encode(H),a); v=vec[Y]
    groups={int(g):torch.where(valid&(data.codes[:,0]==g))[0] for g in a.unique()}
    def mrr_top10(u,tau):
        r=torch.empty(len(Y))
        for g,ids in groups.items():
            ix=torch.where(a==g)[0]
            sims=torch.einsum("nsd,md->nsm",u[ix],vec[ids])
            tgt=torch.einsum("nsd,nd->ns",u[ix],v[ix])
            if tau==0: s,t=sims.amax(1),tgt.amax(1)
            else: s,t=tau*torch.logsumexp(sims/tau,1),tau*torch.logsumexp(tgt/tau,1)
            r[ix]=1+(s>t[:,None]+1e-7).sum(1).float()
        return float((1/r).mean()),float((r<=10).float().mean())
    for n in (11,22,33):
        det=Projector("det").eval(); det.load_state_dict(torch.load(OUT/f"det_{n}.pt",weights_only=True)["state"])
        cv=Projector("cvae").eval(); cv.load_state_dict(torch.load(OUT/f"cvae_{n}.pt",weights_only=True)["state"])
        g=rng(77+n); row={"det":mrr_top10(det.predict(c,None,0),0)}
        for S in (4,8,16,32):
            u=cv.predict(c,torch.randn(len(Y),S,8,generator=g),0)
            for tau in (0,0.02,0.05,0.1,0.2,1.0):
                row[f"S{S}_tau{tau}"]=mrr_top10(u,tau)
        print(n,{k:(round(x,4),round(y,4)) for k,(x,y) in row.items()},flush=True)
main(sys.argv[1])
