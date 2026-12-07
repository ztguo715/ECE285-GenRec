from common import *

def teacher_load(data):
    teacher=Teacher(data)
    teacher.load_state_dict(torch.load(OUT/"teacher.pt",weights_only=True)["state"])
    return teacher.eval().requires_grad_(False)

@torch.no_grad()
def build_bank(teacher,data):
    hist,y,_=data.sets["train"]
    hs=[]
    sums=torch.zeros(data.n,D)
    counts=torch.bincount(y,minlength=data.n)
    for j in chunks(len(y),512):
        h=teacher.encode(hist[j])
        hs.append(h)
        code=data.codes[y[j]]
        h=teacher.advance(h,code[:,0],0)
        h=teacher.advance(h,code[:,1],1)
        sums.index_add_(0,y[j],h)
    means=sums/counts.clamp_min(1)[:,None]
    a=data.codes[:,0]
    for group in a.unique():
        ix=(a==group)&(counts>0)
        if ix.any(): means[ix]-=means[ix].mean(0)
    valid=(counts>0)&(means.norm(dim=-1)>1e-7)
    return torch.cat(hs),F.normalize(means),valid,counts

class Projector(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        if mode=="det":
            self.reg=nn.Sequential(nn.Linear(2*D,128),nn.ReLU(),nn.Linear(128,D))
        else:
            self.prior=nn.Sequential(nn.Linear(2*D,96),nn.ReLU(),nn.Linear(96,16))
            self.post=nn.Sequential(nn.Linear(3*D,96),nn.ReLU(),nn.Linear(96,16))
            self.dec=nn.Sequential(nn.Linear(2*D+8,128),nn.ReLU(),nn.Linear(128,D))
    def gaussian(self,net,x):
        m,lv=net(x).chunk(2,-1)
        return m,lv.clamp(-8,5)
    def loss(self,x,v,beta):
        if self.mode=="det":
            return 1-(F.normalize(self.reg(x))*v).sum(-1).mean()
        m,lv=self.gaussian(self.post,torch.cat((x,v),-1))
        pm,plv=self.gaussian(self.prior,x)
        z=m+torch.randn_like(m)*(lv*.5).exp()
        u=F.normalize(self.dec(torch.cat((x,z),-1)))
        kl=.5*(plv-lv+(lv.exp()+(m-pm).square())*(-plv).exp()-1).sum(-1)
        return (20*(1-(u*v).sum(-1))+beta*kl).mean()
    def predict(self,x,eps,scale):
        if self.mode=="det":
            u=F.normalize(self.reg(x),dim=-1).unsqueeze(-2)
            return u if eps is None else F.normalize(u+scale*eps,dim=-1)
        m,lv=self.gaussian(self.prior,x)
        z=m.unsqueeze(-2)+(.5*lv).exp().unsqueeze(-2)*eps
        c=x.unsqueeze(-2).expand(*z.shape[:-1],x.shape[-1])
        return F.normalize(self.dec(torch.cat((c,z),-1)),dim=-1)

def context(teacher,h,a):
    return torch.cat([h,teacher.prefix_emb[0](a)],-1)

class Search:
    def __init__(self,data,vec,valid):
        self.items={}
        self.vec={}
        self.valid=valid.numpy()
        for a in data.codes[:,0].unique().tolist():
            ids=torch.where(valid & (data.codes[:,0]==a))[0]
            self.items[a]=ids.numpy()
            self.vec[a]=vec[ids].numpy()
    def run(self,groups,logp,directions,r):
        # Matrices within a group fit in memory. Stable sorting uses ascending item ID for ties.
        n=len(groups)
        parts=[[] for _ in range(n)]
        raw=np.zeros(n,dtype=np.int32)
        union=np.zeros(n,dtype=np.int32)
        for a in np.unique(groups):
            ids=self.items[a]
            if not len(ids): continue
            row,col=np.where(groups==a)
            sims=directions[row,col] @ self.vec[a].T
            m=min(r,len(ids))
            selected=np.argsort(-sims,axis=-1,kind="stable")[:,:,:m]
            mask=np.zeros((len(row),len(ids)),bool)
            np.put_along_axis(mask,selected.reshape(len(row),-1),True,axis=1)
            best=sims.max(axis=1)*4+logp[row,col,None]
            for k,i in enumerate(row):
                keep=mask[k]
                parts[i].append((ids[keep],best[k,keep]))
                raw[i]+=m*directions.shape[2]
                union[i]+=keep.sum()
        lists=[]
        for pieces in parts:
            if not pieces:
                lists.append(np.empty(0,np.int64))
                continue
            ids=np.concatenate([x[0] for x in pieces])
            s=np.concatenate([x[1] for x in pieces])
            lists.append(ids[np.lexsort((ids,-s))[:300]])
        return lists,raw,union

@torch.no_grad()
def gate(teacher,h):
    probs=teacher.logits(h,0,0).log_softmax(-1)
    return probs.topk(8,-1)

@torch.no_grad()
def retrieve(teacher,search,proj,h,lp,groups,s,r,scale,generator):
    c=context(teacher,h[:,None,:].expand(-1,8,-1),groups)
    dims=8 if proj.mode=="cvae" else D
    eps=None if proj.mode=="det" and scale==0 and s==1 else torch.randn((*c.shape[:-1],s,dims),generator=generator)
    u=proj.predict(c,eps,scale)
    return search.run(groups.numpy(),lp.numpy(),u.numpy(),r)

def rng(n): return torch.Generator().manual_seed(n)

@torch.no_grad()
def validation(teacher,search,proj,h,y,s,scale):
    gen=rng(429)
    hits=[]
    for j in chunks(len(y),96):
        lp,a=gate(teacher,h[j])
        lists,_,_=retrieve(teacher,search,proj,h[j],lp,a,s,64,scale,gen)
        hits.extend(int(t) in ids for t,ids in zip(y[j],lists))
    return float(np.mean(hits))
