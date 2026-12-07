from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import hashlib
import json
import os
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent


def configured_path(variable, default):
    """Resolve an optional path override without changing report defaults."""
    value = os.environ.get(variable)
    return (Path(value).expanduser() if value else default).resolve()


OUT = configured_path("GLP_OUTPUT_DIR", ROOT / "results")
ABL = configured_path("GLP_ABLATION_DIR", ROOT / "ablation")
ARCHIVE = configured_path("GLP_DATA_ARCHIVE", ROOT / "data/Instruments.zip")
D = 48
V = 256
L = 16
BOS = 256

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")

def seed(n):
    torch.manual_seed(n)
    np.random.seed(n)
    random.seed(n)

def setup():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    ABL.mkdir(parents=True, exist_ok=True)


def artifact_key(path):
    """Return stable manifest keys for both default and overridden paths."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)

class Data:
    def __init__(self):
        assert sha(ARCHIVE) == "96aad0cf1496a8ffef31bf1ca3a0d1033ca49473dff46b2c2dc27763224f9453"
        with ZipFile(ARCHIVE) as z:
            def read(name):
                return json.load(z.open(f"Instruments/Instruments.{name}.json"))
            inter, index = read("inter"), read("index")
        self.n = len(index)
        assert set(map(int,index)) == set(range(self.n))
        self.codes = torch.tensor([[int(tok[3:-1]) for tok in index[str(i)]] for i in range(self.n)])
        assert self.codes.shape == (self.n,4) and self.codes.min() >= 0 and self.codes.max() < V
        assert all([t[:3] for t in row] == ["<a_","<b_","<c_","<d_"] for row in index.values())
        self.children = [{}]
        self.leaves = {}
        paths = []
        for item, code in enumerate(self.codes.tolist()):
            node = 0
            path = []
            for tok in code:
                path.append(node)
                if tok not in self.children[node]:
                    self.children[node][tok] = len(self.children)
                    self.children.append({})
                node = self.children[node][tok]
            self.leaves.setdefault(node, []).append(item)
            paths.append(path)
        self.paths = torch.tensor(paths)
        nxt = np.full((len(self.children),V),-1,np.int32)
        for i, children in enumerate(self.children):
            for t,j in children.items():
                nxt[i,t] = j
        self.nxt = torch.from_numpy(nxt)
        users = sorted(map(int,inter))
        panels = {name:set(np.random.default_rng(s).choice(users,k,replace=False).tolist())
                  for name,s,k in [("valid",130,2048),("test",131,4096)]}
        rows = {name:[] for name in ["train","valid","test"]}
        self.events = 0
        self.pop = np.zeros(self.n,np.int64)
        self.train_events = 0
        for user in users:
            seq = inter[str(user)]
            assert len(seq)>=4 and all(0<=i<self.n for i in seq)
            self.events += len(seq)
            self.train_events += len(seq)-2
            np.add.at(self.pop,seq[:-2],1)
            for t in range(1,len(seq)):
                split = "test" if t==len(seq)-1 else "valid" if t==len(seq)-2 else "train"
                if split!="train" and user not in panels[split]:
                    continue
                h = seq[max(0,t-L):t]
                rows[split].append(([self.n]*(L-len(h))+h,seq[t],user))
        self.users = len(users)
        self.sets = {}
        for split, samples in rows.items():
            hist,y,u = zip(*samples)
            self.sets[split] = tuple(torch.tensor(x) for x in (hist,y,u))
        target = self.sets["train"][1]
        counts = torch.zeros(self.nxt.shape,dtype=torch.float)
        for p in range(4):
            counts.index_put_((self.paths[target,p],self.codes[target,p]),torch.ones(len(target)),accumulate=True)
        self.bias = (counts+0.2).log().masked_fill(self.nxt<0,-1e9)
        del rows
    def stats(self):
        return dict(users=self.users,items=self.n,events=self.events,training_events=self.train_events,
                    unique_codes=len(self.leaves),colliding_items=sum(len(x) for x in self.leaves.values() if len(x)>1),
                    split_examples={k:len(v[1]) for k,v in self.sets.items()})

class Teacher(nn.Module):
    def __init__(self,data):
        super().__init__()
        self.hist_emb = nn.Embedding(data.n+1,D,padding_idx=data.n)
        self.encode_net = nn.Sequential(nn.Linear(2*D,D),nn.LayerNorm(D),nn.Tanh())
        self.prefix_emb = nn.ModuleList(nn.Embedding(V,D) for _ in range(3))
        self.cells = nn.ModuleList(nn.GRUCell(D,D) for _ in range(3))
        self.heads = nn.ModuleList(nn.Linear(D,V,bias=False) for _ in range(4))
        for head in self.heads: nn.init.normal_(head.weight,std=.015)
        self.data = data

    def encode(self,hist):
        e = self.hist_emb(hist)
        w = (.88**torch.arange(L-1,-1,-1)) * (hist!=self.data.n)
        summary = (e*w[:,:,None]).sum(1)/w.sum(1,keepdim=True)
        return self.encode_net(torch.cat([summary,e[:,-1]],-1))

    def advance(self,h,tok,pos):
        return self.cells[pos](self.prefix_emb[pos](tok),h)

    def logits(self,h,node,pos):
        return self.heads[pos](h)+self.data.bias[node]

    def loss(self,hist,y):
        h = self.encode(hist)
        losses = []
        for pos in range(4):
            tok = self.data.codes[y,pos]
            losses.append(F.cross_entropy(self.logits(h,self.data.paths[y,pos],pos),tok))
            if pos<3:
                h = self.advance(h,tok,pos)
        return torch.stack(losses).sum()

    def beam(self,h,width=20):
        b=len(h)
        node=torch.zeros((b,1),dtype=torch.long)
        score=torch.zeros((b,1))
        state=h[:,None,:]
        for pos in range(4):
            lp=self.logits(state,node,pos).log_softmax(-1)
            values=(score[:,:,None]+lp).flatten(1)
            score, choice=values.topk(width,dim=1)
            parent, tok = choice//V, choice%V
            node=self.data.nxt[node.gather(1,parent),tok].long()
            assert (node>=0).all()
            if pos<3:
                st=state.gather(1,parent[:,:,None].expand(-1,-1,D))
                state=self.advance(st.reshape(-1,D),tok.flatten(),pos).reshape(b,width,D)
        ranks=[]
        for nodes,scores in zip(node.tolist(),score.tolist()):
            pairs=[(-s,i) for n,s in zip(nodes,scores) for i in self.data.leaves[n]]
            ranks.append([i for _,i in sorted(pairs)[:10]])
        return np.array(ranks)

def rank_metrics(ranked,y):
    hit=(ranked==np.asarray(y)[:,None])
    return hit.any(1), (hit/np.log2(np.arange(ranked.shape[1])+2.)).sum(1)

def chunks(n,b):
    for i in range(0,n,b):
        yield slice(i,min(i+b,n))
