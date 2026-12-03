"""Discrete-latent generative projector: a von Mises–Fisher mixture density network (the proposal's fallback).

p(v | c) = sum_k pi_k(c) vMF(v; mu_k(c), kappa), kappa = 20 (same as the CVAE). A categorical latent with K
components, trained by exact marginal likelihood (no posterior collapse, no sampling). Item score inside a gated group:
    log p(a|U) + lam * (1/kappa) * log sum_k pi_k exp(kappa * cos(mu_k, v_i))     [model density; K=1 -> deterministic]
Every indexed item of each admitted group is scored (as d2 enumeration does); a deterministic projector scored the same
way is reported as the matched reference. K selected on validation Stage-1 Recall@300 (k=8). 3 seeds.
Also: whether components align with d2 (NMI between argmax responsibility and the target's d2, in-group).
"""
import sys, time
from retrieval import *
from evaluate import verify_scores, top_ten

KAPPA = 20.0

class MDN(nn.Module):
    def __init__(self, K):
        super().__init__()
        self.K = K
        self.trunk = nn.Sequential(nn.Linear(2 * D, 192), nn.ReLU(), nn.Linear(192, 192), nn.ReLU())
        self.mu = nn.Linear(192, K * D); self.logit = nn.Linear(192, K)
    def forward(self, x):
        t = self.trunk(x)
        return F.normalize(self.mu(t).view(*x.shape[:-1], self.K, D), dim=-1), self.logit(t).log_softmax(-1)
    def loss(self, x, v):
        mu, lpi = self(x)
        return -(torch.logsumexp(lpi + KAPPA * ((mu * v[:, None]).sum(-1) - 1), -1)).mean()
    def item_score(self, x, vecs):   # x: (D2,), vecs: (n, D) -> (n,)
        mu, lpi = self(x[None]); mu, lpi = mu[0], lpi[0]
        return torch.logsumexp(lpi[:, None] + KAPPA * (mu @ vecs.T), 0) / KAPPA

class DetRef:
    def __init__(self, p): self.p = p
    def item_score(self, x, vecs): return F.normalize(self.p.reg(x[None]), dim=-1)[0] @ vecs.T

class Shortlist:
    def __init__(self, data, vec, valid):
        codes = data.codes; self.vec = vec
        self.items = {a: torch.where(valid & (codes[:, 0] == a))[0] for a in codes[:, 0].unique().tolist()}
    @torch.no_grad()
    def __call__(self, teacher, model, h, k, m, lam=4.0):
        lp, A = teacher.logits(h, 0, 0).log_softmax(-1).topk(k, -1)
        B = len(h); x = context(teacher, h[:, None].expand(-1, k, -1), A)            # (B,k,2D)
        if isinstance(model, MDN):
            mu, lpi = model(x)                                                     # (B,k,K,D), (B,k,K)
        out = []
        for b in range(B):
            I, S = [], []
            for g in range(k):
                ids = self.items.get(int(A[b, g]))
                if ids is None or not len(ids): continue
                if isinstance(model, MDN):
                    s = torch.logsumexp(lpi[b, g][:, None] + KAPPA * (mu[b, g] @ self.vec[ids].T), 0) / KAPPA
                else:
                    s = model.item_score(x[b, g], self.vec[ids])
                I.append(ids); S.append(lp[b, g] + lam * s)
            ids = torch.cat(I).numpy(); s = torch.cat(S).numpy()
            out.append(ids[np.lexsort((ids, -s))[:m]])
        return out

def stage1(teacher, sl, model, H, Y, k, m, final=False):
    hits, rc, nd = [], [], []
    for j in chunks(len(Y), 128):
        h = teacher.encode(H[j]); L = sl(teacher, model, h, k, m)
        hits += [int(t) in set(l.tolist()) for t, l in zip(Y[j], L)]
        if final:
            sc = verify_scores(teacher, h, L); top = np.stack([top_ten(i, v) for i, v in zip(L, sc)])
            a, b = rank_metrics(top, Y[j].numpy()); rc += a.tolist(); nd += b.tolist()
    r = dict(stage1=float(np.mean(hits)))
    if final: r.update(recall10=float(np.mean(rc)), ndcg10=float(np.mean(nd)))
    return r

@torch.no_grad()
def ingroup(teacher, data, vec, valid, model, H, Y):
    keep = valid[Y]; H, Y = H[keep], Y[keep]
    a = data.codes[Y, 0]; d2 = data.codes[Y, 1]; x = context(teacher, teacher.encode(H), a); v = vec[Y]
    r = torch.empty(len(Y)); resp = None
    if isinstance(model, MDN):
        mu, lpi = model(x)
        resp = (lpi + KAPPA * (mu * v[:, None]).sum(-1)).argmax(-1)
        best_cos = (mu * v[:, None]).sum(-1).max(-1).values
        usage = lpi.exp().mean(0); perplexity = float(torch.exp(-(usage * usage.clamp_min(1e-12).log()).sum()))
    for g in a.unique().tolist():
        ix = torch.where(a == g)[0]; ids = torch.where(valid & (data.codes[:, 0] == g))[0]
        if isinstance(model, MDN):
            s_ = torch.logsumexp(lpi[ix][:, :, None] + KAPPA * torch.einsum("nkd,md->nkm", mu[ix], vec[ids]), 1)
            t_ = torch.logsumexp(lpi[ix] + KAPPA * (mu[ix] * v[ix][:, None]).sum(-1), 1)
        else:
            u = F.normalize(model.p.reg(x[ix]), dim=-1); s_ = u @ vec[ids].T; t_ = (u * v[ix]).sum(-1)
        r[ix] = 1 + (s_ > t_[:, None] + 1e-6).sum(1).float()
    res = dict(mrr=float((1 / r).mean()), top10=float((r <= 10).float().mean()))
    if resp is not None:
        # NMI between component assignment and d2 within each group, averaged over groups weighted by size
        def nmi(p, q):
            p, q = np.asarray(p), np.asarray(q)
            if len(p) < 2: return None
            def H_(z): _, c = np.unique(z, return_counts=True); f = c / c.sum(); return -(f * np.log(f)).sum()
            joint = p.astype(np.int64) * 100000 + q
            hp, hq = H_(p), H_(q); mi = hp + hq - H_(joint)
            return mi / max(np.sqrt(hp * hq), 1e-12) if hp > 0 and hq > 0 else 0.0
        vals, wts = [], []
        for g in a.unique().tolist():
            ix = torch.where(a == g)[0]
            z = nmi(resp[ix].numpy(), d2[ix].numpy())
            if z is not None: vals.append(z); wts.append(len(ix))
        res.update(best_component_cos=float(best_cos.mean()), component_perplexity=perplexity,
                   nmi_component_d2=float(np.average(vals, weights=wts)))
    return res

def main():
    setup(); data = Data(); teacher = teacher_load(data)
    bank = torch.load(OUT / "bank.pt", weights_only=True); vec, valid = bank["vec"], bank["valid"]
    sl = Shortlist(data, vec, valid)
    hist, y, _ = data.sets["train"]
    with torch.no_grad():
        h = torch.cat([teacher.encode(hist[j]) for j in chunks(len(y), 4096)])
    keep = valid[y]; x = context(teacher, h[keep], data.codes[y[keep], 0]).detach(); target = vec[y[keep]]
    VH, VY, _ = data.sets["valid"]; TH, TY, _ = data.sets["test"]
    res = {}
    # matched deterministic reference (same exhaustive in-group scoring)
    for n in (11, 22, 33):
        p = Projector("det").eval(); p.load_state_dict(torch.load(OUT / f"det_{n}.pt", weights_only=True)["state"])
        ref = DetRef(p)
        res[f"det_ref_{n}"] = dict(**{f"k8_M300_{k}": v for k, v in stage1(teacher, sl, ref, TH, TY, 8, 300, True).items()},
                                   k32_M100=stage1(teacher, sl, ref, TH, TY, 32, 100)["stage1"],
                                   ingroup=ingroup(teacher, data, vec, valid, ref, TH, TY))
        print("det_ref", n, res[f"det_ref_{n}"], flush=True)
    # K selection on validation (seed 11), then 3 seeds with chosen K
    val = {}
    for K in (8, 16, 32):
        val[K] = train(K, 11, x, target, teacher, sl, VH, VY)[1]
        print("val K", K, val[K], flush=True)
    Kbest = max(val, key=val.get); res["val_by_K"] = val; res["K"] = Kbest
    for n in (11, 22, 33):
        t0 = time.time()
        model, vbest = train(Kbest, n, x, target, teacher, sl, VH, VY)
        r = dict(val=vbest, **{f"k8_M300_{k}": v for k, v in stage1(teacher, sl, model, TH, TY, 8, 300, True).items()},
                 k32_M100=stage1(teacher, sl, model, TH, TY, 32, 100)["stage1"],
                 ingroup=ingroup(teacher, data, vec, valid, model, TH, TY))
        res[f"mdn_{n}"] = r
        print("mdn", Kbest, n, f"{time.time()-t0:.0f}s", r, flush=True)
    save_json(ROOT / "ablation/mdn.json", res)

def train(K, n, x, target, teacher, sl, VH, VY):
    seed(n); model = MDN(K); opt = torch.optim.AdamW(model.parameters(), lr=.0015)
    best, path = -1, ROOT / f"ablation/mdn_K{K}_{n}.pt"
    vh = VH
    for ep in range(1, 13):
        model.train()
        for ix in torch.randperm(len(x)).split(768):
            loss = model.loss(x[ix], target[ix]); opt.zero_grad(); loss.backward(); opt.step()
        if ep % 4 == 0:
            model.eval(); sc = stage1(teacher, sl, model, vh, VY, 8, 300)["stage1"]
            if sc > best: best = sc; torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path, weights_only=True)); model.eval()
    return model, best

if __name__ == "__main__":
    main()
