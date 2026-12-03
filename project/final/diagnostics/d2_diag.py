"""How much of the Stage-1 uncertainty is the undecoded second token d2?

Train a deterministic projector on context (history, emb d1, emb d2) with the true d2 (teacher forcing).
At test, for each gated group a we run ONE extra teacher step to get p(d2 | U, d1=a) and score every
item i in the group by   log p(a|U) + log p(d2_i|U,a) + lam * cos(f(U,a,d2_i), v_i).
This enumerates d2 exactly (a discrete latent given by the teacher itself).
Also reported: lam=0 (teacher's two-step prior only, no projector), and an in-group oracle with the true d2.
"""
import time
from retrieval import *
from diag import gate_k

class D2Proj(nn.Module):
    def __init__(self):
        super().__init__()
        self.reg = nn.Sequential(nn.Linear(3 * D, 128), nn.ReLU(), nn.Linear(128, D))
    def forward(self, x):
        return F.normalize(self.reg(x), dim=-1)

def ctx(teacher, h, a, b):
    return torch.cat([h, teacher.prefix_emb[0](a), teacher.prefix_emb[1](b)], -1)

@torch.no_grad()
def stage1(teacher, data, valid, vec, proj, H, Y, k, m, lam, old=None):
    codes = data.codes; hits = []
    root = data.children[0]
    for j in chunks(len(Y), 64):
        h = teacher.encode(H[j]); lp, A = gate_k(teacher, h, k)
        for q in range(len(h)):
            ids_all, sc_all = [], []
            for g in range(k):
                a = int(A[q, g])
                ids = torch.where(valid & (codes[:, 0] == a))[0]
                if not len(ids): continue
                node = root[a]
                h2 = teacher.advance(h[q:q+1], torch.tensor([a]), 0)
                lp2 = teacher.logits(h2, torch.tensor([node]), 1).log_softmax(-1)[0]
                d2 = codes[ids, 1]
                s = lp[q, g] + lp2[d2]
                if lam:
                    if old is None:
                        u = proj(ctx(teacher, h[q].expand(len(ids), -1), torch.full((len(ids),), a), d2))
                    else:  # old det projector, ignores d2
                        u = F.normalize(old.reg(context(teacher, h[q].expand(len(ids), -1), torch.full((len(ids),), a))), dim=-1)
                    s = s + lam * (u * vec[ids]).sum(-1)
                ids_all.append(ids); sc_all.append(s)
            ids = torch.cat(ids_all).numpy(); s = torch.cat(sc_all).numpy()
            top = ids[np.lexsort((ids, -s))[:m]]
            hits.append(int(Y[j][q]) in top)
    return float(np.mean(hits))

@torch.no_grad()
def ingroup(teacher, data, valid, vec, proj, H, Y, old):
    keep = valid[Y]; H, Y = H[keep], Y[keep]
    a = data.codes[Y, 0]; b = data.codes[Y, 1]; h = teacher.encode(H); v = vec[Y]
    u_or = proj(ctx(teacher, h, a, b)); u_det = F.normalize(old.reg(context(teacher, h, a)), dim=-1)
    out = {}
    for name, u in (("det", u_det), ("oracle_d2", u_or)):
        r = torch.empty(len(Y))
        for g in a.unique().tolist():
            ix = torch.where(a == g)[0]; ids = torch.where(valid & (data.codes[:, 0] == g))[0]
            s_ = u[ix] @ vec[ids].T; t_ = (u[ix] * v[ix]).sum(-1)
            r[ix] = 1 + (s_ > t_[:, None] + 1e-7).sum(1).float()
        out[name] = dict(cos=float((u * v).sum(-1).mean()), mrr=float((1 / r).mean()), top10=float((r <= 10).float().mean()))
    return out

def main():
    setup(); data = Data(); teacher = teacher_load(data)
    bank = torch.load(OUT / "bank.pt", weights_only=True); vec, valid = bank["vec"], bank["valid"]
    hist, y, _ = data.sets["train"]
    with torch.no_grad():
        h = torch.cat([teacher.encode(hist[j]) for j in chunks(len(y), 4096)])
    keep = valid[y]; yk = y[keep]
    x = ctx(teacher, h[keep], data.codes[yk, 0], data.codes[yk, 1]).detach(); target = vec[yk]
    VH, VY, _ = data.sets["valid"]; TH, TY, _ = data.sets["test"]
    res = {}
    old = {}
    for n in (11, 22, 33):
        p = Projector("det").eval(); p.load_state_dict(torch.load(OUT / f"det_{n}.pt", weights_only=True)["state"]); old[n] = p
    # projector-free two-step prior (deterministic, seed independent)
    res["two_step_prior_only"] = {f"k{k}_M{m}": stage1(teacher, data, valid, vec, None, TH, TY, k, m, 0) for k, m in ((8, 300), (32, 100))}
    print("prior only", res["two_step_prior_only"], flush=True)
    for n in (11, 22, 33):
        t0 = time.time(); seed(n)
        proj = D2Proj(); opt = torch.optim.AdamW(proj.parameters(), lr=.0015); best = -1
        for ep in range(1, 13):
            for ix in torch.randperm(len(x)).split(768):
                loss = 1 - (proj(x[ix]) * target[ix]).sum(-1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            if ep % 4 == 0:
                proj.eval(); sc = stage1(teacher, data, valid, vec, proj, VH, VY, 8, 300, 4.0); proj.train()
                if sc > best:
                    best = sc; torch.save(proj.state_dict(), ROOT / f"ablation/d2proj_{n}.pt")
        proj.load_state_dict(torch.load(ROOT / f"ablation/d2proj_{n}.pt", weights_only=True)); proj.eval()
        r = dict(val_best=best,
                 d2_enum_k8_M300=stage1(teacher, data, valid, vec, proj, TH, TY, 8, 300, 4.0),
                 d2_enum_k32_M100=stage1(teacher, data, valid, vec, proj, TH, TY, 32, 100, 4.0),
                 old_det_plus_d2prior_k8_M300=stage1(teacher, data, valid, vec, proj, TH, TY, 8, 300, 4.0, old=old[n]),
                 ingroup=ingroup(teacher, data, valid, vec, proj, TH, TY, old[n]))
        res[n] = r
        print(n, f"{time.time()-t0:.0f}s", r, flush=True)
    save_json(ROOT / "ablation/d2_diag.json", res)

if __name__ == "__main__":
    main()
