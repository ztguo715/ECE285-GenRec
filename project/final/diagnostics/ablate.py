"""CVAE ablations: KL weight beta and prior type (learned conditional vs standard normal).

Same data, bank, context, architecture, optimizer, epochs and validation-based checkpoint selection
as train_projection.py (val Recall@300, S=4, epochs 4/8/12). Test panel only evaluated after selection.
Usage: python ablate.py BETA PRIOR   (PRIOR in {learned, std})
"""
import sys, time
from retrieval import *
from diag import run_search, gate_k

ABL = ROOT / "ablation"

class CVAE(Projector):
    def __init__(self, beta, prior):
        super().__init__("cvae")
        self.beta_max, self.prior_type = beta, prior
    def prior_params(self, x):
        if self.prior_type == "std":
            z = torch.zeros(*x.shape[:-1], 8)
            return z, z
        return self.gaussian(self.prior, x)
    def loss(self, x, v, anneal):
        m, lv = self.gaussian(self.post, torch.cat((x, v), -1))
        pm, plv = self.prior_params(x)
        z = m + torch.randn_like(m) * (lv * .5).exp()
        u = F.normalize(self.dec(torch.cat((x, z), -1)))
        kl = .5 * (plv - lv + (lv.exp() + (m - pm).square()) * (-plv).exp() - 1).sum(-1)
        return (20 * (1 - (u * v).sum(-1)) + anneal * self.beta_max * kl).mean()
    def predict(self, x, eps, scale):
        m, lv = self.prior_params(x)
        z = m.unsqueeze(-2) + (.5 * lv).exp().unsqueeze(-2) * eps
        c = x.unsqueeze(-2).expand(*z.shape[:-1], x.shape[-1])
        return F.normalize(self.dec(torch.cat((c, z), -1)), dim=-1)

@torch.no_grad()
def stage1(teacher, search, proj, H, Y, k, m, s, seed_):
    gen = rng(seed_); hits = []
    for j in chunks(len(Y), 128):
        h = teacher.encode(H[j]); lp, a = gate_k(teacher, h, k)
        c = context(teacher, h[:, None, :].expand(-1, k, -1), a)
        u = proj.predict(c, torch.randn((*c.shape[:-1], s, 8), generator=gen), 0).numpy()
        lists, _ = run_search(search, a.numpy(), lp.numpy(), u, 64, m)
        hits.extend(int(t) in ids for t, ids in zip(Y[j], lists))
    return float(np.mean(hits))

@torch.no_grad()
def latent_stats(teacher, data, vec, valid, proj, H, Y, seed_):
    keep = valid[Y]; H, Y = H[keep], Y[keep]
    a = data.codes[Y, 0]; c = context(teacher, teacher.encode(H), a); v = vec[Y]
    groups = {int(g): torch.where(valid & (data.codes[:, 0] == g))[0] for g in a.unique()}
    def mrr(u):
        r = torch.empty(len(Y))
        for g, ids in groups.items():
            ix = torch.where(a == g)[0]
            s_ = torch.einsum("nsd,md->nsm", u[ix], vec[ids]).amax(1)
            t_ = torch.einsum("nsd,nd->ns", u[ix], v[ix]).amax(1)
            r[ix] = 1 + (s_ > t_[:, None] + 1e-7).sum(1).float()
        return float((1 / r).mean())
    qm, qlv = proj.gaussian(proj.post, torch.cat((c, v), -1))
    pm, plv = proj.prior_params(c)
    kl = 0.5 * (plv - qlv + (qlv.exp() + (qm - pm).square()) * (-plv).exp() - 1).sum(-1)
    g = rng(seed_)
    u_post = F.normalize(proj.dec(torch.cat((c, qm), -1)), dim=-1)[:, None]
    return dict(kl=float(kl.mean()), active_units=int((qm.var(0) > 0.01).sum()),
                mrr_posterior_mean=mrr(u_post),
                mrr_prior_S1=mrr(proj.predict(c, torch.randn(len(Y), 1, 8, generator=g), 0)),
                mrr_prior_S8=mrr(proj.predict(c, torch.randn(len(Y), 8, 8, generator=g), 0)))

def main(beta, prior):
    setup(); ABL.mkdir(exist_ok=True)
    data = Data(); teacher = teacher_load(data)
    bank = torch.load(OUT / "bank.pt", weights_only=True)
    vec, valid = bank["vec"], bank["valid"]
    search = Search(data, vec, valid)
    hist, y, _ = data.sets["train"]
    with torch.no_grad():
        h = torch.cat([teacher.encode(hist[j]) for j in chunks(len(y), 4096)])
    keep = valid[y]
    x = context(teacher, h[keep], data.codes[y[keep], 0]).detach(); target = vec[y[keep]]
    vh, vy, _ = data.sets["valid"]; vh_enc = teacher.encode(vh)
    TH, TY, _ = data.sets["test"]
    tag = f"beta{beta}_{prior}"
    res = {}
    for n in (11, 22, 33):
        t0 = time.time(); seed(n)
        proj = CVAE(beta, prior); opt = torch.optim.AdamW(proj.parameters(), lr=.0015)
        best, best_ep, hist_ = -1, None, []
        for ep in range(1, 13):
            for ix in torch.randperm(len(x)).split(768):
                loss = proj.loss(x[ix], target[ix], min(1., ep / 4))
                opt.zero_grad(); loss.backward(); opt.step()
            if ep % 4 == 0:
                proj.eval()
                sc = validation(teacher, search, proj, vh_enc, vy, 4, 0)
                proj.train(); hist_.append((ep, sc))
                if sc > best:
                    best, best_ep = sc, ep
                    torch.save(proj.state_dict(), ABL / f"{tag}_{n}.pt")
        proj.load_state_dict(torch.load(ABL / f"{tag}_{n}.pt", weights_only=True)); proj.eval()
        r = dict(val_best=best, epoch=best_ep, val_history=hist_,
                 test_k8_M300_S4=stage1(teacher, search, proj, TH, TY, 8, 300, 4, 7000 + n),
                 test_k32_M100_S4=stage1(teacher, search, proj, TH, TY, 32, 100, 4, 7100 + n),
                 **latent_stats(teacher, data, vec, valid, proj, TH, TY, 7200 + n))
        res[n] = r
        print(tag, n, f"{time.time()-t0:.0f}s", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    save_json(ABL / f"{tag}.json", res)

if __name__ == "__main__":
    main(float(sys.argv[1]), sys.argv[2])
