"""Synthetic coverage study (re-implementation of the midterm Sec. 5 protocol, 10 seeds).

Context: 8-way group one-hot + two scalars s1, s2 ~ U[-1, 1]. Each group owns 4 target modes.
Mode probabilities pi_j(s1) = softmax_j(3 * s1 * (j - 1.5) / 1.5); s2 is a nuisance input.
  single      : target is always mode 0 of the group                       (bank: 32 orthonormal vectors)
  orthogonal  : target ~ pi(s1) over the group's 4 orthonormal modes       (bank: 32 orthonormal vectors)
  overlap     : modes share a group component, v = norm(0.8 c_g + 0.6 e_j); plus 16 center-adjacent
                distractors per group, norm(c_g + 0.15 n)                     (bank: 32 modes + 128 distractors)
Exact retrieval over the whole bank, score = max over S directions of cosine, R = M = 4; metric Recall@4.
Det 10-160-160-32 MLP (32,672 params); CVAE latent 8, kappa 20, beta linearly warmed to 1 over 10 epochs.
Adam lr 2e-3, batch 256, 40 epochs. Checkpoints chosen by validation Recall@4 (det S=1, CVAE prior S=4);
CVAE checkpoints are only eligible after warm-up ends (fixes the midterm's epoch-5 selection).
Gaussian sigma in {0,.05,.1,.2,.4,.8} chosen on validation separately for each S. No test-set tuning.
"""
import json, sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

G, K, D, ZD, KAPPA, WARM = 8, 4, 32, 8, 20.0, 10
SIGMAS = (0, .05, .1, .2, .4, .8)

def make_bank(kind, spread=0.15):
    g = torch.Generator().manual_seed(0)
    if kind in ("single", "orthogonal"):
        return torch.eye(D), torch.arange(G * K).view(G, K)
    q, _ = torch.linalg.qr(torch.randn(D, D, generator=g))
    centers = F.normalize(torch.randn(G, D, generator=g), dim=-1)
    modes, distract = [], []
    for c in centers:
        e = torch.randn(K, D, generator=g); e = e - (e @ c)[:, None] * c; e = F.normalize(e, dim=-1)
        modes.append(F.normalize(0.8 * c + 0.6 * e, dim=-1))
        distract.append(F.normalize(c + spread * torch.randn(16, D, generator=g), dim=-1))
    bank = torch.cat([torch.cat(modes), torch.cat(distract)])
    return bank, torch.arange(G * K).view(G, K)

def sample(kind, n, gen, mode_ids):
    grp = torch.randint(0, G, (n,), generator=gen)
    s = torch.rand(n, 2, generator=gen) * 2 - 1
    pi = torch.softmax(3 * s[:, :1] * (torch.arange(K) - 1.5) / 1.5, -1)
    j = torch.zeros(n, dtype=torch.long) if kind == "single" else torch.multinomial(pi, 1, generator=gen)[:, 0]
    if kind == "single": pi = F.one_hot(j, K).float()
    x = torch.cat([F.one_hot(grp, G).float(), s], -1)
    return x, mode_ids[grp, j], pi, grp

def mlp(i, o, h=160): return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))

class Det(nn.Module):
    def __init__(self): super().__init__(); self.f = mlp(G + 2, D)
    def dirs(self, x, S, sigma, gen):
        u = F.normalize(self.f(x), dim=-1)[:, None]
        if S == 1 and sigma == 0: return u
        return F.normalize(u + sigma * torch.randn(len(x), S, D, generator=gen), dim=-1)
    def loss(self, x, v, _): return (1 - (F.normalize(self.f(x), dim=-1) * v).sum(-1)).mean()

class CVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.prior = nn.Sequential(nn.Linear(G + 2, 64), nn.ReLU(), nn.Linear(64, 2 * ZD))
        self.post = nn.Sequential(nn.Linear(G + 2 + D, 64), nn.ReLU(), nn.Linear(64, 2 * ZD))
        self.dec = mlp(G + 2 + ZD, D)
    def loss(self, x, v, beta):
        m, lv = self.post(torch.cat([x, v], -1)).chunk(2, -1); pm, plv = self.prior(x).chunk(2, -1)
        z = m + torch.randn_like(m) * (0.5 * lv).exp()
        u = F.normalize(self.dec(torch.cat([x, z], -1)), dim=-1)
        kl = 0.5 * (plv - lv + (lv.exp() + (m - pm) ** 2) * (-plv).exp() - 1).sum(-1)
        return (KAPPA * (1 - (u * v).sum(-1)) + beta * kl).mean()
    def dirs(self, x, S, sigma, gen):
        pm, plv = self.prior(x).chunk(2, -1)
        z = pm[:, None] + (0.5 * plv).exp()[:, None] * torch.randn(len(x), S, ZD, generator=gen)
        return F.normalize(self.dec(torch.cat([x[:, None].expand(-1, S, -1), z], -1)), dim=-1)

@torch.no_grad()
def recall4(u, bank, y):
    s = torch.einsum("nsd,md->nsm", u, bank).amax(1)
    return float((s.topk(4, -1).indices == y[:, None]).any(-1).float().mean())

def train(model, x, v, xv, yv, bank, seed, is_cvae):
    torch.manual_seed(seed); opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    best, best_ep, state = -1, None, None
    for ep in range(1, 41):
        model.train()
        for ix in torch.randperm(len(x)).split(256):
            beta = min(1.0, ep / WARM) if is_cvae else 0
            loss = model.loss(x[ix], v[ix], beta); opt.zero_grad(); loss.backward(); opt.step()
        if is_cvae and ep < WARM: continue
        model.eval()
        sc = recall4(model.dirs(xv, 4 if is_cvae else 1, 0, torch.Generator().manual_seed(seed + 1)), bank, yv)
        if sc > best: best, best_ep, state = sc, ep, {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(state); model.eval()
    return best_ep

def run(kind, seed, spread=0.15):
    bank, mode_ids = make_bank(kind, spread)
    gen = torch.Generator().manual_seed(seed)
    (x, y, _, _), (xv, yv, _, _), (xt, yt, pit, gt) = [sample(kind, n, gen, mode_ids) for n in (4096, 1024, 2048)]
    v = bank[y]
    torch.manual_seed(seed); det = Det(); ep_det = train(det, x, v, xv, yv, bank, seed, False)
    torch.manual_seed(seed + 100); cv = CVAE(); ep_cv = train(cv, x, v, xv, yv, bank, seed + 100, True)
    ev = lambda m, S, sig, s_: recall4(m.dirs(xt, S, sig, torch.Generator().manual_seed(s_)), bank, yt)
    out = dict(det_epoch=ep_det, cvae_epoch=ep_cv)
    out["det_S1"] = ev(det, 1, 0, 1)
    for S in (4, 8):
        sig = max(SIGMAS, key=lambda s_: recall4(det.dirs(xv, S, s_, torch.Generator().manual_seed(7)), bank, yv))
        out[f"noise_S{S}"] = ev(det, S, sig, 2 + S); out[f"noise_S{S}_sigma"] = sig
        out[f"cvae_S{S}"] = ev(cv, S, 0, 3 + S)
    mean = F.normalize(torch.einsum("nk,nkd->nd", pit, bank[mode_ids[gt]]), dim=-1)[:, None]
    out["true_mean_control"] = recall4(mean, bank, yt)
    return out

def ci95(d):
    d = np.asarray(d); se = d.std(ddof=1) / np.sqrt(len(d)); return float(d.mean() - 2.262 * se), float(d.mean() + 2.262 * se)

if __name__ == "__main__":
    seeds = list(range(1, 11)); res = {}
    cases = [("single", .15), ("orthogonal", .15), ("overlap", .15), ("overlap", .10), ("overlap", .05)]
    if len(sys.argv) > 1: cases = [c for c in cases if c[0] == sys.argv[1]]
    for kind0, spread in cases:
        kind = kind0 if kind0 != "overlap" else f"overlap_spread{spread}"
        runs = [run(kind0, 1000 * s, spread) for s in seeds]
        agg = {k: (100 * float(np.mean([r[k] for r in runs])), 100 * float(np.std([r[k] for r in runs], ddof=1)))
               for k in ("det_S1", "noise_S4", "noise_S8", "cvae_S4", "cvae_S8", "true_mean_control")}
        diff = [100 * (r["cvae_S4"] - r["det_S1"]) for r in runs]
        res[kind] = dict(runs=runs, mean_sd=agg, cvaeS4_minus_det=dict(mean=float(np.mean(diff)), ci95=ci95(diff)),
                         cvae_epochs=[r["cvae_epoch"] for r in runs])
        print(kind, {k: f"{m:.2f}±{s:.2f}" for k, (m, s) in agg.items()},
              "Δ(CVAE4-det)", f"{np.mean(diff):.2f}", [round(c, 2) for c in ci95(diff)], "cvae epochs", res[kind]["cvae_epochs"], flush=True)
    json.dump(res, open(f"synthetic_10seeds{'_'+sys.argv[1] if len(sys.argv)>1 else ''}.json", "w"), indent=1)
