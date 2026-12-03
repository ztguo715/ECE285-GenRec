"""CVAE latent diagnostics on the target's own first-token group (no gate involved).

For every test query whose target has a bank prototype, condition on c = (history, true d1) and measure:
  * KL(q||p) per latent dim and active units (Burda et al. 2016 criterion Var_x E_q[z_l] > 0.01)
  * cosine to target v and within-group rank of the target for:
      det mean, Gaussian noise best-of-S, CVAE prior mean, CVAE prior best-of-S, CVAE posterior mean (oracle; uses v)
Rank = 1 + number of same-group items scoring strictly higher than the target.
"""
from retrieval import *

@torch.no_grad()
def main(split="test"):
    setup()
    data = Data()
    teacher = teacher_load(data)
    bank = torch.load(OUT / "bank.pt", weights_only=True)
    vec, valid = bank["vec"], bank["valid"]
    hist = json.loads((OUT / "projection_history.json").read_text())
    H, Y, _ = data.sets[split]
    keep = valid[Y]
    H, Y = H[keep], Y[keep]
    a = data.codes[Y, 0]
    h = teacher.encode(H)
    c = context(teacher, h, a)
    v = vec[Y]
    groups = {int(g): torch.where(valid & (data.codes[:, 0] == g))[0] for g in a.unique()}
    gsize = torch.tensor([len(groups[int(g)]) for g in a])

    def ranks(u):  # u: (n, S, D) unit directions -> rank of target under max-over-S scoring
        out = torch.empty(len(Y), dtype=torch.long)
        for g, ids in groups.items():
            ix = torch.where(a == g)[0]
            sims = torch.einsum("nsd,md->nsm", u[ix], vec[ids]).amax(1)   # (n, |G|)
            tgt = torch.einsum("nsd,nd->ns", u[ix], v[ix]).amax(1)
            out[ix] = 1 + (sims > tgt[:, None] + 1e-7).sum(1)
        return out

    def summarize(name, u):
        r = ranks(u)
        cos = torch.einsum("nsd,nd->ns", u, v).amax(1)
        rel = (r.float() - 1) / (gsize.float() - 1).clamp_min(1)   # 0 = best, 1 = worst
        res = dict(cos=float(cos.mean()), mrr=float((1 / r.float()).mean()), top1=float((r == 1).float().mean()),
                   top10=float((r <= 10).float().mean()), rel_rank=float(rel.mean()))
        return res

    report = {"n": int(len(Y)), "median_group_size": float(gsize.float().median())}
    # Reference points
    report["random_direction"] = summarize("random", F.normalize(torch.randn(len(Y), 1, D, generator=rng(1)), dim=-1))
    report["oracle_target"] = summarize("oracle", v[:, None])
    for n in (11, 22, 33):
        det = Projector("det").eval(); det.load_state_dict(torch.load(OUT / f"det_{n}.pt", weights_only=True)["state"])
        cv = Projector("cvae").eval(); cv.load_state_dict(torch.load(OUT / f"cvae_{n}.pt", weights_only=True)["state"])
        g = rng(900 + n)
        R = {}
        R["det"] = summarize("det", det.predict(c, None, 0))
        for S in (1, 4, 8, 16, 32):
            sigma = hist[f"det_{n}"]["noise"][str(S)]["scale"] if str(S) in hist[f"det_{n}"]["noise"] else 0.06
            R[f"noise_S{S}"] = summarize("noise", det.predict(c, torch.randn(len(Y), S, D, generator=g), max(sigma, 0.06)))
            R[f"cvae_prior_S{S}"] = summarize("cvae", cv.predict(c, torch.randn(len(Y), S, 8, generator=g), 0))
        R["cvae_prior_mean"] = summarize("cvae", cv.predict(c, torch.zeros(len(Y), 1, 8), 0))
        # posterior (oracle: uses target v)
        qm, qlv = cv.gaussian(cv.post, torch.cat((c, v), -1))
        pm, plv = cv.gaussian(cv.prior, c)
        zq = qm[:, None]
        u_post = F.normalize(cv.dec(torch.cat((c[:, None], zq), -1)), dim=-1)
        R["cvae_posterior_mean"] = summarize("post", u_post)
        zs = qm[:, None] + (0.5 * qlv).exp()[:, None] * torch.randn(len(Y), 8, 8, generator=g)
        R["cvae_posterior_S8"] = summarize("post", F.normalize(cv.dec(torch.cat((c[:, None].expand(-1, 8, -1), zs), -1)), dim=-1))
        kl = 0.5 * (plv - qlv + (qlv.exp() + (qm - pm).square()) * (-plv).exp() - 1)   # (n, 8)
        R["kl_total"] = float(kl.sum(-1).mean())
        R["kl_per_dim"] = [round(float(x), 3) for x in kl.mean(0)]
        R["active_units"] = int((qm.var(0) > 0.01).sum())
        R["post_std_mean"] = float((0.5 * qlv).exp().mean())
        R["prior_std_mean"] = float((0.5 * plv).exp().mean())
        # how far is the prior from the posterior means? (prior hole diagnostic)
        R["post_mean_mahalanobis_under_prior"] = float((((qm - pm) ** 2) * (-plv).exp()).sum(-1).mean())
        report[f"seed{n}"] = R
        print(n, json.dumps({k: (round(v_["mrr"], 4), round(v_["top10"], 4), round(v_["cos"], 3)) if isinstance(v_, dict) else v_
                             for k, v_ in R.items()}), flush=True)
    print("random", report["random_direction"]); print("oracle", report["oracle_target"])
    save_json(Path(f"latent_diag_{split}.json"), report)

if __name__ == "__main__":
    main()
