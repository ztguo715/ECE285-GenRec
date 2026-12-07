"""Stage-1 diagnostics: is the projector doing anything beyond the group gate?

Reuses the frozen teacher, bank and projector checkpoints. Never trains; never tunes on test.
"""
import sys
from retrieval import *

def run_search(search, groups, logp, directions, r, m, lam=4.0):
    """Like Search.run but with configurable shortlist size m and score weight lam."""
    n = len(groups)
    parts = [[] for _ in range(n)]
    pool = np.zeros(n, np.int32)
    for a in np.unique(groups):
        ids = search.items[a]
        if not len(ids):
            continue
        row, col = np.where(groups == a)
        sims = directions[row, col] @ search.vec[a].T          # (q, S, |G|)
        k = min(r, len(ids))
        sel = np.argsort(-sims, axis=-1, kind="stable")[:, :, :k]
        mask = np.zeros((len(row), len(ids)), bool)
        np.put_along_axis(mask, sel.reshape(len(row), -1), True, axis=1)
        best = sims.max(axis=1) * lam + logp[row, col, None]
        for q, i in enumerate(row):
            keep = mask[q]
            parts[i].append((ids[keep], best[q, keep]))
            pool[i] += keep.sum()
    lists = []
    for pieces in parts:
        if not pieces:
            lists.append(np.empty(0, np.int64)); continue
        ids = np.concatenate([x[0] for x in pieces]); s = np.concatenate([x[1] for x in pieces])
        lists.append(ids[np.lexsort((ids, -s))[:m]])
    return lists, pool

@torch.no_grad()
def gate_k(teacher, h, k):
    return teacher.logits(h, 0, 0).log_softmax(-1).topk(k, -1)

def directions_for(kind, teacher, proj, h, groups, s, gen, bank_vec=None, y=None, scale=0.0):
    b, k = groups.shape
    if kind == "random":
        u = torch.randn((b, k, s, D), generator=gen)
        return F.normalize(u, dim=-1).numpy()
    if kind == "zero":   # projector contributes nothing: rank purely by gate log-prob, ties by ID
        return np.zeros((b, k, 1, D), np.float32)
    if kind == "oracle":  # true target prototype as direction in every group (upper bound for any projector)
        v = bank_vec[y][:, None, None, :].expand(b, k, 1, D)
        return v.numpy()
    c = context(teacher, h[:, None, :].expand(-1, k, -1), groups)
    if proj.mode == "det" and scale == 0 and s == 1:
        eps = None
    else:
        eps = torch.randn((b, k, s, 8 if proj.mode == "cvae" else D), generator=gen)
    return proj.predict(c, eps, scale).detach().numpy()

def main(split="test", ks=(8,), ms=(300,), r=64):
    setup()
    data = Data()
    teacher = teacher_load(data)
    bank = torch.load(OUT / "bank.pt", weights_only=True)
    search = Search(data, bank["vec"], bank["valid"])
    hist = json.loads((OUT / "projection_history.json").read_text())
    models = {}
    for n in (11, 22, 33):
        for mode in ("det", "cvae"):
            p = Projector(mode).eval()
            p.load_state_dict(torch.load(OUT / f"{mode}_{n}.pt", weights_only=True)["state"])
            models[n, mode] = p
    H, Y, _ = data.sets[split]
    configs = [("zero", None, 1, 0), ("random", None, 1, 0), ("random", None, 4, 0),
               ("det", "det", 1, 0), ("noise", "det", 4, None), ("cvae", "cvae", 1, 0),
               ("cvae", "cvae", 4, 0), ("cvae", "cvae", 8, 0), ("oracle", None, 1, 0)]
    out = {}
    for k in ks:
        for m in ms:
            for name, mode, s, scale in configs:
                seeds = (11, 22, 33) if mode else (11,)
                vals, pools = [], []
                for n in seeds:
                    gen = rng(5000 + n)
                    hits, pl = [], []
                    for j in chunks(len(Y), 128):
                        h = teacher.encode(H[j])
                        lp, a = gate_k(teacher, h, k)
                        sc = scale
                        if name == "noise":
                            sc = hist[f"det_{n}"]["noise"][str(s)]["scale"]
                        kind = name if name in ("zero", "random", "oracle") else "model"
                        u = directions_for(kind, teacher, models.get((n, mode)), h, a, s, gen,
                                           bank["vec"], Y[j], sc)
                        lists, pool = run_search(search, a.numpy(), lp.numpy(), u, r, m)
                        hits.extend(int(t) in ids for t, ids in zip(Y[j], lists))
                        pl.extend(pool.tolist())
                    vals.append(np.mean(hits)); pools.append(np.mean(pl))
                key = f"k{k}_M{m}_{name}_S{s}"
                out[key] = dict(recall=float(np.mean(vals)), sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                pool=float(np.mean(pools)))
                print(f"{key:28s} recall {100*np.mean(vals):6.2f}  pool {np.mean(pools):7.1f}", flush=True)
    return out

if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    ks = tuple(int(x) for x in sys.argv[2].split(",")) if len(sys.argv) > 2 else (8,)
    ms = tuple(int(x) for x in sys.argv[3].split(",")) if len(sys.argv) > 3 else (300,)
    res = main(split, ks, ms)
    save_json(Path(f"diag_{split}_{'-'.join(map(str,ks))}_{'-'.join(map(str,ms))}.json"), res)
