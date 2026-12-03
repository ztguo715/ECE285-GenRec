"""Batched d2 enumeration + latency under the same protocol as evaluate.timing() (re-measured here for all methods).

d2 enumeration: for each query and each of its top-k first tokens a, one extra teacher step gives log p(d2 | U, a);
every indexed item i in group a is scored by log p(a|U) + log p(d2_i|U,a) + lam * cos(f(U,a,d2_i), v_i).
"""
import platform, sys
from time import perf_counter
from retrieval import *
from evaluate import verify_scores, top_ten, bundle, get_candidates, methods, tag
from d2_diag import D2Proj, ctx

class D2Enum:
    def __init__(self, data, teacher, vec, valid, proj, lam=4.0):
        self.t, self.proj, self.lam = teacher, proj, lam
        codes = data.codes
        self.node = torch.tensor([data.children[0].get(a, 0) for a in range(int(codes[:, 0].max()) + 1)])
        self.items = {a: torch.where(valid & (codes[:, 0] == a))[0] for a in codes[:, 0].unique().tolist()}
        self.d2 = {a: codes[ids, 1] for a, ids in self.items.items()}
        self.vec = vec
    @torch.no_grad()
    def __call__(self, h, k=8, m=300):
        lp, A = self.t.logits(h, 0, 0).log_softmax(-1).topk(k, -1)            # (B,k)
        B = len(h)
        hq = h[:, None].expand(-1, k, -1).reshape(B * k, -1); a = A.reshape(-1)
        h2 = self.t.advance(hq, a, 0)
        lp2 = self.t.logits(h2, self.node[a], 1).log_softmax(-1)               # (B*k, V)
        rows, ids, d2 = [], [], []
        for r, g in enumerate(a.tolist()):
            it = self.items.get(g)
            if it is None or not len(it): continue
            rows.append(torch.full((len(it),), r)); ids.append(it); d2.append(self.d2[g])
        rows, ids, d2 = torch.cat(rows), torch.cat(ids), torch.cat(d2)
        s = lp.reshape(-1)[rows] + lp2[rows, d2]
        if self.lam:
            u = self.proj(ctx(self.t, hq[rows], a[rows], d2))
            s = s + self.lam * (u * self.vec[ids]).sum(-1)
        q = (rows // k).numpy(); ids = ids.numpy(); s = s.numpy()
        out = []
        order = np.lexsort((ids, -s, q))
        q, ids = q[order], ids[order]
        starts = np.searchsorted(q, np.arange(B + 1))
        return [ids[starts[b]:starts[b + 1]][:m] for b in range(B)]

def check(data, teacher, enum2, enum0):
    H, Y, _ = data.sets["test"]; hits = {"d2": [], "prior": []}
    for j in chunks(len(Y), 128):
        h = teacher.encode(H[j])
        for name, e in (("d2", enum2), ("prior", enum0)):
            hits[name] += [int(t) in set(l.tolist()) for t, l in zip(Y[j], e(h))]
    return {k: float(np.mean(v)) for k, v in hits.items()}

def main():
    setup()
    data, teacher, search, models, history = bundle()
    bank = torch.load(OUT / "bank.pt", weights_only=True)
    proj = D2Proj().eval(); proj.load_state_dict(torch.load(ROOT / "ablation/d2proj_11.pt", weights_only=True))
    enum2 = D2Enum(data, teacher, bank["vec"], bank["valid"], proj)
    enum0 = D2Enum(data, teacher, bank["vec"], bank["valid"], None, lam=0)
    if "--check" in sys.argv:
        print("stage1", check(data, teacher, enum2, enum0)); return
    hists = data.sets["test"][0]
    prng = np.random.default_rng(842)
    subset = prng.choice(len(hists), 192, replace=False)
    batches = list(np.array_split(subset, 24))
    keep = {("det", 1), ("noise", 4), ("cvae", 4), ("cvae", 8)}
    cases = [("beam", 1, 20)] + [c for c in methods() if (c[0], c[1]) in keep] + [("two_step_prior", 1, 0), ("d2_enum", 1, 0)]
    gen = rng(820)
    def run(case, ix):
        m, s, r = case
        h = teacher.encode(hists[ix])
        if m == "beam": return teacher.beam(h)
        if m in ("two_step_prior", "d2_enum"):
            ids = (enum0 if m == "two_step_prior" else enum2)(h)
        else:
            lp, a = gate(teacher, h)
            ids, _, _ = get_candidates(m, s, r, 11, teacher, search, models, history, h, lp, a, gen)
        scores = verify_scores(teacher, h, ids)
        return [top_ten(i, v) for i, v in zip(ids, scores)]
    for case in cases:
        for ix in batches[:2]: run(case, ix)
    times = {tag(*c[:2]): [] for c in cases}
    for repeat in range(2):
        for ix in batches:
            for idx in prng.permutation(len(cases)):
                case = cases[idx]; t = perf_counter(); run(case, ix)
                times[tag(*case[:2])].append((perf_counter() - t) * 1000)
    summ = {k: dict(median=float(np.median(v)), p95=float(np.percentile(v, 95))) for k, v in times.items()}
    for k, v in summ.items(): print(f"{k:22s} median {v['median']:.3f} ms  p95 {v['p95']:.3f} ms")
    save_json(ROOT / "ablation/timing_with_d2.json", dict(cpu=platform.processor(), platform=platform.platform(),
              torch=str(torch.__version__), threads=torch.get_num_threads(), batch=8, rounds=2, summary=summ, times_ms=times))

if __name__ == "__main__":
    main()
