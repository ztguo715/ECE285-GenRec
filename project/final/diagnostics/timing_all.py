"""One interleaved latency run for every method, incl. the vMF mixture (K=64) and its exhaustive deterministic control.
Same protocol as evaluate.timing(): 192 fixed test histories (rng 842), batch 8, 2 warm-up batches per method,
2 rounds, randomized method order per batch; times encoding + candidate generation + frozen-teacher verification + top-10."""
import platform
from time import perf_counter
from retrieval import *
from evaluate import verify_scores, top_ten, bundle, get_candidates, methods, tag
from d2_diag import D2Proj
from d2_timing import D2Enum
from mdn import MDN, DetRef, Shortlist
def main():
    setup(); data, teacher, search, models, history = bundle()
    bank = torch.load(OUT / "bank.pt", weights_only=True); vec, valid = bank["vec"], bank["valid"]
    q = D2Proj().eval(); q.load_state_dict(torch.load(ROOT / "ablation/d2proj_11.pt", weights_only=True))
    enum2 = D2Enum(data, teacher, vec, valid, q)
    mdn = MDN(64).eval(); mdn.load_state_dict(torch.load(ROOT / "ablation/mdn_K64_11.pt", weights_only=True))
    p = Projector("det").eval(); p.load_state_dict(torch.load(OUT / "det_11.pt", weights_only=True)["state"])
    detx = DetRef(p); sl = Shortlist(data, vec, valid)
    hists = data.sets["test"][0]; prng = np.random.default_rng(842)
    batches = list(np.array_split(prng.choice(len(hists), 192, replace=False), 24))
    keep = {("det", 1), ("noise", 4), ("cvae", 4)}
    cases = [("beam", 1, 20)] + [c for c in methods() if (c[0], c[1]) in keep] + \
            [("d2_enum", 1, 0), ("det_exhaustive", 1, 0), ("mdn_K64", 1, 0)]
    gen = rng(820)
    @torch.no_grad()
    def run(case, ix):
        m, s, r = case; h = teacher.encode(hists[ix])
        if m == "beam": return teacher.beam(h)
        if m == "d2_enum": ids = enum2(h)
        elif m == "det_exhaustive": ids = sl(teacher, detx, h, 8, 300)
        elif m == "mdn_K64": ids = sl(teacher, mdn, h, 8, 300)
        else:
            lp, a = gate(teacher, h); ids, _, _ = get_candidates(m, s, r, 11, teacher, search, models, history, h, lp, a, gen)
        sc = verify_scores(teacher, h, ids); return [top_ten(i, v) for i, v in zip(ids, sc)]
    for c in cases:
        for ix in batches[:2]: run(c, ix)
    times = {tag(*c[:2]): [] for c in cases}
    for _ in range(2):
        for ix in batches:
            for i in prng.permutation(len(cases)):
                t = perf_counter(); run(cases[i], ix); times[tag(*cases[i][:2])].append((perf_counter() - t) * 1000)
    b = np.median(times["beam_S1"]) if "beam_S1" in times else None
    summ = {k: dict(median=float(np.median(v)), p95=float(np.percentile(v, 95)), n=len(v)) for k, v in times.items()}
    beam_key = tag("beam", 1)
    for k, v in summ.items():
        print(f"{k:22s} median {v['median']:7.2f} ms  p95 {v['p95']:7.2f} ms  ratio {v['median']/summ[beam_key]['median']:.2f}x  n={v['n']}")
    save_json(ROOT / "ablation/timing_all.json", dict(cpu=platform.processor(), platform=platform.platform(), torch=str(torch.__version__),
              threads=torch.get_num_threads(), cores=__import__("os").cpu_count(), batch=8, rounds=2, summary=summ, times_ms=times))
main()
