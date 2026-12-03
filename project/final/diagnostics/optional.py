"""Optional experiments 1+2: verifier agreement and final metrics under a wider gate.

For every method and (k, M): Stage-1 Recall, agreement with beam top-10 (|shortlist ∩ beam10| / 10),
full containment rate (beam10 ⊆ shortlist), and final Recall@10 / NDCG@10 after frozen-teacher reranking.
Final top-10 = the 10 shortlist items with the highest teacher path score, i.e. beam's ranking restricted to the shortlist.
"""
import sys
from retrieval import *
from diag import run_search, gate_k, directions_for
from evaluate import verify_scores, top_ten
from d2_diag import D2Proj
from d2_timing import D2Enum

@torch.no_grad()
def main(settings):
    setup(); data = Data(); teacher = teacher_load(data)
    bank = torch.load(OUT / "bank.pt", weights_only=True); vec, valid = bank["vec"], bank["valid"]
    search = Search(data, vec, valid)
    hist = json.loads((OUT / "projection_history.json").read_text())
    H, Y, _ = data.sets["test"]
    beam = np.concatenate([teacher.beam(teacher.encode(H[j])) for j in chunks(len(Y), 256)])
    bh, bn = rank_metrics(beam, Y.numpy())
    out = {"beam": dict(recall10=float(bh.mean()), ndcg10=float(bn.mean()))}
    print("beam", out["beam"], flush=True)
    models = {}
    for n in (11, 22, 33):
        for mode in ("det", "cvae"):
            p = Projector(mode).eval(); p.load_state_dict(torch.load(OUT / f"{mode}_{n}.pt", weights_only=True)["state"]); models[n, mode] = p
        q = D2Proj().eval(); q.load_state_dict(torch.load(ROOT / f"ablation/d2proj_{n}.pt", weights_only=True))
        models[n, "d2"] = D2Enum(data, teacher, vec, valid, q)
    prior2 = D2Enum(data, teacher, vec, valid, None, lam=0)
    methods = [("gate_only", None, 1), ("det", "det", 1), ("noise", "det", 4), ("cvae", "cvae", 4),
               ("two_step_prior", "prior2", 1), ("d2_enum", "d2", 1)]
    for k, m in settings:
        for name, mode, s in methods:
            seeds = (11, 22, 33) if mode not in (None, "prior2") else (11,)
            agg = {x: [] for x in ("stage1", "agree10", "contain10", "recall10", "ndcg10", "hit_in_beam10")}
            for n in seeds:
                gen = rng(6000 + n); st, ag, ct, rc, nd, hb = [], [], [], [], [], []
                for j in chunks(len(Y), 128):
                    h = teacher.encode(H[j])
                    if mode == "prior2": L = prior2(h, k, m)
                    elif mode == "d2": L = models[n, "d2"](h, k, m)
                    else:
                        lp, a = gate_k(teacher, h, k)
                        sc = hist[f"det_{n}"]["noise"][str(s)]["scale"] if name == "noise" else 0
                        kind = "zero" if name == "gate_only" else "model"
                        u = directions_for(kind, teacher, models.get((n, mode)), h, a, s, gen, None, None, sc)
                        L, _ = run_search(search, a.numpy(), lp.numpy(), u, 64, m)
                    scores = verify_scores(teacher, h, L)
                    top = np.stack([top_ten(i, v) for i, v in zip(L, scores)])
                    hit, ndcg = rank_metrics(top, Y[j].numpy()); rc += hit.tolist(); nd += ndcg.tolist()
                    for q, (ids, t) in enumerate(zip(L, Y[j].tolist())):
                        S = set(ids.tolist()); B = beam[j][q]
                        inter = sum(int(b) in S for b in B)
                        ag.append(inter / 10); ct.append(inter == 10); st.append(t in S)
                        if t in S: hb.append(t in set(B.tolist()))
                for key, v in zip(agg, (st, ag, ct, rc, nd, hb)): agg[key].append(float(np.mean(v)))
            key = f"k{k}_M{m}_{name}"
            out[key] = {x: float(np.mean(v)) for x, v in agg.items()}
            print(key, {x: round(100 * v, 2) for x, v in out[key].items()}, flush=True)
    save_json(ROOT / f"ablation/optional_agreement.json", out)

if __name__ == "__main__":
    main([(8, 300), (32, 100), (32, 300)])
