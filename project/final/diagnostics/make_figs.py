import json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
W = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get("GLP_DIAGNOSTIC_RESULTS", W / "results")).expanduser().resolve()
FIGURE_DIR = Path(os.environ.get("GLP_FIGURE_DIR", W)).expanduser().resolve()
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
diag = json.load(open(RESULTS / "diag_test_8-32_50-100-300.json"))
lat = json.load(open(RESULTS / "latent_diag_test.json"))
d2 = json.load(open(RESULTS / "d2_diag.json"))
mdn = json.load(open(RESULTS / "mdn_k64.json"))
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
GRAY, INK, INK2 = "#9c9c9c", "#1f1f1f", "#5c5c5c"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#cfcfcf", "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))

# (a) Stage-1 recall at two operating points
ax = axes[0]
pts = [("k8_M300", "k=8, M=300"), ("k32_M100", "k=32, M=100")]
def d2enum(p): return 100 * np.mean([d2[s][f"d2_enum_{p}"] for s in ("11", "22", "33")])
series = [("Gate only", GRAY, lambda p: 100 * diag[f"{p}_zero_S1"]["recall"]),
          ("CVAE S=4", ORANGE, lambda p: 100 * diag[f"{p}_cvae_S4"]["recall"]),
          ("Deterministic", BLUE, lambda p: 100 * diag[f"{p}_det_S1"]["recall"]),
          ("Gaussian S=4", AQUA, lambda p: 100 * diag[f"{p}_noise_S4"]["recall"]),
          ("Two-step prior", YELLOW, lambda p: 100 * d2["two_step_prior_only"][p]),
          ("d2 enumeration", GREEN, d2enum),
          ("vMF mixture K=64", MAGENTA, lambda p: 100 * np.mean([mdn[s][p]["stage1"] for s in ("11", "22", "33")]))]
w = 0.115
for i, (name, col, f) in enumerate(series):
    xs = np.arange(2) + (i - 3) * w
    ax.bar(xs, [f(p) for p, _ in pts], w * 0.9, color=col, label=name, zorder=2)
ax.set_xticks(range(2)); ax.set_xticklabels([l for _, l in pts])
ax.set_ylabel("Stage-1 Recall (%)"); ax.set_ylim(0, 40); ax.set_yticks(range(0, 26, 5))
ax.yaxis.grid(True, color="#ececec", zorder=0)
ax.set_title("(a) Shortlist coverage, test", loc="left", fontsize=8, color=INK)
ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper center", handlelength=1, columnspacing=0.5, bbox_to_anchor=(0.5, 1.03))

# (b) beta trade-off: information in z vs prior-sample retrieval
ax = axes[1]
betas = [("0.1", "learned"), ("0.3", "learned"), ("1.0", "learned"), ("3.0", "learned"), ("10.0", "learned")]
xs, ys = [], []
for b, p in betas:
    r = json.load(open(RESULTS / f"beta{b}_{p}.json"))
    xs.append(np.mean([r[s]["mrr_posterior_mean"] for s in r])); ys.append(100 * np.mean([r[s]["test_k8_M300_S4"] for s in r]))
ax.plot(xs, ys, color=ORANGE, lw=2, marker="o", ms=5, zorder=3, markeredgecolor="white", markeredgewidth=1)
for x, y, (b, _) in zip(xs, ys, betas):
    ax.annotate(f"β={b.rstrip('0').rstrip('.')}", (x, y), textcoords="offset points", xytext=(-14, -11) if b=="0.1" else (4, 4), fontsize=6.5, color=INK2)
det = 100 * diag["k8_M300_det_S1"]["recall"]
ax.axhline(det, color=BLUE, lw=1, ls="--"); ax.text(0.80, det + 0.15, "deterministic", color=INK2, fontsize=6.5, ha="right")
ax.set_xlabel("Posterior-mean MRR (info in z)"); ax.set_ylabel("Stage-1 Recall, prior S=4 (%)")
ax.set_title("(b) KL weight β", loc="left", fontsize=8, color=INK)
ax.yaxis.grid(True, color="#ececec", zorder=0); ax.set_ylim(18.5, 21.8)

# (c) coverage vs competition as S grows
ax = axes[2]
S = [1, 4, 8, 16, 32]
seeds = ["seed11", "seed22", "seed33"]
cos = [np.mean([lat[s][f"cvae_prior_S{k}"]["cos"] for s in seeds]) for k in S]
mrr = [np.mean([lat[s][f"cvae_prior_S{k}"]["mrr"] for s in seeds]) for k in S]
dcos = np.mean([lat[s]["det"]["cos"] for s in seeds]); dmrr = np.mean([lat[s]["det"]["mrr"] for s in seeds])
ax.plot(S, cos, color=ORANGE, lw=2, marker="o", ms=5, markeredgecolor="white", markeredgewidth=1)
ax.plot(S, mrr, color=ORANGE, lw=2, marker="s", ms=5, ls=":", markeredgecolor="white", markeredgewidth=1)
ax.axhline((dcos+dmrr)/2, color=BLUE, lw=1, ls="--")
ax.text(32, cos[-1] + 0.02, "best-of-S cosine", ha="right", fontsize=6.5, color=INK2)
ax.text(32, mrr[-1] - 0.045, "in-group MRR", ha="right", fontsize=6.5, color=INK2)
ax.text(1, dcos + 0.012, "deterministic (cos ≈ MRR ≈ 0.23)", fontsize=6, color=INK2)
ax.set_xscale("log", base=2); ax.set_xticks(S); ax.set_xticklabels(S); ax.set_xlabel("Prior samples S")
ax.set_ylim(0.1, 0.52); ax.yaxis.grid(True, color="#ececec", zorder=0)
ax.set_title("(c) Coverage vs. ranking", loc="left", fontsize=8, color=INK)
fig.tight_layout(pad=0.4, w_pad=1.0)
fig.savefig(FIGURE_DIR / "fig_analysis.pdf"); fig.savefig(FIGURE_DIR / "fig_analysis.png", dpi=220)
print("ok")
