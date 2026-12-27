"""
matrix_paper.py — paper-style success-rate matrix (English labels, PNG + vector PDF)

  python matrix_paper.py results2/episodes.csv results2_replan/episodes.csv out_name [results_v2_k0.02/episodes.csv]
Writes out_name.png and out_name.pdf.
"""
import csv
import math
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42})

main, replan, out = sys.argv[1], sys.argv[2], sys.argv[3]
v2 = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None    # ω-smoothing reward (seed 0)
p1 = sys.argv[5] if len(sys.argv) > 5 else None                            # progress weight 1 (seed 0)

PASS_RATE = 0.80          # 過關門檻：每個訓練種子的成功率
LV = ["u05", "u15", "u25", "c1", "c2", "c3", "c4", "barn"]
LVN = ["U-0.5", "U-1.5", "U-2.5", "C1", "C2", "C3", "C4", "BARN"]
GROUPS = [("Dead end", 0, 3), ("Narrow", 3, 4), ("Dynamic", 4, 7)]
NAME = {"ppo": "PPO", "lstm": "PPO-LSTM", "astar_ppo": "A*+PPO", "hybrid": "Hybrid",
        "astar_dwa": "A*+DWA", "dwa": "DWA"}


def wilson_lo(k, n, z=1.96):
    if n == 0:
        return 0
    p = k / n
    d = 1 + z * z / n
    return (p + z * z / (2 * n)) / d - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d


def load(path, seed=None):
    S = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if seed is not None and r["train_seed"] not in (str(seed), ""):
            continue
        c = S[(r["method"], r["level"])][r["train_seed"]]
        c[0] += 1
        c[1] += r["outcome"] == "success"
        c[2] += r["outcome"] == "collision"
        c[3] += r["outcome"] == "timeout"
    res = {}
    for key, seeds in S.items():
        tot = np.sum(list(seeds.values()), axis=0)
        ok = all(s[1] / s[0] >= PASS_RATE for s in seeds.values())
        res[key] = dict(s=tot[1] / tot[0], c=tot[2] / tot[0], t=tot[3] / tot[0], ok=ok)
    return res


A, B = load(main), load(replan)
blocks = [("Map-free", [("ppo", A, ""), ("lstm", A, ""), ("dwa", A, "")]),
          ("A*\n(plan once)", [("astar_ppo", A, ""), ("hybrid", A, ""), ("astar_dwa", A, "")]),
          ("A*\n(replan 1 Hz)", [("astar_ppo", B, ""), ("hybrid", B, ""), ("astar_dwa", B, "")])]
if v2 or p1:
    A0 = load(main, seed=0)
    C = load(v2, seed=0) if v2 else {}
    Q = load(p1, seed=0) if p1 else {}
    rows = []
    rows += [("ppo", A0, "λ=10")] + ([("ppo", Q, "λ=1")] if p1 else [])
    rows += [("astar_ppo", A0, "λ=10")] + ([("astar_ppo", Q, "λ=1")] if p1 else []) \
        + ([("astar_ppo", C, "λ=10, smooth")] if v2 else [])
    rows += [("hybrid", A0, "λ=10")] + ([("hybrid", Q, "λ=1")] if p1 and any(k[0] == "hybrid" for k in Q) else []) \
        + ([("hybrid", C, "λ=10, smooth")] if v2 else [])
    blocks.append(("Reward\nablation†\n(seed 0)", rows))

ink, muted, rule = "#222222", "#6f6f6f", "#bdbdbd"
cmap = LinearSegmentedColormap.from_list("succ", ["#f7f7f7", "#c6dbef", "#4f8fc4", "#08306b"])

cw, rh = 0.78, 0.40               # cell width / height (inches)
x_grp, x_name, x0 = 0.0, 0.0, 2.6
ncol = len(LV)
x_pass = x0 + ncol * cw + 0.10
nrows = sum(len(r) for _, r in blocks)
top = 0.62
H = top + nrows * rh + len(blocks) * 0.10 + 0.95
W = x_pass + 0.55
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")

# header
for g, a, b in GROUPS:
    xa, xb = x0 + a * cw + 0.04, x0 + b * cw - 0.04
    ax.text((xa + xb) / 2, 0.14, g, ha="center", va="center", fontsize=7.5, color=muted, style="italic")
    ax.plot([xa, xb], [0.25, 0.25], color=rule, lw=0.8)
for j, n in enumerate(LVN):
    ax.text(x0 + (j + 0.5) * cw, 0.45, n, ha="center", va="center", fontsize=8.5, color=ink, fontweight="bold")
ax.text(x_pass + 0.25, 0.45, "Pass", ha="center", va="center", fontsize=8.5, color=ink, fontweight="bold")
ax.plot([0.05, W - 0.05], [top - 0.04, top - 0.04], color=ink, lw=0.9)

y = top
for bi, (title, rows) in enumerate(blocks):
    y0 = y
    for m, D, tag in rows:
        lab = NAME[m] + (f"  ({tag})" if tag else "")
        ax.text(x_name + 1.02, y + rh / 2, lab, ha="left", va="center", fontsize=8.2, color=ink)
        npass = 0
        for j, lv in enumerate(LV):
            d = D.get((m, lv))
            if d is None:
                continue
            x = x0 + j * cw
            ax.add_patch(Rectangle((x + 0.015, y + 0.015), cw - 0.03, rh - 0.03, color=cmap(d["s"]), lw=0))
            tc = "white" if d["s"] >= 0.6 else ink
            ax.text(x + cw / 2, y + rh * 0.40, f"{d['s']*100:.0f}", ha="center", va="center", fontsize=8.6,
                    color=tc, fontweight="bold" if d["ok"] else "normal")
            sub = []
            if round(d["c"] * 100) >= 1:
                sub.append(f"C{d['c']*100:.0f}")
            if round(d["t"] * 100) >= 1:
                sub.append(f"T{d['t']*100:.0f}")
            if sub:
                ax.text(x + cw / 2, y + rh * 0.77, " ".join(sub), ha="center", va="center", fontsize=5.6, color=tc)
            if d["ok"]:
                npass += 1
        ax.text(x_pass + 0.25, y + rh / 2, f"{npass}/{ncol}", ha="center", va="center", fontsize=8.6,
                color=ink, fontweight="bold" if npass == ncol else "normal")
        y += rh
    ax.text(0.08, (y0 + y) / 2, title, ha="left", va="center", fontsize=7.6, color=muted, style="italic", linespacing=1.2)
    ax.plot([0.05, W - 0.05], [y + 0.05, y + 0.05], color=rule if bi < len(blocks) - 1 else ink,
            lw=0.6 if bi < len(blocks) - 1 else 0.9)
    y += 0.10

# legend: colour bar + notes
cb_y = y + 0.12
for i in range(101):
    ax.add_patch(Rectangle((x0 + i * 0.016, cb_y), 0.016, 0.10, color=cmap(i / 100), lw=0))
ax.text(x0 - 0.06, cb_y + 0.05, "0", ha="right", va="center", fontsize=6.5, color=muted)
ax.text(x0 + 1.68, cb_y + 0.05, "100% success", ha="left", va="center", fontsize=6.5, color=muted)
ax.text(x0 + 3.0, cb_y + 0.05, "Bold = passed (success rate \u2265 80% for every training seed)",
        ha="left", va="center", fontsize=6.5, color=muted)
note = ("Cell: success rate (%), training seeds pooled (600 episodes per level, 1500 on BARN; DWA-based methods 200/500). "
        "C = collision rate, T = timeout rate (%).")
if v2 or p1:
    note += ("\n† Seed 0 only (200 episodes, 500 on BARN); not directly comparable to the rows above. "
             "λ: weight of the progress reward (original 10). smooth: + angular-velocity smoothing penalty (k = 0.02).")
ax.text(0.08, cb_y + 0.26, note, ha="left", va="top", fontsize=6.3, color=muted, linespacing=1.4)

fig.savefig(out + ".png", dpi=300)
fig.savefig(out + ".pdf")
print("saved", out + ".png", out + ".pdf")
