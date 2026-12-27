import csv, math, sys
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if "NotoSansCJK" in f.replace(" ", "") or "Noto Sans CJK" in f: fm.fontManager.addfont(f)
plt.rcParams["font.family"] = ["Noto Sans CJK TC", "Microsoft JhengHei", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

main, replan, out = sys.argv[1], sys.argv[2], sys.argv[3]
v2 = sys.argv[4] if len(sys.argv) > 4 else None       # 選填：獎勵 v2 的 episodes.csv（只練種子 0）
v2_label = sys.argv[5] if len(sys.argv) > 5 else "v2"
LV = ["u05","u15","u25","c1","c2","c3","c4","barn"]
LVN = ["U 0.5 m","U 1.5 m","U 2.5 m","C1\n蜿蜒","C2\n突現障礙","C3\n迎面行人","C4\n橫越行人","BARN"]
GROUPS = [("需要全域路線", 0, 3), ("窄彎", 3, 4), ("動態障礙", 4, 7), ("沒看過的地圖", 7, 8)]
NAME = {"ppo":"PPO","lstm":"PPO+LSTM","astar_ppo":"A*+PPO","hybrid":"Hybrid","astar_dwa":"A*+DWA","dwa":"DWA"}

def wilson_lo(k, n, z=1.96):
    if n == 0: return 0
    p = k/n; d = 1+z*z/n
    return (p+z*z/(2*n))/d - z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d

def load(path, seed=None):
    S = defaultdict(lambda: defaultdict(lambda: [0,0,0,0]))   # [n, succ, coll, timeout] per (m,lv) per seed
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if seed is not None and r["train_seed"] not in (str(seed), ""):
            continue
        c = S[(r["method"], r["level"])][r["train_seed"]]
        c[0] += 1; c[1] += r["outcome"]=="success"; c[2] += r["outcome"]=="collision"; c[3] += r["outcome"]=="timeout"
    res = {}
    for key, seeds in S.items():
        tot = np.sum(list(seeds.values()), axis=0)
        ok = all(s[1] / s[0] >= 0.8 for s in seeds.values())
        res[key] = dict(s=tot[1]/tot[0], c=tot[2]/tot[0], t=tot[3]/tot[0], ok=ok)
    return res

A, B = load(main), load(replan)
rows = [("ppo",A,""),("lstm",A,""),("dwa",A,""),None,
        ("astar_ppo",A,""),("hybrid",A,""),("astar_dwa",A,""),None,
        ("astar_ppo",B,"重新規劃"),("hybrid",B,"重新規劃"),("astar_dwa",B,"重新規劃")]
sections = ["沒有地圖", "有 A*（只在出發時規劃一次）", "有 A*（每秒重新規劃，像 Nav2）"]
if v2:
    A0, C = load(main, seed=0), load(v2, seed=0)
    rows += [None, ("astar_ppo",A0,"獎勵 v1"), ("astar_ppo",C,"獎勵 " + v2_label),
             ("hybrid",A0,"獎勵 v1"), ("hybrid",C,"獎勵 " + v2_label)]
    sections.append("ω 平順獎勵：只比種子 0（A* 只規劃一次）")

ink, muted, line = "#1d2430", "#6b7380", "#d9dcd6"
cmap = plt.get_cmap("Greens")
cw, rh, lw_, gap = 1.0, 0.62, 2.9, 0.55
nrow = sum(1 for r in rows if r) ; ngap = rows.count(None)
H = nrow*rh + (ngap+1)*gap + 2.0
fig = plt.figure(figsize=(13.5, H*0.98)); ax = fig.add_axes([0,0,1,1])
W = lw_ + len(LV)*cw + 1.0
ax.set_xlim(-0.2, W+0.1); ax.set_ylim(H, 0); ax.axis("off")

# 欄群組與欄名
y = 0.15
for g, a, b in GROUPS:
    x0, x1 = lw_ + a*cw + .04, lw_ + b*cw - .04
    ax.plot([x0, x1], [y+.18, y+.18], color=muted, lw=1)
    ax.text((x0+x1)/2, y+.08, g, ha="center", va="bottom", fontsize=9.5, color=muted)
for j, n in enumerate(LVN):
    ax.text(lw_ + (j+.5)*cw, y+.68, n, ha="center", va="center", fontsize=10.5, color=ink, fontweight="bold", linespacing=1.1)
ax.text(lw_ + len(LV)*cw + .5, y+.68, "過關", ha="center", va="center", fontsize=10.5, color=ink, fontweight="bold")
y = 1.1

si = 0
ax.text(0, y+gap*.55, sections[si], fontsize=11, color=ink, fontweight="bold", va="center"); y += gap
for r in rows:
    if r is None:
        si += 1
        ax.text(0, y+gap*.55, sections[si], fontsize=11, color=ink, fontweight="bold", va="center"); y += gap
        continue
    m, D, tag = r
    lab = NAME[m] if tag in ("", "重新規劃") else NAME[m] + "  " + tag
    ax.text(0.1, y+rh/2, lab, fontsize=11.5 if tag in ("", "重新規劃") else 10, va="center", color=ink, fontweight="bold")
    npass = 0
    for j, lv in enumerate(LV):
        d = D.get((m, lv))
        x = lw_ + j*cw
        if d is None: continue
        col = cmap(0.08 + 0.72*d["s"])
        ax.add_patch(Rectangle((x+.03, y+.03), cw-.06, rh-.06, color=col, lw=0))
        txtc = "white" if d["s"] >= .75 else ink
        ax.text(x+cw/2, y+rh*.40, f"{d['s']*100:.0f}%", ha="center", va="center", fontsize=12.5, color=txtc, fontweight="bold")
        sub = []
        if round(d['c']*100) >= 1: sub.append(f"撞 {d['c']*100:.0f}%")
        if round(d['t']*100) >= 1: sub.append(f"卡 {d['t']*100:.0f}%")
        if sub:
            ax.text(x+cw/2, y+rh*.76, "  ".join(sub), ha="center", va="center", fontsize=7.8, color=txtc)
        if d["ok"]:
            npass += 1
            ax.text(x+cw-.09, y+.13, "✓", ha="right", va="center", fontsize=10, color=txtc, fontweight="bold")
    full = npass == len(LV)
    ax.text(lw_ + len(LV)*cw + .5, y+rh/2, f"{npass}/8", ha="center", va="center", fontsize=13, fontweight="bold",
            color="#1a7f37" if full else ink)
    y += rh

ax.text(0, H-.55, "格內大字 = 成功率（3 個訓練種子合併，每關 600 回合、BARN 1500 回合；DWA 類不用訓練，200／500 回合）；小字：撞 = 碰撞率、卡 = 逾時率。"
        "✓ = 過關（每個種子的成功率 ≥ 80%）。\n最下面一組只用種子 0（200 回合，BARN 500），所以跟上面不能直接比。", fontsize=8.8, color=muted)
fig.savefig(out, dpi=170)
