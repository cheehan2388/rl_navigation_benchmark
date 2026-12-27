"""PPO per-level matrix from eval_levels.py output -> PNG (1280x720) + markdown."""
import sys, json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

csv, png, md, clips = sys.argv[1:5]
d = pd.read_csv(csv)
d = d[d.method == "ppo"]
d["train_seed"] = d.train_seed.astype(int)
clip = json.load(open(clips))
LV = ["u05", "u15", "u25", "c1", "c2", "c3", "c4", "barn", "c3b", "c4b"]
NAME = {"u05": "U-trap 0.5 m", "u15": "U-trap 1.5 m", "u25": "U-trap 2.5 m", "c1": "C1 winding",
        "c2": "C2 sudden obstacle", "c3": "C3 head-on ped.", "c4": "C4 crossing ped.",
        "c3b": "C3b head-on (stress)", "c4b": "C4b crossing (stress)", "barn": "BARN (50 maps)"}
rows = []
for lv in LV:
    g = d[d.level == lv]
    sr = [(g[g.train_seed == s].outcome == "success").mean() for s in (0, 1, 2)]
    n = [len(g[g.train_seed == s]) for s in (0, 1, 2)]
    vc = g.outcome.value_counts()
    rows.append(dict(level=lv, s0=sr[0], s1=sr[1], s2=sr[2], n=n[0], N=len(g),
                     succ=int(vc.get("success", 0)), coll=int(vc.get("collision", 0)), tout=int(vc.get("timeout", 0)),
                     passed=all(x >= 0.8 for x in sr), video=clip[lv]["outcome"]))
R = pd.DataFrame(rows)
npass = int(R.passed.sum())

with open(md, "w") as f:
    f.write(f"# Pure PPO (ppo_goal) on all levels\n\nPass = every training seed >= 80% success. "
            f"40 episodes per seed (BARN: 50 maps), pedestrians 0.8 m/s, exam seeds from 90000.\n\n")
    f.write("| level | seed 0 | seed 1 | seed 2 | success / collision / timeout (all seeds) | pass | video (seed 0, ep 0) |\n|---|---|---|---|---|---|---|\n")
    for r in rows:
        f.write(f"| {r['level']} | {r['s0']:.0%} | {r['s1']:.0%} | {r['s2']:.0%} | {r['succ']} / {r['coll']} / {r['tout']} of {r['N']} | "
                f"{'yes' if r['passed'] else 'no'} | {r['video']} |\n")
    f.write(f"\nPassed {npass}/10 levels ({int(R[~R.level.isin(['c3b','c4b'])].passed.sum())}/8 main levels).\n")

INK, MUT, GRID = "#1B2633", "#5A6472", "#D5DAE1"
def col(p):  # white -> blue for success rate
    a = (31, 78, 140); return tuple((255 + (c - 255) * p) / 255 for c in a)

fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1280); ax.set_ylim(720, 0); ax.axis("off")
ax.text(40, 48, "Pure PPO on all 10 levels", fontsize=24, weight="bold", color=INK, va="center")
ax.text(40, 86, f"Passed {npass}/10   ·   pass = every training seed ≥ 80% success   ·   40 episodes per seed (BARN: 50 maps)",
        fontsize=13, color=MUT, va="center")
x = [40, 300, 420, 540, 660, 1050, 1120]
hdr = ["Level", "Seed 0", "Seed 1", "Seed 2", "Success / Collision / Timeout", "Pass", "Video"]
y0, rh = 130, 52
for xi, h in zip(x, hdr):
    ax.text(xi + (50 if h.startswith("Seed") else 0), y0, h, fontsize=12.5, weight="bold", color=MUT, va="center",
            ha="center" if h.startswith("Seed") else "left")
for i, r in enumerate(rows):
    y = y0 + 34 + i * rh
    if r["level"] == "c3b":
        ax.plot([40, 1240], [y - 6, y - 6], color=INK, lw=1, ls=(0, (4, 3)))
    ax.text(x[0], y + rh / 2 - 6, NAME[r["level"]], fontsize=13.5, color=INK, va="center")
    for k, s in enumerate(("s0", "s1", "s2")):
        p = r[s]
        ax.add_patch(Rectangle((x[1 + k], y), 100, rh - 12, color=col(p), lw=0))
        ax.text(x[1 + k] + 50, y + rh / 2 - 6, f"{p:.0%}", fontsize=13.5, ha="center", va="center",
                color="white" if p > 0.55 else INK, weight="bold")
    N = r["N"]
    bx, bw = x[4], 260
    for val, c in ((r["succ"], "#2E8B3E"), (r["coll"], "#C0392B"), (r["tout"], "#7D3C98")):
        w = bw * val / N
        ax.add_patch(Rectangle((bx, y + 6), w, rh - 24, color=c, lw=0)); bx += w
    ax.text(x[4] + bw + 10, y + rh / 2 - 6, f"{r['succ']}/{r['coll']}/{r['tout']}", fontsize=11.5, color=MUT, va="center")
    ax.text(x[5] + 18, y + rh / 2 - 6, "✓" if r["passed"] else "✗", fontsize=18, va="center", ha="center",
            color="#2E8B3E" if r["passed"] else "#C0392B", weight="bold")
    v = r["video"]
    ax.text(x[6], y + rh / 2 - 6, v, fontsize=12, va="center",
            color={"success": "#2E8B3E", "collision": "#C0392B", "timeout": "#7D3C98"}[v])
yb = y0 + 34 + 10 * rh + 4
ax.text(40, yb, "Bars: green success · red collision · purple timeout (3 seeds pooled).   Video = episode shown (seed 0, ep 0).   Below dashed line: stress levels.",
        fontsize=10.5, color=MUT, va="center")
fig.savefig(png)
print(R.to_string())
