"""Draw every test level (episode 0) plus 4 BARN maps -> docs figure. Usage: python tools/fig_test_levels.py OUT.png"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.dont_write_bytecode = True; os.chdir(ROOT)
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from levels import make_level

LV = [("u05", "U-trap 0.5 m"), ("u15", "U-trap 1.5 m"), ("u25", "U-trap 2.5 m"), ("c1", "C1 winding corridor"),
      ("c2", "C2 pop-up obstacle"), ("c3", "C3 head-on pedestrian"), ("c4", "C4 crossing pedestrian"),
      ("c3b", "C3b head-on (stress)"), ("c4b", "C4b crossing (stress)"),
      ("barn", "BARN map (ep 0)"), ("barn", "BARN map (ep 10)"), ("barn", "BARN map (ep 30)")]
EPS = [0] * 9 + [0, 10, 30]
fig, axs = plt.subplots(3, 4, figsize=(16, 11))
for ax, (lv, name), ep in zip(axs.flat, LV, EPS):
    sc = make_level(lv, np.random.default_rng(90000 + ep), episode=ep, ped_speed=0.8)
    xs, ys = [], []
    for cx, cy, sx, sy in sc["walls"]:
        ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color="0.25", lw=0))
        xs += [cx - sx / 2, cx + sx / 2]; ys += [cy - sy / 2, cy + sy / 2]
    for o in sc.get("obstacles", []):
        ax.add_patch(Circle((o.x, o.y), o.r, color="tab:orange", alpha=0.8))
        vx, vy = getattr(o, "vx", 0.0), getattr(o, "vy", 0.0)
        if vx or vy:
            ax.arrow(o.x, o.y, vx * 1.5, vy * 1.5, width=0.03, color="tab:red", length_includes_head=True)
    ax.plot(*sc["start"][:2], "o", color="#1f5fae", ms=8); ax.plot(*sc["goal"], "*", color="#2e8b3e", ms=16, mec="k")
    ax.set_xlim(min(xs) - 0.1, max(xs) + 0.1); ax.set_ylim(min(ys) - 0.1, max(ys) + 0.1)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(name, fontsize=12)
fig.suptitle("Test levels (blue = start, green star = goal, orange = obstacle / pedestrian, red arrow = walking direction)", fontsize=13)
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=110)
print("saved", sys.argv[1])
