"""Clearer training-map figure: row 1 = 4 wall families, row 2 = dynamic elements with pedestrian trails."""
import math, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch
from train_env2 import random_scene, random_walls
from planners import Pipeline

OUT = sys.argv[1]
plt.rcParams.update({"font.family": "DejaVu Sans"})
WALL, PATH, START, GOAL, OBS, PED = "#2b2b2b", "#9aa8b8", "#1f5fae", "#2e8b3e", "#e08a2c", "#c8322b"
PL = Pipeline("astar_ppo", ppo_model=None)


def tangent_at(path, p):
    d = np.hypot(path.pts[:, 0] - p[0], path.pts[:, 1] - p[1])
    i = int(np.clip(np.argmin(d), 1, len(path.pts) - 1))
    t = path.pts[i] - path.pts[i - 1]
    return t / (np.hypot(*t) + 1e-9)


def draw(ax, sc, path, title, sub, hi=None):
    for cx, cy, sx, sy in sc["walls"]:
        ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color=WALL, lw=0))
    ax.plot(path.pts[:, 0], path.pts[:, 1], "--", color=PATH, lw=1.4, zorder=1)
    for o in sc["obstacles"]:
        moving = abs(o.vx) + abs(o.vy) > 0
        hollow = o.appear is not None
        col = PED if moving else OBS
        if moving:
            T = o.stop_after if o.stop_after is not None else 6.0
            T = min(T, 6.0)
            sp = math.hypot(o.vx, o.vy)
            T = min(T, (min(3.95 - (o.x if o.vx > 0 else -o.x) if o.vx else 99, 3.95 - (o.y if o.vy > 0 else -o.y) if o.vy else 99)) / sp)
            ex, ey = o.x + o.vx * T, o.y + o.vy * T
            ax.add_patch(FancyArrowPatch((o.x, o.y), (ex, ey), arrowstyle="-|>", mutation_scale=16,
                                         color=col, lw=2.2, zorder=3))
            if o.stop_after is not None:
                ax.plot([ex], [ey], marker="s", color=col, ms=6, zorder=3)
        ax.add_patch(Circle((o.x, o.y), max(o.r, 0.28), fc="none" if hollow else col, ec=col, lw=2.2,
                            ls=":" if hollow else "-", zorder=4))
    sx_, sy_, syaw = sc["start"]
    ax.add_patch(Circle((sx_, sy_), 0.16, color=START, zorder=5))
    ax.plot([sx_, sx_ + 0.45 * math.cos(syaw)], [sy_, sy_ + 0.45 * math.sin(syaw)], color=START, lw=2.5, zorder=5)
    ax.plot(*sc["goal"], marker="*", color=GOAL, ms=19, mec="white", mew=0.8, zorder=6)
    ax.set_xlim(-4.3, 4.3); ax.set_ylim(-4.3, 4.3)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=12.5, fontweight="bold", loc="left")
    ax.text(0.0, -0.03, sub, transform=ax.transAxes, va="top", fontsize=9.5, color="#444444")


def kind_of(seed):
    return str(np.random.default_rng(seed).choice(["u", "corridor", "clutter", "open"], p=[0.35, 0.3, 0.2, 0.15]))


pool = []
for seed in range(0, 1500):
    rng = np.random.default_rng(seed)
    try:
        sc, path = random_scene(rng, PL)
    except RuntimeError:
        continue
    first = random_walls(np.random.default_rng(seed))
    if not (len(first) == len(sc["walls"]) and all(np.allclose(a, b) for a, b in zip(first, sc["walls"]))):
        continue
    pool.append((seed, kind_of(seed), sc, path))
    if len(pool) > 400:
        break

def pick(pred, used):
    for seed, k, sc, path in pool:
        if seed in used:
            continue
        if pred(k, sc, path):
            used.add(seed)
            return sc, path
    raise SystemExit("no scene")

def peds(sc):
    return [o for o in sc["obstacles"] if abs(o.vx) + abs(o.vy) > 0]
def sudden(sc):
    return [o for o in sc["obstacles"] if abs(o.vx) + abs(o.vy) == 0 and o.appear is not None]
def ped_type(o, path):
    t = tangent_at(path, (o.x, o.y)); v = np.array([o.vx, o.vy]); v = v / np.hypot(*v)
    d = float(t @ v)
    return "head" if d < -0.7 else ("cross" if abs(d) < 0.5 else "other")

used = set()
# row 1: wall families, no dynamic stuff so the walls are what you see
r1 = [pick(lambda k, sc, p: k == "u" and not sc["obstacles"] and p.length > 1.5 * math.hypot(sc["goal"][0] - sc["start"][0], sc["goal"][1] - sc["start"][1]) and len(sc["walls"]) <= 8, used),
      pick(lambda k, sc, p: k == "corridor" and not sc["obstacles"] and len([w for w in sc["walls"][4:] if max(w[2], w[3]) > 1.5]) >= 3, used),
      pick(lambda k, sc, p: k == "clutter" and not sc["obstacles"] and len(sc["walls"]) > 20, used),
      pick(lambda k, sc, p: k == "open" and not sc["obstacles"], used)]
# row 2: dynamic elements
r2 = [pick(lambda k, sc, p: k != "clutter" and len(sudden(sc)) == 1 and not peds(sc), used),
      pick(lambda k, sc, p: k != "clutter" and len(peds(sc)) == 1 and ped_type(peds(sc)[0], p) == "head" and not sudden(sc), used),
      pick(lambda k, sc, p: k != "clutter" and len(peds(sc)) == 1 and ped_type(peds(sc)[0], p) == "cross" and not sudden(sc), used),
      pick(lambda k, sc, p: k != "clutter" and len(peds(sc)) == 2 and sudden(sc) != [] , used)]

T1 = [("U-shaped trap  (35%)", "Three walls form a dead end.\ndepth 0.6–2.2 m, random rotation"),
      ("Wall segments  (30%)", "2–3 free-standing walls, 1.5–4.5 m long.\nForms corridors / gaps by chance"),
      ("Clutter  (20%)", "8–24 small blocks (0.15–0.45 m).\nThe robot has to weave between them"),
      ("Open room  (15%)", "Almost empty (0–3 small blocks).\nGoal-reaching without obstacles")]
T2 = [("Sudden obstacle  (30% of episodes)", "Orange circle (dotted) is invisible at first;\nit appears when the robot is ~1 m away"),
      ("Pedestrian, head-on", "Red arrow = walking direction; ■ = where it\nstops (50% stop after 1–5 s, others keep walking)"),
      ("Pedestrian, crossing", "Walks across the planned path\n(speed 0.2–1.0 m/s)"),
      ("Mixed: 2 pedestrians + obstacle", "Dotted red circle = pedestrian that\nappears late (50%)")]

fig, axs = plt.subplots(2, 4, figsize=(16, 9.6))
fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.10, wspace=0.10, hspace=0.30)
for j in range(4):
    draw(axs[0, j], *r1[j], T1[j][0], T1[j][1])
    draw(axs[1, j], *r2[j], T2[j][0], T2[j][1])
fig.suptitle("Training maps: a new random 8 × 8 m room every episode", fontsize=16, fontweight="bold", x=0.02, ha="left", y=0.965)
fig.text(0.02, 0.915, "Top: the four wall layouts.   Bottom: dynamic elements added on top of any layout (sudden obstacle 30%; 0–2 pedestrians).",
         fontsize=10.5, color="#444444")
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", color=START, ms=9, label="robot start (line = heading)"),
     Line2D([], [], marker="*", ls="", color=GOAL, ms=13, label="goal"),
     Line2D([], [], ls="--", color=PATH, label="A* path (walls only)"),
     Line2D([], [], marker="o", ls="", mfc="none", mec=OBS, mew=2, ms=10, label="static obstacle (appears suddenly)"),
     Line2D([], [], marker="o", ls="", mfc=PED, mec=PED, ms=10, label="pedestrian (arrow = path it walks)")]
fig.legend(handles=h, loc="lower center", ncol=5, fontsize=9.5, frameon=False, bbox_to_anchor=(0.5, 0.005))
fig.savefig(f"{OUT}/training_maps_v2.png", dpi=200)
print("ok")
