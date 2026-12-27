"""Collision demos: Curiosity (beta=0.01) and Subgoal A*+PPO (plan once) on C1, C2, C3b, C4b. One 10 s video per method."""
import math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.dont_write_bytecode = True; os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools_out"), exist_ok=True)
os.chdir(os.path.dirname(HERE))
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Circle, Rectangle
from sim2d import Sim
from levels import make_level
from planners2 import Pipeline2
from animate_levels import _load
from nav2d_env import ROBOT_RADIUS, DT
from eval_revisit import RevisitPPO
from stable_baselines3 import PPO

WHICH = os.environ["WHICH"]
TITLE = {"cur": "Curiosity  (revisit penalty, β = 0.01)", "astar": "Subgoal  (A* + PPO, plan once)"}[WHICH]
LEVELS = [("c1", "C1  winding corridor, 180° turn"), ("c2", "C2  pop-up obstacle"),
          ("c3b", "C3b  head-on pedestrian 0.8 m/s"), ("c4b", "C4b  crossing pedestrian 0.8 m/s")]
cur_model = PPO.load("models_revisit_b0.01/ppo_goal_s0.zip", device="cpu")
wp_model = _load("models2/ppo_waypoint_s0.zip", False)

# episode per level: first seed-0 collision of THIS method (C2 for curiosity: same episode as A*, it never collides there)
cur = pd.read_csv("results_revisit/episodes.csv"); cur = cur[(cur.method == "revisit_b0.01") & (cur.train_seed == 0)]
ast = pd.read_csv("results_all_planonce/episodes.csv"); ast = ast[(ast.method == "astar_ppo") & (ast.train_seed == 0)]
df = cur if WHICH == "cur" else ast


def pick(lv):
    c = df[(df.level == lv) & (df.outcome == "collision")]
    if WHICH == "astar" and lv == "c1":
        c = c[c.end_x > 3.0]                     # the typical A* C1 crash: cutting the 180° corner at the wall tip
    c = c.episode
    if len(c):
        return int(c.min())
    return int(ast[(ast.level == lv) & (ast.outcome == "collision")].episode.min())


def simulate(lv):
    ep = pick(lv)
    sc = make_level(lv, np.random.default_rng(90000 + ep), episode=ep, ped_speed=0.8)
    pipe = RevisitPPO(cur_model) if WHICH == "cur" else Pipeline2("astar_ppo", wp_model)
    sim = Sim(sc, 90000 + ep, "accel"); pipe.reset(sc)
    fr = []

    def snap():
        obs = [(o.x, o.y, o.r) for o in sim.world.obstacles if o.active]
        P = pipe.path.pts.copy() if WHICH == "astar" else None
        return (sim.t, sim.x, sim.y, sim.yaw, obs, P)
    while not sim.done:
        v, w, _ = pipe.act(sim.x, sim.y, sim.yaw, sim.v, sim.w, sim.scan())
        fr.append(snap()); sim.step(v, w)
    fr.append(snap())
    out = "success" if sim.reached else ("collision" if sim.collided else "timeout")
    print(lv, ep, out, round(sim.t, 1), flush=True)
    return dict(scene=sc, frames=fr, outcome=out, T=sim.t, ep=ep)


runs = [simulate(lv) for lv, _ in LEVELS]
COL = {"success": "#2E8B3E", "collision": "#C0392B", "timeout": "#7D3C98"}
fps = 15
T = max(r["T"] for r in runs)
speed = T / 9.0
fig, axs = plt.subplots(2, 2, figsize=(19.2, 10.8), dpi=100)
fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.03, wspace=0.05, hspace=0.16)
fig.suptitle(TITLE + f"   ·   ×{speed:.1f} speed", fontsize=22, y=0.965)
fig.text(0.5, 0.905, "orange = obstacle / pedestrian" + ("      grey dashed = A* path, computed once at the start" if WHICH == "astar" else ""),
         fontsize=12.5, color="0.35", ha="center")
art = []
for ax, r, (lv, lab) in zip(axs.flat, runs, LEVELS):
    sc = r["scene"]
    xs, ys = [], []
    for cx, cy, sx, sy in sc["walls"]:
        ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color="0.3", lw=0))
        xs += [cx - sx / 2, cx + sx / 2]; ys += [cy - sy / 2, cy + sy / 2]
    ax.set_xlim(min(xs) - 0.1, max(xs) + 0.1); ax.set_ylim(min(ys) - 0.1, max(ys) + 0.1)
    ax.plot(*sc["start"][:2], "ko", ms=6); ax.plot(*sc["goal"], "*", color="#D9761E", ms=18, mec="k", zorder=7)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{lab}   (episode {r['ep']})", fontsize=15)
    path, = ax.plot([], [], "--", color="0.55", lw=1.5, zorder=2)
    trail, = ax.plot([], [], "-", color="#1F4E8C", lw=1.8, zorder=3)
    body = Circle((0, 0), ROBOT_RADIUS, color="#1F4E8C", zorder=5); ax.add_patch(body)
    head, = ax.plot([], [], "k-", lw=2, zorder=6)
    peds = [Circle((-99, -99), 0.1, color="tab:orange", zorder=4) for _ in range(6)]
    for p in peds:
        ax.add_patch(p)
    bb = dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5)
    txt = ax.text(0.03, 0.06, "", transform=ax.transAxes, fontsize=12, family="monospace", va="bottom", ha="left", zorder=8, bbox=bb)
    res = ax.text(0.97, 0.06, "", transform=ax.transAxes, fontsize=14, ha="right", va="bottom", weight="bold", zorder=8)
    hit, = ax.plot([], [], "x", color="#C0392B", ms=22, mew=4, zorder=9)
    art.append((r, path, trail, body, head, peds, txt, res, hit))
n = int(T / (speed / fps)) + 1 + fps


def upd(k):
    t = k * speed / fps
    for r, path, trail, body, head, peds, txt, res, hit in art:
        fr = r["frames"]; j = min(int(round(t / DT)), len(fr) - 1)
        ft, x, y, yaw, obs, P = fr[j]
        if P is not None:
            path.set_data(P[:, 0], P[:, 1])
        trail.set_data([f[1] for f in fr[:j + 1]], [f[2] for f in fr[:j + 1]])
        body.center = (x, y); head.set_data([x, x + .22 * math.cos(yaw)], [y, y + .22 * math.sin(yaw)])
        for p, o in zip(peds, obs + [(-99, -99, 0.1)] * 6):
            p.center = (o[0], o[1]); p.set_radius(o[2])
        txt.set_text(f"t = {ft:5.1f} s")
        if j == len(fr) - 1:
            res.set_text(r["outcome"].upper()); res.set_color(COL[r["outcome"]]); body.set_color(COL[r["outcome"]])
            if r["outcome"] == "collision":
                hit.set_data([x], [y])
    return []


out = f"tools_out/collision_{dict(cur='curiosity', astar='astar')[WHICH]}_10s.mp4"
animation.FuncAnimation(fig, upd, frames=n, interval=1000 / fps).save(
    out, writer=animation.FFMpegWriter(fps=fps, bitrate=4000, extra_args=["-pix_fmt", "yuv420p"]))
print("saved", out)
