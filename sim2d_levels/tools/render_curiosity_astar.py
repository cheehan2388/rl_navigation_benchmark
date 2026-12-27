"""Curiosity (revisit penalty beta=0.01) vs Subgoal A*+PPO (plan-once) on U0.5 / U1.5 / U2.5."""
import math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.dont_write_bytecode = True; os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools_out"), exist_ok=True)
os.chdir(os.path.dirname(HERE))
import numpy as np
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
from train_env_revisit import CELL, FREE_STEPS, CAP_STEPS
from stable_baselines3 import PPO

EP = int(os.environ.get("EP", 1))
LEVELS = [("u05", "U-trap depth 0.5 m"), ("u15", "U-trap depth 1.5 m"), ("u25", "U-trap depth 2.5 m")]
cur_model = PPO.load("models_revisit_b0.01/ppo_goal_s0.zip", device="cpu")
wp_model = _load("models2/ppo_waypoint_s0.zip", False)


def simulate(level, method):
    sc = make_level(level, np.random.default_rng(90000 + EP), episode=EP, ped_speed=0.8)
    pipe = RevisitPPO(cur_model) if method == "cur" else Pipeline2("astar_ppo", wp_model)
    sim = Sim(sc, 90000 + EP, "accel"); pipe.reset(sc)
    fr = []
    while not sim.done:
        v, w, _ = pipe.act(sim.x, sim.y, sim.yaw, sim.v, sim.w, sim.scan())
        cnt = dict(pipe.tracker.counts) if method == "cur" else None
        P = pipe.path.pts.copy() if method == "astar" else None
        fr.append((sim.t, sim.x, sim.y, sim.yaw, cnt, P)); sim.step(v, w)
    fr.append((sim.t, sim.x, sim.y, sim.yaw, fr[-1][4], fr[-1][5]))
    out = "success" if sim.reached else ("collision" if sim.collided else "timeout")
    print(level, method, out, round(sim.t, 1), flush=True)
    return dict(scene=sc, frames=fr, outcome=out, T=sim.t)


ROWS = [("cur", "Curiosity  (revisit penalty, β = 0.01)"), ("astar", "Subgoal  (A* + PPO, plan once)")]
runs = {(m, lv): simulate(lv, m) for m, _ in ROWS for lv, _ in LEVELS}

COL = {"success": "#2E8B3E", "collision": "#C0392B", "timeout": "#7D3C98"}
speed, fps = 4.0, 15
T = max(r["T"] for r in runs.values())
fig, axs = plt.subplots(2, 3, figsize=(19.2, 12.0), dpi=100)
fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.03, wspace=0.04, hspace=0.12)
fig.suptitle(f"Escaping U-traps: Curiosity vs Subgoal (A*)   ·   ×{speed:g} speed   ·   episode {EP}, training seed 0",
             fontsize=19, y=0.975)
fig.text(0.5, 0.935, "red cells = revisit count (penalised after 10 steps in a 0.3 m cell)      grey dashed = A* path, computed once at the start",
         fontsize=12.5, color="0.35", ha="center")
nx = int(8 / CELL) + 2
x0 = math.floor(-4 / CELL)
art = []
for i, (m, rlab) in enumerate(ROWS):
    for j, (lv, llab) in enumerate(LEVELS):
        ax = axs[i, j]; r = runs[(m, lv)]; sc = r["scene"]
        for cx, cy, sx, sy in sc["walls"]:
            ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color="0.3", lw=0))
        ax.plot(*sc["start"][:2], "ko", ms=6); ax.plot(*sc["goal"], "*", color="#D9761E", ms=18, mec="k", zorder=7)
        ax.set_xlim(-2.6, 2.6); ax.set_ylim(-3.6, 4.1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        if i == 0:
            ax.set_title(llab, fontsize=16)
        if j == 0:
            ax.set_ylabel(rlab, fontsize=14.5)
        heat = None
        if m == "cur":
            heat = ax.imshow(np.zeros((nx, nx)), origin="lower", cmap="Reds", vmin=0, vmax=CAP_STEPS, alpha=0.75,
                             extent=(x0 * CELL, (x0 + nx) * CELL, x0 * CELL, (x0 + nx) * CELL), zorder=1, interpolation="nearest")
        path, = ax.plot([], [], "--", color="0.55", lw=1.6, zorder=2)
        trail, = ax.plot([], [], "-", color="#1F4E8C", lw=1.8, zorder=3)
        body = Circle((0, 0), ROBOT_RADIUS, color="#1F4E8C", zorder=5); ax.add_patch(body)
        head, = ax.plot([], [], "k-", lw=2, zorder=6)
        txt = ax.text(0.03, 0.02, "", transform=ax.transAxes, fontsize=13, family="monospace", zorder=8)
        res = ax.text(0.97, 0.02, "", transform=ax.transAxes, fontsize=15, ha="right", weight="bold", zorder=8)
        art.append((m, r, heat, path, trail, body, head, txt, res))
n = int(T / (speed / fps)) + 1 + 3 * fps


def upd(k):
    t = k * speed / fps
    for m, r, heat, path, trail, body, head, txt, res in art:
        fr = r["frames"]; j = min(int(round(t / DT)), len(fr) - 1)
        ft, x, y, yaw, cnt, P = fr[j]
        if heat is not None and cnt:
            a = np.zeros((nx, nx))
            for (cx, cy), c in cnt.items():
                if 0 <= cx - x0 < nx and 0 <= cy - x0 < nx:
                    a[cy - x0, cx - x0] = max(c - FREE_STEPS, 0)
            heat.set_data(np.ma.masked_equal(a, 0))
        if P is not None:
            path.set_data(P[:, 0], P[:, 1])
        trail.set_data([f[1] for f in fr[:j + 1]], [f[2] for f in fr[:j + 1]])
        body.center = (x, y); head.set_data([x, x + .22 * math.cos(yaw)], [y, y + .22 * math.sin(yaw)])
        txt.set_text(f"t = {ft:5.1f} s")
        if j == len(fr) - 1:
            res.set_text(r["outcome"].upper()); res.set_color(COL[r["outcome"]]); body.set_color(COL[r["outcome"]])
    return []


out = "tools_out/utrap_curiosity_vs_astar.mp4"
animation.FuncAnimation(fig, upd, frames=n, interval=1000 / fps).save(
    out, writer=animation.FFMpegWriter(fps=fps, bitrate=4000, extra_args=["-pix_fmt", "yuv420p"]))
print("saved", out)
