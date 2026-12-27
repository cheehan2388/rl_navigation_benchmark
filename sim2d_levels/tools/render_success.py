"""Successful runs: A*+DWA (replan) and Hybrid (replan) vs head-on small pedestrian at 0.03 m/s. Shows the A* path as it is replanned."""
import math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.dont_write_bytecode = True; os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools_out"), exist_ok=True)
os.chdir(os.path.dirname(HERE))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Circle, Rectangle
from sim2d import Sim, Obstacle
from levels import C3_WALLS, PED_R
from planners2 import Pipeline2
from animate_levels import _load
from nav2d_env import ROBOT_RADIUS, DT
PED_V, R_PED = 0.03, PED_R / 3
model = _load("models2/ppo_waypoint_s0.zip", False)
runs = []
for m, lab in (("astar_dwa", "A* + DWA  (replan every 1 s)"), ("hybrid", "Hybrid  (replan every 1 s)")):
    sc = dict(name="h", walls=C3_WALLS, start=(0.5, 0.0, 0.0), goal=(6.5, 0.0),
              obstacles=[Obstacle(6.6, 0.0, R_PED, vx=-PED_V, stop_after=6.2 / PED_V)])
    pipe = Pipeline2(m, None if m == "astar_dwa" else model, replan=True); sim = Sim(sc, 90000, "accel"); pipe.reset(sc)
    fr, dmin = [], 9.0
    while True:
        o = sim.world.obstacles[0]; dmin = min(dmin, math.hypot(o.x - sim.x, o.y - sim.y) - o.r - ROBOT_RADIUS)
        if sim.done:
            fr.append((sim.t, sim.x, sim.y, sim.yaw, "end", o.x, o.y, pipe.path.pts.copy(), dmin)); break
        v, w, mode = pipe.act(sim.x, sim.y, sim.yaw, sim.v, sim.w, sim.scan())
        fr.append((sim.t, sim.x, sim.y, sim.yaw, mode, o.x, o.y, pipe.path.pts.copy(), dmin)); sim.step(v, w)
    out = "success" if sim.reached else ("collision" if sim.collided else "timeout")
    runs.append(dict(label=lab, frames=fr, outcome=out, T=fr[-1][0])); print(lab, out, round(fr[-1][0], 1), "min gap", round(dmin, 3), flush=True)

COL = {"success": "#2E8B3E", "collision": "#C0392B", "timeout": "#7D3C98"}
speed, fps = 2.0, 15
T = max(r["T"] for r in runs)
fig, axs = plt.subplots(1, 2, figsize=(19.2, 10.8), dpi=100)
fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.08, wspace=0.05)
fig.suptitle(f"Head-on pedestrian {PED_V} m/s, diameter {2 * R_PED:.2f} m   ·   ×{speed:g} speed", fontsize=20, y=0.95)
fig.text(0.5, 0.895, "grey dashed = current A* path (recomputed every 1 s with the LiDAR hits as obstacles)     orange dots = steps driven by PPO",
         fontsize=13, color="0.35", ha="center")
art = []
for ax, r in zip(axs, runs):
    for cx, cy, sx, sy in C3_WALLS:
        ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color="0.3", lw=0))
    ax.plot(0.5, 0, "ko", ms=7); ax.plot(6.5, 0, "*", color="#D9761E", ms=20, mec="k")
    ax.set_xlim(-0.2, 7.2); ax.set_ylim(-2.6, 2.2); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(r["label"], fontsize=17)
    path, = ax.plot([], [], "--", color="0.55", lw=1.6)
    trail, = ax.plot([], [], "-", color="#1F4E8C", lw=2.2)
    pp, = ax.plot([], [], ".", color="#D9761E", ms=6)
    body = Circle((0, 0), ROBOT_RADIUS, color="#1F4E8C", zorder=5); ax.add_patch(body)
    head, = ax.plot([], [], "k-", lw=2, zorder=6)
    ped = Circle((0, 0), R_PED, color="tab:orange", zorder=4); ax.add_patch(ped)
    txt = ax.text(0.02, 0.02, "", transform=ax.transAxes, fontsize=14, family="monospace")
    res = ax.text(0.98, 0.02, "", transform=ax.transAxes, fontsize=17, ha="right", weight="bold")
    art.append((r, path, trail, pp, body, head, ped, txt, res))
n = int(T / (speed / fps)) + 1 + 3 * fps

def upd(k):
    t = k * speed / fps
    for r, path, trail, pp, body, head, ped, txt, res in art:
        fr = r["frames"]; j = min(int(round(t / DT)), len(fr) - 1)
        ft, x, y, yaw, mode, px, py, P, dmin = fr[j]
        path.set_data(P[:, 0], P[:, 1])
        trail.set_data([f[1] for f in fr[:j + 1]], [f[2] for f in fr[:j + 1]])
        q = [f for f in fr[:j + 1] if f[4] == "ppo"]; pp.set_data([f[1] for f in q], [f[2] for f in q])
        body.center = (x, y); ped.center = (px, py)
        head.set_data([x, x + .22 * math.cos(yaw)], [y, y + .22 * math.sin(yaw)])
        gap = math.hypot(px - x, py - y) - R_PED - ROBOT_RADIUS
        txt.set_text(f"t = {ft:5.1f} s   gap to person {max(gap, 0):.2f} m" + ("" if mode == "end" else f"   [{mode.upper()}]"))
        if mode == "end":
            res.set_text(f"{r['outcome'].upper()}  (closest {dmin:.2f} m)"); res.set_color(COL[r["outcome"]]); body.set_color(COL[r["outcome"]])
    return []

out = "tools_out/headon_0.03ms_success_replan.mp4"
animation.FuncAnimation(fig, upd, frames=n, interval=1000 / fps).save(
    out, writer=animation.FFMpegWriter(fps=fps, bitrate=3500, extra_args=["-pix_fmt", "yuv420p"]))
print("saved", out)
