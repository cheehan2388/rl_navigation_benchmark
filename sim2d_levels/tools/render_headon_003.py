"""Head-on pedestrian test: 0.3 m/s, radius 1/3 of the usual (0.25 -> 0.083 m), exactly on the robot's line.
Three A* methods, plan-once (row 1) and replan 1 Hz (row 2). Uses project code read-only."""
import math, os, sys, json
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
def scene():
    return dict(name="headon", walls=C3_WALLS, start=(0.5, 0.0, 0.0), goal=(6.5, 0.0),
                obstacles=[Obstacle(6.6, 0.0, R_PED, vx=-PED_V, stop_after=(6.6 - 0.4) / PED_V)])

METHODS = [("astar_dwa", "A* + DWA"), ("astar_ppo", "A* + PPO"), ("hybrid", "Hybrid")]
model = _load("models2/ppo_waypoint_s0.zip", False)
runs = []
for replan in (False, True):
    for m, lab in METHODS:
        sc = scene(); pipe = Pipeline2(m, None if m == "astar_dwa" else model, replan=replan)
        sim = Sim(sc, 90000, "accel"); pipe.reset(sc)
        fr, dmin = [], 9.0
        while True:
            o = sim.world.obstacles[0]
            dmin = min(dmin, math.hypot(o.x - sim.x, o.y - sim.y) - o.r - ROBOT_RADIUS)
            if sim.done:
                fr.append((sim.t, sim.x, sim.y, sim.yaw, "end", o.x, o.y)); break
            v, w, mode = pipe.act(sim.x, sim.y, sim.yaw, sim.v, sim.w, sim.scan())
            fr.append((sim.t, sim.x, sim.y, sim.yaw, mode, o.x, o.y)); sim.step(v, w)
        out = "success" if sim.reached else ("collision" if sim.collided else "timeout")
        runs.append(dict(label=lab, replan=replan, frames=fr, outcome=out, T=fr[-1][0], dmin=dmin,
                         ppo_frac=float(np.mean([f[4] == "ppo" for f in fr[:-1]]))))
        print(lab, "replan" if replan else "plan-once", out, round(fr[-1][0], 1), "s  min gap", round(dmin, 2), "m  ppo frac", round(runs[-1]["ppo_frac"], 2), flush=True)

COL = {"success": "#2E8B3E", "collision": "#C0392B", "timeout": "#7D3C98"}
speed, fps = 3.0, 15
T = max(r["T"] for r in runs)
fig, axs = plt.subplots(2, 3, figsize=(19.2, 10.8), dpi=100)
fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.03, wspace=0.05, hspace=0.25)
fig.suptitle(f"Head-on pedestrian: {PED_V} m/s, diameter {2 * R_PED:.2f} m (1/3 of usual), exactly on the robot's line   ·   ×{speed:g} speed",
             fontsize=18, y=0.97)
fig.text(0.02, 0.905, "Row 1: A* plans once     Row 2: A* replans every 1 s", fontsize=14, color="0.35")
art = []
for ax, r in zip(axs.flat, runs):
    for cx, cy, sx, sy in C3_WALLS:
        ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color="0.3", lw=0))
    ax.plot(0.5, 0, "ko", ms=6); ax.plot(6.5, 0, "*", color="#D9761E", ms=16, mec="k")
    ax.set_xlim(-0.2, 7.2); ax.set_ylim(-2.75, 2.2); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{r['label']}  ({'replan' if r['replan'] else 'plan-once'})", fontsize=15)
    trail, = ax.plot([], [], "-", color="#1F4E8C", lw=2)
    body = Circle((0, 0), ROBOT_RADIUS, color="#1F4E8C", zorder=5); ax.add_patch(body)
    head, = ax.plot([], [], "k-", lw=2, zorder=6)
    ped = Circle((0, 0), R_PED, color="tab:orange", zorder=4); ax.add_patch(ped)
    ptrail, = ax.plot([], [], ":", color="tab:orange", lw=1.5)
    txt = ax.text(0.02, 0.02, "", transform=ax.transAxes, fontsize=12, family="monospace")
    res = ax.text(0.98, 0.02, "", transform=ax.transAxes, fontsize=14, ha="right", weight="bold")
    art.append((r, trail, body, head, ped, ptrail, txt, res))
n = int(T / (speed / fps)) + 1 + 3 * fps

def upd(k):
    t = k * speed / fps
    for r, trail, body, head, ped, ptrail, txt, res in art:
        fr = r["frames"]; j = min(int(round(t / DT)), len(fr) - 1)
        ft, x, y, yaw, mode, px, py = fr[j]
        trail.set_data([f[1] for f in fr[:j + 1]], [f[2] for f in fr[:j + 1]])
        ptrail.set_data([f[5] for f in fr[:j + 1]], [f[6] for f in fr[:j + 1]])
        body.center = (x, y); ped.center = (px, py)
        head.set_data([x, x + .22 * math.cos(yaw)], [y, y + .22 * math.sin(yaw)])
        ctrl = "" if r["label"] != "Hybrid" or mode == "end" else f"  [{mode.upper()}]"
        txt.set_text(f"t = {ft:5.1f} s{ctrl}")
        if mode == "end":
            res.set_text(r["outcome"].upper()); res.set_color(COL[r["outcome"]]); body.set_color(COL[r["outcome"]])
    return []

out = "tools_out/headon_0.03ms_small_ped.mp4"
animation.FuncAnimation(fig, upd, frames=n, interval=1000 / fps).save(
    out, writer=animation.FFMpegWriter(fps=fps, bitrate=3500, extra_args=["-pix_fmt", "yuv420p"]))
json.dump([{k: v for k, v in r.items() if k != "frames"} for r in runs], open("tools_out/headon_0.03ms_summary.json", "w"), indent=1)
print("saved", out)
