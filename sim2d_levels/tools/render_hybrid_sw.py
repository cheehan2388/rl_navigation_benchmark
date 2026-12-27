"""Hybrid switch rule: 3 consecutive blocked checks (default) vs 1 check. Head-on small pedestrian, 0.3 and 0.03 m/s."""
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
R_PED = PED_R / 3
model = _load("models2/ppo_waypoint_s0.zip", False)

def run(ped_v, sw, replan):
    sc = dict(name="headon", walls=C3_WALLS, start=(0.5, 0.0, 0.0), goal=(6.5, 0.0),
              obstacles=[Obstacle(6.6, 0.0, R_PED, vx=-ped_v, stop_after=(6.6 - 0.4) / ped_v)])
    pipe = Pipeline2("hybrid", model, replan=replan, switch_n=sw); sim = Sim(sc, 90000, "accel"); pipe.reset(sc)
    fr, dmin, t_ppo = [], 9.0, None
    while True:
        o = sim.world.obstacles[0]
        gap = math.hypot(o.x - sim.x, o.y - sim.y) - o.r - ROBOT_RADIUS; dmin = min(dmin, gap)
        if sim.done:
            fr.append((sim.t, sim.x, sim.y, sim.yaw, "end", o.x, o.y)); break
        v, w, mode = pipe.act(sim.x, sim.y, sim.yaw, sim.v, sim.w, sim.scan())
        if mode == "ppo" and t_ppo is None: t_ppo = (round(sim.t, 1), round(gap, 2))
        fr.append((sim.t, sim.x, sim.y, sim.yaw, mode, o.x, o.y)); sim.step(v, w)
    out = "success" if sim.reached else ("collision" if sim.collided else "timeout")
    return dict(frames=fr, outcome=out, T=fr[-1][0], dmin=dmin, first_ppo=t_ppo,
                ppo_frac=float(np.mean([f[4] == "ppo" for f in fr[:-1]])))

summary = []
for replan in (False, True):
    for v in (0.3, 0.03):
        for sw in (3, 1):
            r = run(v, sw, replan)
            summary.append(dict(replan=replan, ped_v=v, switch_n=sw, outcome=r["outcome"], T=round(r["T"], 1),
                                min_gap=round(r["dmin"], 2), first_ppo=r["first_ppo"], ppo_frac=round(r["ppo_frac"], 2)))
            print(summary[-1], flush=True)
            if not replan: summary[-1]["_r"] = r

runs = [s for s in summary if not s["replan"]]
COL = {"success": "#2E8B3E", "collision": "#C0392B", "timeout": "#7D3C98"}
speed, fps = 3.0, 15
T = max(s["_r"]["T"] for s in runs)
fig, axs = plt.subplots(2, 2, figsize=(19.2, 10.8), dpi=100)
fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.03, wspace=0.05, hspace=0.25)
fig.suptitle(f"Hybrid switch rule, head-on pedestrian (diameter {2 * R_PED:.2f} m), A* plans once   ·   ×{speed:g} speed", fontsize=18, y=0.97)
fig.text(0.02, 0.905, "Left: switch to PPO after 3 blocked checks (0.6 s, default)     Right: switch after 1 blocked check", fontsize=14, color="0.35")
art = []
for ax, s in zip(axs.flat, runs):
    r = s["_r"]
    for cx, cy, sx, sy in C3_WALLS:
        ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color="0.3", lw=0))
    ax.plot(0.5, 0, "ko", ms=6); ax.plot(6.5, 0, "*", color="#D9761E", ms=16, mec="k")
    ax.set_xlim(-0.2, 7.2); ax.set_ylim(-2.75, 2.2); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"pedestrian {s['ped_v']} m/s  ·  switch after {s['switch_n']} check{'s' if s['switch_n'] > 1 else ''}", fontsize=15)
    trail, = ax.plot([], [], "-", color="#1F4E8C", lw=2)
    ppo_pts, = ax.plot([], [], ".", color="#D9761E", ms=5)
    body = Circle((0, 0), ROBOT_RADIUS, color="#1F4E8C", zorder=5); ax.add_patch(body)
    head, = ax.plot([], [], "k-", lw=2, zorder=6)
    ped = Circle((0, 0), R_PED, color="tab:orange", zorder=4); ax.add_patch(ped)
    txt = ax.text(0.02, 0.02, "", transform=ax.transAxes, fontsize=12, family="monospace")
    res = ax.text(0.98, 0.02, "", transform=ax.transAxes, fontsize=14, ha="right", weight="bold")
    art.append((r, trail, ppo_pts, body, head, ped, txt, res))
axs[0, 0].plot([], [], ".", color="#D9761E", ms=8, label="steps driven by PPO"); axs[0, 0].legend(loc="upper left", fontsize=11, frameon=False)
n = int(T / (speed / fps)) + 1 + 3 * fps

def upd(k):
    t = k * speed / fps
    for r, trail, ppo_pts, body, head, ped, txt, res in art:
        fr = r["frames"]; j = min(int(round(t / DT)), len(fr) - 1)
        ft, x, y, yaw, mode, px, py = fr[j]
        trail.set_data([f[1] for f in fr[:j + 1]], [f[2] for f in fr[:j + 1]])
        pp = [f for f in fr[:j + 1] if f[4] == "ppo"]
        ppo_pts.set_data([f[1] for f in pp], [f[2] for f in pp])
        body.center = (x, y); ped.center = (px, py)
        head.set_data([x, x + .22 * math.cos(yaw)], [y, y + .22 * math.sin(yaw)])
        txt.set_text(f"t = {ft:5.1f} s" + ("" if mode == "end" else f"  [{mode.upper()}]"))
        if mode == "end":
            res.set_text(r["outcome"].upper()); res.set_color(COL[r["outcome"]]); body.set_color(COL[r["outcome"]])
    return []

out = "tools_out/hybrid_switch_1_vs_3.mp4"
animation.FuncAnimation(fig, upd, frames=n, interval=1000 / fps).save(
    out, writer=animation.FFMpegWriter(fps=fps, bitrate=3500, extra_args=["-pix_fmt", "yuv420p"]))
for s in summary: s.pop("_r", None)
json.dump(summary, open("tools_out/hybrid_switch_summary.json", "w"), indent=1)
print("saved", out)
