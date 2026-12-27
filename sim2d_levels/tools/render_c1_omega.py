"""C1, A*+PPO plan-once, seed 0, same episode: no omega penalty vs omega penalty k=0.02. 10 s."""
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
EP = int(os.environ.get("EP", 2))
RUNS = [("models2/ppo_waypoint_s0.zip", "No ω penalty"), ("models_v2_k0.02/ppo_waypoint_s0.zip", "ω penalty  k = 0.02")]
runs = []
for path, lab in RUNS:
    m = _load(path, False)
    sc = make_level("c1", np.random.default_rng(90000 + EP), episode=EP, ped_speed=0.8)
    pipe = Pipeline2("astar_ppo", m); sim = Sim(sc, 90000 + EP, "accel"); pipe.reset(sc)
    fr = []
    while not sim.done:
        v, w, _ = pipe.act(sim.x, sim.y, sim.yaw, sim.v, sim.w, sim.scan())
        fr.append((sim.t, sim.x, sim.y, sim.yaw, w)); sim.step(v, w)
    fr.append((sim.t, sim.x, sim.y, sim.yaw, 0.0))
    out = "success" if sim.reached else ("collision" if sim.collided else "timeout")
    print(lab, out, round(sim.t, 1)); runs.append(dict(label=lab, scene=sc, frames=fr, outcome=out, T=sim.t, P=pipe.path.pts.copy()))
COL = {"success": "#2E8B3E", "collision": "#C0392B", "timeout": "#7D3C98"}
fps = 15; T = max(r["T"] for r in runs); speed = T / 9.0
fig, axs = plt.subplots(1, 2, figsize=(19.2, 10.8), dpi=100)
fig.subplots_adjust(left=0.02, right=0.98, top=0.80, bottom=0.12, wspace=0.05)
fig.suptitle(f"C1 sharp corner · A* + PPO (plan once) · ×{speed:.1f} speed · episode {EP}, seed 0", fontsize=21, y=0.95)
fig.text(0.5, 0.875, "grey dashed = A* path      red dots = sharp turn (|ω| > 1.0 rad/s)", fontsize=13, color="0.35", ha="center")
art = []
for ax, r in zip(axs, runs):
    sc = r["scene"]
    for cx, cy, sx, sy in sc["walls"]:
        ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color="0.3", lw=0))
    ax.plot(*sc["start"][:2], "ko", ms=7); ax.plot(*sc["goal"], "*", color="#D9761E", ms=20, mec="k", zorder=7)
    ax.plot(r["P"][:, 0], r["P"][:, 1], "--", color="0.55", lw=1.5, zorder=2)
    ax.set_xlim(-0.15, 4.35); ax.set_ylim(-0.15, 2.25); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(r["label"], fontsize=18)
    trail, = ax.plot([], [], "-", color="#1F4E8C", lw=2.2, zorder=3)
    sharp, = ax.plot([], [], "o", color="#C0392B", ms=5, zorder=4)
    body = Circle((0, 0), ROBOT_RADIUS, color="#1F4E8C", zorder=5); ax.add_patch(body)
    head, = ax.plot([], [], "k-", lw=2, zorder=6)
    hit, = ax.plot([], [], "x", color="#C0392B", ms=26, mew=4, zorder=9)
    txt = ax.text(0.0, -0.06, "", transform=ax.transAxes, fontsize=14, family="monospace", va="top")
    res = ax.text(1.0, -0.06, "", transform=ax.transAxes, fontsize=18, ha="right", va="top", weight="bold")
    art.append((r, trail, sharp, body, head, hit, txt, res))
n = int(T / (speed / fps)) + 1 + fps
def upd(k):
    t = k * speed / fps
    for r, trail, sharp, body, head, hit, txt, res in art:
        fr = r["frames"]; j = min(int(round(t / DT)), len(fr) - 1)
        ft, x, y, yaw, _ = fr[j]
        trail.set_data([f[1] for f in fr[:j + 1]], [f[2] for f in fr[:j + 1]])
        q = [f for f in fr[:j + 1] if abs(f[4]) > 1.0]; sharp.set_data([f[1] for f in q], [f[2] for f in q])
        body.center = (x, y); head.set_data([x, x + .22 * math.cos(yaw)], [y, y + .22 * math.sin(yaw)])
        txt.set_text(f"t = {ft:5.1f} s   sharp-turn steps: {len(q)}")
        if j == len(fr) - 1:
            res.set_text(r["outcome"].upper()); res.set_color(COL[r["outcome"]]); body.set_color(COL[r["outcome"]])
            if r["outcome"] == "collision": hit.set_data([x], [y])
    return []
out = "tools_out/c1_omega_penalty_10s.mp4"
animation.FuncAnimation(fig, upd, frames=n, interval=1000 / fps).save(out, writer=animation.FFMpegWriter(fps=fps, bitrate=4000, extra_args=["-pix_fmt", "yuv420p"]))
print("saved", out)
