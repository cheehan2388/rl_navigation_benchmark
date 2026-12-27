"""Render pure PPO (one model) on every level, one 1280x720 clip per level.
Imports the project's own code read-only; nothing in sim2d_levels is changed."""
import math, os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.dont_write_bytecode = True
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Circle, Rectangle
from animate_levels import record, LV_EN
from nav2d_env import ROBOT_RADIUS, DT

LEVELS = ["u05", "u15", "u25", "c1", "c2", "c3", "c4", "barn", "c3b", "c4b"]
OUTC = {"success": ("SUCCESS", "#2E8B3E"), "collision": ("COLLISION", "#C0392B"), "timeout": ("TIMEOUT", "#7D3C98")}


def clip(level, idx, out, models, tseed=0, episode=0, speed=6.0, fps=15):
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sc, _, frames, outcome = record("ppo", level, episode, 90_000, models, tseed, 0.8, False)
    xs = [c[0] - c[2] / 2 for c in sc["walls"]] + [c[0] + c[2] / 2 for c in sc["walls"]]
    ys = [c[1] - c[3] / 2 for c in sc["walls"]] + [c[1] + c[3] / 2 for c in sc["walls"]]
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    ax = fig.add_axes([0.03, 0.04, 0.94, 0.80])
    for cx, cy, sx, sy in sc["walls"]:
        ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color="0.3", lw=0))
    ax.plot(*sc["start"][:2], "ko", ms=6)
    ax.plot(*sc["goal"], "*", color="#D9761E", ms=18, mec="k")
    ax.set_xlim(min(xs) - .2, max(xs) + .2); ax.set_ylim(min(ys) - .2, max(ys) + .2)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    trail, = ax.plot([], [], "-", lw=2, color="#1F4E8C")
    body = Circle((0, 0), ROBOT_RADIUS, color="#1F4E8C", zorder=5); ax.add_patch(body)
    head, = ax.plot([], [], "k-", lw=2, zorder=6)
    obs = [Circle((0, 0), 0.1, color="tab:orange", alpha=.85, zorder=4) for _ in frames[0][5]]
    for c in obs:
        ax.add_patch(c)
    fig.text(0.03, 0.94, f"{idx}/10   {LV_EN[level]}", fontsize=22, weight="bold", color="#1B2633", va="center")
    fig.text(0.03, 0.885, f"Pure PPO (map-free, ppo_goal seed {tseed})  ·  episode {episode}  ·  ×{speed:g} speed  ·  ★ = goal",
             fontsize=13, color="0.35", va="center")
    tt = fig.text(0.97, 0.94, "", fontsize=16, ha="right", va="center", family="monospace", color="#1B2633")
    res = fig.text(0.97, 0.885, "", fontsize=18, ha="right", va="center", weight="bold")
    T = frames[-1][0]
    n = int(T / (speed / fps)) + 1 + 2 * fps          # hold the last frame 2 s

    def upd(k):
        t = min(k * speed / fps, T)
        j = min(int(round(t / DT)), len(frames) - 1)
        ft, x, y, yaw, mode, ob, _ = frames[j]
        trail.set_data([f[1] for f in frames[:j + 1]], [f[2] for f in frames[:j + 1]])
        body.center = (x, y)
        head.set_data([x, x + .22 * math.cos(yaw)], [y, y + .22 * math.sin(yaw)])
        for c, (ox, oy, r, act) in zip(obs, ob):
            c.center = (ox, oy); c.set_radius(r); c.set_visible(act)
        tt.set_text(f"t = {ft:5.1f} s")
        if mode == "end":
            lab, col = OUTC[outcome]
            res.set_text(lab); res.set_color(col); body.set_color(col)
        return []

    ani = animation.FuncAnimation(fig, upd, frames=n, interval=1000 / fps, blit=False)
    ani.save(out, writer=animation.FFMpegWriter(fps=fps, bitrate=2500, extra_args=["-pix_fmt", "yuv420p"]))
    plt.close(fig)
    return outcome, T


if __name__ == "__main__":
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    models = os.path.join(os.path.dirname(here), "models2")
    info = {}
    for i, lv in enumerate(LEVELS, 1):
        o, T = clip(lv, i, os.path.join(outdir, f"{i:02d}_{lv}.mp4"), models)
        info[lv] = dict(outcome=o, time=round(T, 1))
        print(lv, o, round(T, 1), flush=True)
    json.dump(info, open(os.path.join(outdir, "clips.json"), "w"), indent=1)
