"""
animate_levels.py — 把 6 種方法在同一關、同一回合的行車過程做成動畫（MP4 / GIF）

用法：
  python animate_levels.py                       # 全部關卡，回合 0，種子 0 模型
  python animate_levels.py --levels u15 c2 --episode 3 --speed 4
  自訂 6 格（標題=方法@模型資料夾，加 @replan 表示 A* 每秒重新規劃）：
  python animate_levels.py --levels c1 --variants "A*+PPO v1=astar_ppo@models2" "A*+PPO v2=astar_ppo@models_v2_k0.02" ...
輸出：anim/<關卡>_ep<回合>.mp4（加 --gif 另存 GIF）

畫面：2×3 格，每格一種方法。黑線 = 牆，灰虛線 = A* 規劃路徑，
     橘色圓 = 障礙物／行人（出現前不畫），車子 = 圓 + 車頭方向線，
     車子顏色：藍 = DWA 控制、紅 = PPO 控制。右上角顯示時間與結果。
"""
import argparse
import math
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Circle, Rectangle

from sim2d import Sim
from levels import make_level, LEVELS, LEVEL_NAMES
from planners2 import METHODS2, Pipeline2
from nav2d_env import ROBOT_RADIUS, DT
from eval_levels import _load

ORDER = ["ppo", "lstm", "astar_ppo", "dwa", "astar_dwa", "hybrid"]
LABEL = {"ppo": "PPO", "lstm": "PPO+LSTM", "astar_ppo": "A*+PPO", "dwa": "DWA",
         "astar_dwa": "A*+DWA", "hybrid": "Hybrid (DWA→PPO)"}
LV_EN = {"u05": "U-trap 0.5 m", "u15": "U-trap 1.5 m", "u25": "U-trap 2.5 m", "c1": "C1 winding",
         "c2": "C2 sudden obstacle", "c3": "C3 head-on pedestrian", "c4": "C4 crossing pedestrian", "c3b": "C3b head-on pedestrian (walks full length)", "c4b": "C4b crossing pedestrian (collision course)",
         "barn": "BARN"}


def record(method, level, episode, seed0, models, tseed, ped_speed, replan):
    kind = METHODS2[method][2]
    model = _load(os.path.join(models, f"{kind}_s{tseed}.zip"), kind == "lstm_goal") if kind else None
    scene = make_level(level, np.random.default_rng(seed0 + episode), episode=episode, ped_speed=ped_speed)
    pipe = Pipeline2(method, model, replan=replan)
    sim = Sim(scene, seed0 + episode, "accel")
    pipe.reset(scene)
    path = None if getattr(pipe, "path", None) is None else pipe.path.pts.copy()
    frames = []
    while True:
        obs = [(o.x, o.y, o.r, o.active) for o in sim.world.obstacles]
        if sim.done:
            frames.append((sim.t, sim.x, sim.y, sim.yaw, "end", obs, sim.w))
            break
        v, w, mode = pipe.act(sim.x, sim.y, sim.yaw, sim.v, sim.w, sim.scan())
        frames.append((sim.t, sim.x, sim.y, sim.yaw, mode, obs, sim.w))
        sim.step(v, w)
    outcome = "success" if sim.reached else ("collision" if sim.collided else "timeout")
    return scene, path, frames, outcome


def animate(level, recs, out, speed, fps, gif, order=None, labels=None, title=None, grid=(2, 3)):
    order = order or ORDER
    labels = labels or LABEL
    scene = next(recs[m][0] for m in order if recs.get(m) is not None)
    xs = [c[0] - c[2] / 2 for c in scene["walls"]] + [c[0] + c[2] / 2 for c in scene["walls"]]
    ys = [c[1] - c[3] / 2 for c in scene["walls"]] + [c[1] + c[3] / 2 for c in scene["walls"]]
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    cell = 4.2
    nr, nc = grid
    fig, axs = plt.subplots(nr, nc, figsize=(nc * cell * min(1.6, max(0.8, w / h)), nr * cell))
    arts = {}
    for ax, m in zip(axs.flat, order):
        if recs.get(m) is None:                       # 空格（例如 Hybrid 沒有「無地圖」版本）
            ax.axis("off")
            ax.text(.5, .5, labels.get(m, ""), ha="center", va="center", fontsize=10, color="0.5", transform=ax.transAxes)
            continue
        sc, path, frames, outcome = recs[m]
        for cx, cy, sx, sy in sc["walls"]:
            ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color="0.3", lw=0))
        if path is not None:
            ax.plot(path[:, 0], path[:, 1], "--", color="0.6", lw=1)
        ax.plot(*sc["start"][:2], "ko", ms=5)
        ax.plot(*sc["goal"], "k*", ms=13)
        ax.set_xlim(min(xs) - .2, max(xs) + .2); ax.set_ylim(min(ys) - .2, max(ys) + .2)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(labels[m], fontsize=11)
        trail, = ax.plot([], [], "-", lw=1.5, color="tab:blue")
        body = Circle((0, 0), ROBOT_RADIUS, color="tab:blue", zorder=5)
        ax.add_patch(body)
        head, = ax.plot([], [], "k-", lw=1.5, zorder=6)
        obs = [Circle((0, 0), 0.1, color="tab:orange", alpha=.8, zorder=4) for _ in frames[0][5]]
        for c in obs:
            ax.add_patch(c)
        txt = ax.text(.02, .97, "", transform=ax.transAxes, va="top", fontsize=9,
                      bbox=dict(fc="white", ec="none", alpha=.8))
        arts[m] = (trail, body, head, obs, txt)
    fig.suptitle(title or f"{LV_EN[level]}  —  same episode for all 6 methods  (blue car = DWA in control, red = PPO)  ×{speed:g} speed",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .95))

    T = max(r[2][-1][0] for r in recs.values() if r is not None)
    n_frames = int(T / (speed / fps)) + 1 + fps          # 最後多停 1 秒

    def upd(k):
        t = min(k * speed / fps, T)
        out_arts = []
        for m in order:
            if recs.get(m) is None:
                continue
            _, _, frames, outcome = recs[m]
            trail, body, head, obs, txt = arts[m]
            j = min(int(round(t / DT)), len(frames) - 1)
            ft, x, y, yaw, mode, ob, wnow = frames[j]
            sdw = sum(abs(frames[i][6] - frames[i - 1][6]) for i in range(1, j + 1)) / max(j, 1)
            trail.set_data([f[1] for f in frames[:j + 1]], [f[2] for f in frames[:j + 1]])
            col = "tab:red" if mode == "ppo" else "tab:blue"
            if mode == "end":
                col = {"success": "tab:green", "collision": "black", "timeout": "tab:purple"}[outcome]
            body.center = (x, y); body.set_color(col)
            head.set_data([x, x + .2 * math.cos(yaw)], [y, y + .2 * math.sin(yaw)])
            for c, (ox, oy, r, act) in zip(obs, ob):
                c.center = (ox, oy); c.set_radius(r); c.set_visible(act)
            status = {"success": "SUCCESS", "collision": "COLLISION", "timeout": "TIMEOUT"}[outcome] if mode == "end" else ""
            txt.set_text(f"t = {ft:5.1f} s  ω = {wnow:+.2f}  avg|Δω| = {sdw:.3f}  {status}")
            txt.set_color({"SUCCESS": "green", "COLLISION": "red", "TIMEOUT": "purple"}.get(status, "black"))
            out_arts += [trail, body, head, txt, *obs]
        return out_arts

    ani = animation.FuncAnimation(fig, upd, frames=n_frames, interval=1000 / fps, blit=False)
    ani.save(out + ".mp4", writer=animation.FFMpegWriter(fps=fps, bitrate=1800))
    if gif:
        ani.save(out + ".gif", writer=animation.PillowWriter(fps=min(fps, 10)), dpi=60)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="+", default=LEVELS)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--seed0", type=int, default=90_000)
    ap.add_argument("--models", default="models2")
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--ped-speed", type=float, default=0.8)
    ap.add_argument("--replan", action="store_true")
    ap.add_argument("--speed", type=float, default=4.0, help="播放倍速")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--out", default="anim")
    ap.add_argument("--variants", nargs="+", default=None, help='6 個 "標題=方法@模型資料夾[@replan]"')
    ap.add_argument("--name", default="", help="輸出檔名後綴")
    ap.add_argument("--grid", nargs=2, type=int, default=[2, 3], help="列數 欄數")
    ap.add_argument("--title", default=None, help="影片標題（預設是 6 方法對照的標題）")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for lv in a.levels:
        if a.variants:
            order, labels, recs = [], {}, {}
            for v in a.variants:
                lab, spec = v.rsplit("=", 1)
                if spec == "none":
                    order.append(lab); labels[lab] = lab; recs[lab] = None
                    continue
                parts = spec.split("@")
                meth, md, rp = parts[0], parts[1] if len(parts) > 1 else a.models, "replan" in parts[2:]
                order.append(lab); labels[lab] = lab
                recs[lab] = record(meth, lv, a.episode, a.seed0, md, a.train_seed, a.ped_speed, rp)
        else:
            order, labels = ORDER, LABEL
            recs = {m: record(m, lv, a.episode, a.seed0, a.models, a.train_seed, a.ped_speed, a.replan) for m in ORDER}
        print(lv, {m: r[3] for m, r in recs.items() if r is not None}, flush=True)
        animate(lv, recs, os.path.join(a.out, f"{lv}_ep{a.episode}{a.name}"), a.speed, a.fps, a.gif, order, labels, title=a.title, grid=tuple(a.grid))


if __name__ == "__main__":
    main()
