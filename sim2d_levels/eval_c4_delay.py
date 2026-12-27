"""
eval_c4_delay.py — A*+DWA 的「行人晚一點才走出來」測試（C4 的變體）

C4 原本：行人出現後馬上從南牆邊往北橫越，約 1.5 秒就走進車子的路線，車子來不及「轉」，只能慢下來或停。
這個測試：行人一樣在同一個時機出現（光達看得到），但先站著不動 Δ 秒才開始走，
         也就是「碰撞（交會）晚 Δ 秒」。看 A*+DWA 在不同 Δ 下是否還能安全通過、怎麼反應。
         （房間只有 3 m 寬、行人本來就貼著南牆，不能靠「從更遠的地方出發」來延遲，所以用「先站著不動」。）

用法：
  python eval_c4_delay.py                          # Δ = 0 0.25 0.5 … 3 秒，各 100 回合，A* 規劃一次與每秒重規劃兩種
  python eval_c4_delay.py --delays 0 0.5 --n 20 --video-episode 0
輸出（--out，預設 results_c4_delay/）：episodes.csv, summary.md, c4_delay.png, c4_delay_ep<回合>.mp4（A* 規劃一次）、…_replan.mp4
"""
import argparse
import csv
import os
from multiprocessing import Pool

import numpy as np

from levels import make_level
from planners2 import Pipeline2, METHODS2
from episode2 import run_episode2


LAB = {"astar_dwa": "A*+DWA", "hybrid": "Hybrid", "astar_ppo": "A*+PPO", "dwa": "DWA", "ppo": "PPO", "lstm": "PPO-LSTM"}


def build(i, delay, seed0, ped_speed=0.8):
    scene = make_level("c4", np.random.default_rng(seed0 + i), episode=i, ped_speed=ped_speed)
    scene["obstacles"][0].wait = float(delay)
    return scene


def load_model(method, models, tseed):
    kind = METHODS2[method][2]
    if not kind:
        return None
    from eval_levels import _load
    return _load(os.path.join(models, f"{kind}_s{tseed}.zip"), kind == "lstm_goal")


def _task(t):
    method, models, tseed, mode, delay, i, seed0, sw = t
    scene = build(i, delay, seed0)
    pipe = Pipeline2(method, load_model(method, models, tseed), replan=(mode == "replan"), switch_n=sw)
    r = run_episode2(scene, pipe, seed=seed0 + i, dynamics="accel")
    return dict(method=method, train_seed=tseed, mode=mode, delay=delay, episode=i, outcome=r["outcome"], hit=r["hit"], timeout_kind=r["timeout_kind"],
                time=round(r["time"], 2), min_obs_clear=round(r["min_obs_clear"], 3),
                reaction_t="" if r["reaction_t"] is None else round(r["reaction_t"], 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delays", nargs="+", type=float, default=[0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])
    ap.add_argument("--video-delays", nargs="+", type=float, default=[0, 0.5, 1.0, 1.5, 2.0, 3.0], help="影片 6 格用的延遲")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--method", default="astar_dwa", help="astar_dwa / hybrid / astar_ppo …（有 PPO 的方法每個訓練種子各跑 --n 回合）")
    ap.add_argument("--models", default="models2")
    ap.add_argument("--switch-n", type=int, default=3, help="Hybrid：連續幾次路徑被擋才切到 PPO（論文 3；1 = 一被擋就切）")
    ap.add_argument("--train-seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--seed0", type=int, default=90_000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--out", default="results_c4_delay")
    ap.add_argument("--video-episode", type=int, default=0)
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    seeds = a.train_seeds if METHODS2[a.method][2] else [""]
    tasks = [(a.method, a.models, ts, m, d, i, a.seed0, a.switch_n) for ts in seeds for m in ("once", "replan") for d in a.delays for i in range(a.n)]
    with Pool(a.workers) as p:
        rows = p.map(_task, tasks, chunksize=4)
    with open(os.path.join(a.out, "episodes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- 摘要 ----
    lines = ["| A* | 行人延遲 Δ (s) | 成功 % | 碰撞 % | 逾時 % | 平均用時 (s) | 與行人最近距離 (m)，中位數 |", "|---|---|---|---|---|---|---|"]
    stats = {}
    for m in ("once", "replan"):
        for d in a.delays:
            rs = [r for r in rows if r["mode"] == m and r["delay"] == d]
            n = len(rs)
            s = sum(r["outcome"] == "success" for r in rs) / n * 100
            c = sum(r["outcome"] == "collision" for r in rs) / n * 100
            t = sum(r["outcome"] == "timeout" for r in rs) / n * 100
            tm = np.mean([r["time"] for r in rs])
            mc = np.median([r["min_obs_clear"] for r in rs])
            stats[(m, d)] = (s, c, t)
            lines.append(f"| {'規劃一次' if m == 'once' else '每秒重規劃'} | {d:g} | {s:.0f} | {c:.0f} | {t:.0f} | {tm:.1f} | {mc:.2f} |")
    open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write("\n".join(lines) + f"\n\n每格 {a.n * len(seeds)} 回合（{len(seeds)} 個訓練種子合併），亂數種子 {a.seed0}…\n")
    print("\n".join(lines))

    # ---- 圖 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    xs = np.arange(len(a.delays))
    for ax, m, ttl in zip(axs, ("once", "replan"), ("A* plans once", "A* replans at 1 Hz")):
        s = np.array([stats[(m, d)][0] for d in a.delays])
        c = np.array([stats[(m, d)][1] for d in a.delays])
        t = np.array([stats[(m, d)][2] for d in a.delays])
        ax.bar(xs, s, color="#1f5fae", label="success")
        ax.bar(xs, c, bottom=s, color="#c8322b", label="collision")
        ax.bar(xs, t, bottom=s + c, color="#9aa3ad", label="timeout")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{d:g}" for d in a.delays])
        ax.set_title(f"{LAB[a.method]}, {ttl}", fontsize=11, loc="left")
        ax.set_xlabel("pedestrian waits before walking (s)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("episodes (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"C4 crossing pedestrian, delayed — {LAB[a.method]}  (n = {a.n * len(seeds)} per bar)", fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(a.out, "c4_delay.png"), dpi=200)

    # ---- 影片：同一回合、不同延遲 ----
    if not a.no_video:
        from sim2d import Sim
        import animate_levels as AL
        from nav2d_env import DT

        def rec(delay, replan):
            scene = build(a.video_episode, delay, a.seed0)
            pipe = Pipeline2(a.method, load_model(a.method, a.models, seeds[0]), replan=replan, switch_n=a.switch_n)
            sim = Sim(scene, a.seed0 + a.video_episode, "accel")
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

        for replan in (False, True):
            ds = a.video_delays[:6]
            order = [f"Δ = +{d:g} s" for d in ds]
            recs = {lab: rec(d, replan) for lab, d in zip(order, ds)}
            print("video", "replan" if replan else "once", {k: v[3] for k, v in recs.items()}, flush=True)
            name = f"c4_delay_{a.method}{'_sw' + str(a.switch_n) if a.switch_n != 3 else ''}_ep{a.video_episode}" + ("_replan" if replan else "")
            AL.animate("c4", recs, os.path.join(a.out, name), 4.0, 15, False, order, {k: k for k in order},
                       title=f"{LAB[a.method]} ({'replan 1 Hz' if replan else 'plan once'}), C4 crossing pedestrian — pedestrian waits Δ s before walking   ×4 speed")


if __name__ == "__main__":
    main()
