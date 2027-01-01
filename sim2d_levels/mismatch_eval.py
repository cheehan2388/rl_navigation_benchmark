"""
mismatch_eval.py — 「模型不準」實驗：車子／感測器跟 DWA 心裡想的不一樣時，誰退步得少？

新檔案，不改任何原本的程式。模擬器本身（sim2d.Sim）不動，只是包一層 MismatchSim：
DWA 裡面仍然用「理想的」車子模型去預演，但真正的車子照下面的「不準」去動。

一次只改一個因素（其他保持原樣），每個因素由小到大掃：
  lidar   光達雜訊：距離多加高斯誤差 σ (m)，並有一部分射線讀不到（變成 inf）
  delay   控制延遲：指令晚 k 個決策步（每步 0.2 s）才生效
  speed   車子實際只跑到指令速度的 s 倍（馬達／負載不足）
  accel   加速度上限變成原本的 a 倍（車子比較重、反應比較慢）
  wheel   真車輪速限制：|v| + 0.08|ω| ≤ 0.22（原本模擬器 v、ω 分開限制）；15 個 PPO 動作裡有 6 個做不到
  pose    定位誤差：規劃器看到的位置／方向有高斯誤差（真車靠里程計／SLAM，不會完全準）

方法：A*+DWA、A*+PPO、Hybrid，A* 每秒重算（基準表裡最強的設定），PPO 用 models2 種子 0/1/2。
用法：
  python mismatch_eval.py --quick          每格 5 回合、只用種子 0，先確認能跑（幾分鐘）
  python mismatch_eval.py                  每格 30 回合、種子 0-2（CPU 越多越快）
  python mismatch_eval.py --factors delay speed
輸出：results_mismatch/episodes.csv、summary.md、degradation.png（雜訊強度 vs 成功率）
"""

import argparse, math, os, time
from collections import deque
from multiprocessing import Pool

import numpy as np

import sim2d
from sim2d import Sim, wrap_angle, V_MAX, W_MAX, A_V, A_W
from levels import make_level
from planners2 import Pipeline2

DT, SUBSTEPS = sim2d.DT, sim2d.SUBSTEPS
L_HALF = 0.08          # 輪距 0.16 m 的一半

# 每個因素掃的強度（第一個 = 沒有誤差）
FACTORS = {
    "lidar": [(0.0, 0.0), (0.03, 0.05), (0.06, 0.10), (0.10, 0.20)],   # (σ m, 讀不到的比例)
    "delay": [0, 1, 2, 3],                                              # 決策步（×0.2 s）
    "speed": [1.0, 0.85, 0.7, 0.55],
    "accel": [1.0, 0.5, 0.25, 0.12],
    "wheel": [False, True],
    "pose":  [(0.0, 0.0), (0.03, 0.03), (0.06, 0.06), (0.10, 0.10)],   # (σ_xy m, σ_yaw rad)
}
LABEL = {"lidar": "LiDAR noise σ (m) / dropout", "delay": "control delay (s)", "speed": "achieved speed (× command)",
         "accel": "acceleration limit (× nominal)", "wheel": "real wheel-speed limit", "pose": "localisation noise σ (m / rad)"}
LEVELS = ["u15", "c1", "c2", "c3", "barn"]
METHODS = ["astar_dwa", "astar_ppo", "hybrid"]


class MismatchSim(Sim):
    def __init__(self, scene, seed, factor, value):
        super().__init__(scene, seed, "accel")
        self.factor, self.value = factor, value
        self.mrng = np.random.default_rng(seed + 12345)
        self.queue = deque()

    def scan(self):
        d = super().scan()
        if self.factor == "lidar":
            sigma, drop = self.value
            ok = np.isfinite(d)
            d[ok] = d[ok] + self.mrng.normal(0, sigma, ok.sum())
            d[self.mrng.random(d.shape) < drop] = np.inf
            d[(d < sim2d.LIDAR_MIN)] = -np.inf
        return d

    def perceived_pose(self):
        if self.factor == "pose":
            sxy, syaw = self.value
            return (self.x + self.mrng.normal(0, sxy), self.y + self.mrng.normal(0, sxy),
                    wrap_angle(self.yaw + self.mrng.normal(0, syaw)))
        return self.x, self.y, self.yaw

    def step(self, v_cmd, w_cmd):
        v_cmd = float(np.clip(v_cmd, 0.0, V_MAX)); w_cmd = float(np.clip(w_cmd, -W_MAX, W_MAX))
        if self.factor == "delay":
            self.queue.append((v_cmd, w_cmd))
            v_cmd, w_cmd = self.queue.popleft() if len(self.queue) > self.value else (0.0, 0.0)
        if self.factor == "wheel" and self.value:
            s = abs(v_cmd) + L_HALF * abs(w_cmd)
            if s > V_MAX:                                  # 等比例縮小，保持轉彎半徑不變（跟 TurtleBot3 驅動一樣）
                v_cmd, w_cmd = v_cmd * V_MAX / s, w_cmd * V_MAX / s
        ks = self.value if self.factor == "speed" else 1.0
        ka = self.value if self.factor == "accel" else 1.0
        v_cmd, w_cmd = v_cmd * ks, w_cmd * ks
        # 以下同 Sim.step，只把加速度上限乘上 ka
        h = DT / SUBSTEPS
        for _ in range(SUBSTEPS):
            self.v += float(np.clip(v_cmd - self.v, -A_V * ka * h, A_V * ka * h))
            self.w += float(np.clip(w_cmd - self.w, -A_W * ka * h, A_W * ka * h))
            self.yaw = wrap_angle(self.yaw + self.w * h)
            dx, dy = self.v * math.cos(self.yaw) * h, self.v * math.sin(self.yaw) * h
            self.x += dx; self.y += dy
            self.path_len += math.hypot(dx, dy)
            self.t += h
            self.world.advance(h, self.t, math.hypot(self.x - self.x0, self.y - self.y0))
            c = self.world.clearance(self.x, self.y)
            self.min_clear = min(self.min_clear, c)
            if c < sim2d.ROBOT_RADIUS:
                self.collided = True
                break
        self.steps += 1
        if math.hypot(self.goal[0] - self.x, self.goal[1] - self.y) < sim2d.GOAL_TOLERANCE:
            self.reached = True


_models = {}


def work(task):
    method, seed, level, ep, factor, vi = task
    value = FACTORS[factor][vi]
    model = None
    if method != "astar_dwa":
        if seed not in _models:
            import torch
            torch.set_num_threads(1)
            from animate_levels import _load
            _models[seed] = _load(f"models2/ppo_waypoint_s{seed}.zip", False)
        model = _models[seed]
    sc = make_level(level, np.random.default_rng(90000 + ep), episode=ep, ped_speed=0.8)
    sim = MismatchSim(sc, 90000 + ep, factor, value)
    pipe = Pipeline2(method, model, replan=True); pipe.reset(sc)
    err = None
    while not sim.done:
        x, y, yaw = sim.perceived_pose()
        try:
            v, w, _ = pipe.act(x, y, yaw, sim.v, sim.w, sim.scan())
        except ValueError as e:              # 例：定位誤差讓車子「跑出」A* 路徑之外，DWA 找不到參考路段
            err = str(e)[:60]
            break
        sim.step(v, w)
    out = "error" if err else ("success" if sim.reached else ("collision" if sim.collided else "timeout"))
    return dict(method=method, train_seed=seed, level=level, episode=ep, factor=factor, level_idx=vi,
                value=str(value), outcome=out, time=round(sim.t, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--factors", nargs="+", default=list(FACTORS))
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="results_mismatch")
    a = ap.parse_args()
    n = 5 if a.quick else a.episodes
    seeds = [0] if a.quick else [0, 1, 2]
    tasks = []
    for f in a.factors:
        for vi in range(len(FACTORS[f])):
            if vi == 0 and f != a.factors[0]:
                continue                                   # 「沒有誤差」只跑一次，各因素共用
            for m in METHODS:
                for s in ([0] if m == "astar_dwa" else seeds):
                    for lv in LEVELS:
                        tasks += [(m, s, lv, e, f, vi) for e in range(n)]
    os.makedirs(a.out, exist_ok=True)
    print(f"{len(tasks)} episodes on {a.workers} CPU(s)", flush=True)
    t0 = time.time()
    import pandas as pd
    with Pool(a.workers) as p:
        rows = []
        for i, r in enumerate(p.imap_unordered(work, tasks, chunksize=2), 1):
            rows.append(r)
            if i % 300 == 0:
                print(f"  {i}/{len(tasks)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(a.out, "episodes.csv"), index=False)
    summarize(d, a.out, a.factors)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out}/")


def summarize(d, out, factors):
    import pandas as pd
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base = d[d.level_idx == 0]
    lines = ["# Model-mismatch sweep (A* replan 1 Hz)", "", "Success % over levels " + ", ".join(LEVELS) + ".", ""]
    fig, axs = plt.subplots(1, len(factors), figsize=(4.2 * len(factors), 3.8), squeeze=False)
    names = {"astar_dwa": "A*+DWA", "astar_ppo": "A*+PPO", "hybrid": "Hybrid"}
    for ax, f in zip(axs[0], factors):
        lines += [f"## {LABEL[f]}", "", "| strength | " + " | ".join(names[m] for m in METHODS) + " |", "|---" * 4 + "|"]
        xs = list(range(len(FACTORS[f])))
        for m in METHODS:
            ys = []
            for vi in xs:
                g = base if vi == 0 else d[(d.factor == f) & (d.level_idx == vi)]
                g = g[g.method == m]
                ys.append(100 * (g.outcome == "success").mean() if len(g) else np.nan)
            ax.plot(xs, ys, "o-", label=names[m])
        for vi in xs:
            cells = []
            for m in METHODS:
                g = base if vi == 0 else d[(d.factor == f) & (d.level_idx == vi)]
                g = g[g.method == m]
                cells.append(f"{100 * (g.outcome == 'success').mean():.0f}" if len(g) else "—")
            lines.append(f"| {FACTORS[f][vi]} | " + " | ".join(cells) + " |")
        lines.append("")
        ax.set_xticks(xs); ax.set_xticklabels([str(v) for v in FACTORS[f]], fontsize=8, rotation=20)
        ax.set_title(LABEL[f], fontsize=10); ax.set_ylim(-3, 103); ax.set_ylabel("success %"); ax.grid(alpha=0.3)
    axs[0][0].legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "degradation.png"), dpi=150)
    open(os.path.join(out, "summary.md"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
