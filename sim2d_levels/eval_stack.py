"""
eval_stack.py — 考「疊雷達 / 迎面直撞行人」2 × 2 的四個設定（A*+PPO 與 Hybrid，A* 只算一次）

關卡：
  迎面小行人（直徑 0.17 m，正對車子，一路走到底）：ho0.3s、ho0.5s、ho0.8s（速度 0.3／0.5／0.8 m/s）
  迎面一般行人（直徑 0.5 m）：ho0.3
  C3b、C4b（原本的壓力關，行人 0.8 m/s）
  原本 8 關：u05 u15 u25 c1 c2 c3 c4 barn（確認其他關卡沒有變差）
每關每個種子 40 回合（BARN 50 張圖），考試亂數種子從 90000 起，跟 eval_levels.py 一樣。

Hybrid 注意：DWA 開車的時候也要把每一張雷達存進歷史，換手給 PPO 時它才有前幾張可以看。

用法：python eval_stack.py                     （四個設定都考，用全部 CPU）
      python eval_stack.py --quick             （每關 5 回合，先確認能跑）
輸出：results_stack/episodes.csv、results_stack/summary.md（過關表）
"""

import argparse, csv, math, os, time
from collections import deque
from multiprocessing import Pool

import numpy as np

from sim2d import Obstacle
from levels import make_level, C3_WALLS, PED_R
from episode2 import run_episode2
from planners2 import Pipeline2
from policy2 import ACTIONS, make_obs2
from nav2d_env import N_RAYS
from train_env_stack import build_obs

CONFIGS = {                                    # 名稱：(模型資料夾, 疊幾張)
    "1張_原本": ("models2", 1),
    "1張_迎面": ("models_stack1_h0.5", 1),
    "4張_原本": ("models_stack4_h0", 4),
    "4張_迎面": ("models_stack4_h0.5", 4),
}
HEADON = {"ho0.3s": (0.3, PED_R / 3), "ho0.5s": (0.5, PED_R / 3), "ho0.8s": (0.8, PED_R / 3), "ho0.3": (0.3, PED_R)}
LEVELS = list(HEADON) + ["c3b", "c4b", "u05", "u15", "u25", "c1", "c2", "c3", "c4", "barn"]
METHODS = ["astar_ppo", "hybrid"]


def make_scene(level, ep):
    rng = np.random.default_rng(90000 + ep)
    if level in HEADON:
        v, r = HEADON[level]
        sy, yaw, dy = rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), rng.uniform(-0.05, 0.05)
        return dict(name=level, walls=C3_WALLS, start=(0.5, sy, yaw), goal=(6.5, 0.0),
                    obstacles=[Obstacle(6.6, sy + dy, r, vx=-v, stop_after=6.2 / v)])
    return make_level(level, rng, episode=ep, ped_speed=0.8)


class StackPPO:
    """PPO 局部規劃器，觀測 = 最近 K 張雷達 + 4 個數字。歷史由 StackPipeline 每一步更新。"""

    def __init__(self, model, k):
        self.model, self.k = model, k
        self.reset()

    def reset(self):
        self.last_v = self.last_w = 0.0
        self.hist = deque(maxlen=self.k)

    def push(self, sectors):
        if not self.hist:
            self.hist.extend([sectors] * self.k)
        else:
            self.hist.append(sectors)

    def act(self, x, y, yaw, scan, target):
        base, _ = make_obs2(scan, x, y, yaw, target, self.last_v, self.last_w)
        a, _ = self.model.predict(build_obs(self.hist, np.clip(base, -1.0, 1.0)), deterministic=True)
        return ACTIONS[int(a)]


class StackPipeline(Pipeline2):
    def __init__(self, method, model, k):
        super().__init__(method, None)
        self.ppo = StackPPO(model, k)

    def act(self, x, y, yaw, v, w, scan):
        base, _ = make_obs2(scan, x, y, yaw, (x + 1.0, y), 0.0, 0.0)    # 只取 24 格雷達（跟目標無關）
        self.ppo.push(np.clip(base[:N_RAYS], -1.0, 1.0))               # 不管誰在開車，每一步都存
        return super().act(x, y, yaw, v, w, scan)


_models = {}


def work(task):
    cfg, folder, k, method, ts, level, ep = task      # 資料夾放在 task 裡：Windows 的子行程看不到主行程改過的 CONFIGS
    path = os.path.join(folder, f"ppo_waypoint_s{ts}.zip")
    if path not in _models:
        import torch
        torch.set_num_threads(1)
        from stable_baselines3 import PPO
        _models[path] = PPO.load(path, device="cpu")
    pipe = StackPipeline(method, _models[path], k)
    r = run_episode2(make_scene(level, ep), pipe, seed=90000 + ep, dynamics="accel")
    return dict(config=cfg, method=method, train_seed=ts, level=level, episode=ep, outcome=r["outcome"], time=round(r["time"], 2))


def summary(rows, out):
    lines = ["# 疊雷達 × 迎面行人 2×2（A* 只算一次）", "",
             "格內：三個種子各自的成功率 %；★ = 三個都 ≥ 80%（過關）", ""]
    for method in METHODS:
        lines += [f"## {'A*+PPO' if method == 'astar_ppo' else 'Hybrid'}", "",
                  "| 關卡 | " + " | ".join(CONFIGS) + " |", "|---" * (len(CONFIGS) + 1) + "|"]
        for lv in LEVELS:
            cells = []
            for cfg in CONFIGS:
                rr = [r for r in rows if r["config"] == cfg and r["method"] == method and r["level"] == lv]
                if not rr:
                    cells.append("—"); continue
                sr = [100 * np.mean([r["outcome"] == "success" for r in rr if r["train_seed"] == s]) for s in (0, 1, 2)
                      if any(r["train_seed"] == s for r in rr)]
                cells.append("/".join(f"{x:.0f}" for x in sr) + (" ★" if sr and min(sr) >= 80 else ""))
            lines.append(f"| {lv} | " + " | ".join(cells) + " |")
        lines.append("")
    open(out, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="每關只考 5 回合（先確認能跑）")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="results_stack")
    ap.add_argument("--suffix", default="", help="新模型資料夾的後綴（--quick 測試用 _quick）；models2 不受影響")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.suffix:
        for cfg, (folder, k) in list(CONFIGS.items()):
            if folder != "models2":
                CONFIGS[cfg] = (folder + args.suffix, k)
    tasks = []
    for cfg, (folder, k) in CONFIGS.items():
        for ts in (0, 1, 2):
            if not os.path.exists(os.path.join(folder, f"ppo_waypoint_s{ts}.zip")):
                print(f"跳過 {cfg} 種子 {ts}：找不到 {folder}/ppo_waypoint_s{ts}.zip")
                continue
            for method in METHODS:
                for lv in LEVELS:
                    n = 50 if lv == "barn" else 40
                    tasks += [(cfg, folder, k, method, ts, lv, ep) for ep in range(5 if args.quick else n)]
    t = time.time()
    print(f"共 {len(tasks)} 回合，{args.workers} 個 CPU", flush=True)
    with Pool(args.workers) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(work, tasks, chunksize=4), 1):
            rows.append(r)
            if i % 500 == 0:
                print(f"  {i}/{len(tasks)}  {(time.time() - t) / 60:.1f} 分鐘", flush=True)
    with open(os.path.join(args.out, "episodes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    summary(rows, os.path.join(args.out, "summary.md"))
    print(f"完成，{(time.time() - t) / 60:.1f} 分鐘 → {args.out}/")


if __name__ == "__main__":
    main()
