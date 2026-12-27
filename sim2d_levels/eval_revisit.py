"""
eval_revisit.py — 用跟 eval_levels.py 一樣的考試規則，考「重複造訪懲罰」版的純 PPO。
同樣的關卡、回合、亂數種子（90000 起）、行人 0.8 m/s、120 秒上限，所以可以直接跟原本的純 PPO 比。

用法：python eval_revisit.py --betas 0.003 0.01 0.03 --out results_revisit
"""

import argparse, csv, os, time
from multiprocessing import Pool
import numpy as np

from levels import make_level
from episode2 import run_episode2
from policy2 import ACTIONS, make_obs2
from train_env_revisit import RevisitTracker

LEVELS = ["u05", "u15", "u25", "c1", "c2", "c3", "c4", "barn", "c3b", "c4b"]
_models = {}


class RevisitPPO:
    """純 PPO（目標 = 終點）+ 造訪次數的 2 個觀測。介面跟 Pipeline2 一樣（reset / act）。"""

    def __init__(self, model):
        self.model = model

    def reset(self, scene):
        self.goal = scene["goal"]
        self.last_v = self.last_w = 0.0
        self.tracker = RevisitTracker()

    def act(self, x, y, yaw, v, w, scan):
        self.tracker.update(x, y)
        obs, _ = make_obs2(scan, x, y, yaw, self.goal, self.last_v, self.last_w)
        obs = np.clip(np.concatenate([obs, np.array(self.tracker.features(x, y), np.float32)]), -1.0, 1.0)
        a, _ = self.model.predict(obs, deterministic=True)
        self.last_v, self.last_w = ACTIONS[int(a)]
        return self.last_v, self.last_w, "ppo"


def work(task):
    beta, ts, lv, i = task
    path = f"models_revisit_b{beta:g}/ppo_goal_s{ts}.zip"
    if path not in _models:
        import torch
        torch.set_num_threads(1)
        from stable_baselines3 import PPO
        _models[path] = PPO.load(path, device="cpu")
    scene = make_level(lv, np.random.default_rng(90000 + i), episode=i, ped_speed=0.8)
    r = run_episode2(scene, RevisitPPO(_models[path]), seed=90000 + i, dynamics="accel")
    return dict(method=f"revisit_b{beta:g}", train_seed=ts, level=lv, episode=i, outcome=r["outcome"],
                time=round(r["time"], 2), end_x=round(r["end_x"], 3), end_y=round(r["end_y"], 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--betas", nargs="+", type=float, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--levels", nargs="+", default=LEVELS)
    ap.add_argument("--out", default="results_revisit")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tasks = [(b, s, lv, i) for b in args.betas for s in args.seeds for lv in args.levels
             for i in range(50 if lv == "barn" else 40) if os.path.exists(f"models_revisit_b{b:g}/ppo_goal_s{s}.zip")]
    t = time.time()
    with Pool(args.workers) as pool:
        rows = list(pool.imap_unordered(work, tasks, chunksize=4))
    with open(os.path.join(args.out, "episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} episodes, {(time.time() - t) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
