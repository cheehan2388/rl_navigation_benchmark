"""
train_revisit.py — 訓練「重複造訪懲罰」版的純 PPO（目標 = 終點），超參數跟 train_levels.py 的 ppo_goal 完全一樣。

用法：python train_revisit.py --beta 0.01 --seed 0 --steps 1000000
輸出：models_revisit_b<beta>/ppo_goal_s<seed>.zip 與 _log.csv（每回合成功、碰撞、累計懲罰）
"""

import argparse, csv, json, os, time

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

from train_env_revisit import RevisitTrainEnv, FREE_STEPS, CAP_STEPS, CELL


class EpisodeLogger(BaseCallback):
    def __init__(self, path):
        super().__init__()
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["timesteps", "success", "collided", "ep_return", "ep_len", "revisit_pen"])

    def _on_step(self):
        for info in self.locals["infos"]:
            ep = info.get("episode")
            if ep is not None:
                self.w.writerow([self.num_timesteps, int(info.get("is_success", False)), int(info.get("collided", False)),
                                 round(ep["r"], 2), ep["l"], round(info.get("revisit_pen", 0.0), 3)])
        if self.n_calls % 2000 == 0:
            self.f.flush()
        return True

    def _on_training_end(self):
        self.f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beta", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--envs", type=int, default=8)
    args = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    out = f"models_revisit_b{args.beta:g}"
    os.makedirs(out, exist_ok=True)
    name = f"ppo_goal_s{args.seed}"
    if os.path.exists(os.path.join(out, name + ".zip")):
        raise SystemExit("already trained")
    json.dump(dict(beta=args.beta, cell=CELL, free_steps=FREE_STEPS, cap_steps=CAP_STEPS), open(os.path.join(out, "reward_config.json"), "w"))
    vec = SubprocVecEnv if args.envs > 1 else DummyVecEnv
    env = make_vec_env(RevisitTrainEnv, n_envs=args.envs, seed=args.seed, env_kwargs=dict(beta=args.beta), vec_env_cls=vec)
    model = PPO("MlpPolicy", env, n_steps=512, batch_size=256, learning_rate=3e-4, gamma=0.99, ent_coef=0.01,
                verbose=0, seed=args.seed, device="cpu")
    t = time.time()
    print(f"[b{args.beta:g} {name}] start {args.steps:,}", flush=True)
    model.learn(total_timesteps=args.steps, callback=[EpisodeLogger(os.path.join(out, name + "_log.csv"))])
    model.save(os.path.join(out, name))
    env.close()
    print(f"[b{args.beta:g} {name}] done {(time.time() - t) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
