"""
train_stack.py — 訓練「疊雷達 / 迎面直撞行人」版的 PPO（目標 = A* 路點，給 A*+PPO 和 Hybrid 用）
超參數跟 train_levels.py 的 ppo_waypoint 完全一樣（n_steps 512、batch 256、lr 3e-4、γ 0.99、ent 0.01、8 個環境）。

2 × 2 實驗：
                       訓練：原本                     訓練：多放迎面直撞行人（--headon 0.5）
  1 張雷達（--stack 1）  models2/ppo_waypoint_s*.zip    models_stack1_h0.5/
                        （已經有，不用重練）
  疊 4 張（--stack 4）   models_stack4_h0/              models_stack4_h0.5/

用法（每個設定 3 個種子）：
  python train_stack.py --stack 1 --headon 0.5 --seed 0
  python train_stack.py --stack 4 --headon 0   --seed 0
  python train_stack.py --stack 4 --headon 0.5 --seed 0
  …seed 1、2 同樣
輸出：models_stack<K>_h<p>/ppo_waypoint_s<seed>.zip 與 _log.csv（每回合成功、碰撞、回合長度）
"""

import argparse, csv, json, os, time

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

from train_env_stack import StackTrainEnv


class EpisodeLogger(BaseCallback):
    def __init__(self, path):
        super().__init__()
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["timesteps", "success", "collided", "ep_return", "ep_len"])

    def _on_step(self):
        for info in self.locals["infos"]:
            ep = info.get("episode")
            if ep is not None:
                self.w.writerow([self.num_timesteps, int(info.get("is_success", False)),
                                 int(info.get("collided", False)), round(ep["r"], 2), ep["l"]])
        if self.n_calls % 2000 == 0:
            self.f.flush()
        return True

    def _on_training_end(self):
        self.f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", type=int, required=True, help="疊幾張雷達（1 = 原本）")
    ap.add_argument("--headon", type=float, required=True, help="每回合多放一個迎面直撞行人的機率（0 = 原本）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--envs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--suffix", default="", help="輸出資料夾後綴（run_stack_all.py --quick 用 _quick，避免跟正式模型混在一起）")
    args = ap.parse_args()
    if args.stack == 1 and args.headon == 0:
        raise SystemExit("--stack 1 --headon 0 就是原本的 ppo_waypoint（models2/），不用重練。")
    import torch
    torch.set_num_threads(1)
    out = f"models_stack{args.stack}_h{args.headon:g}{args.suffix}"
    os.makedirs(out, exist_ok=True)
    name = f"ppo_waypoint_s{args.seed}"
    if os.path.exists(os.path.join(out, name + ".zip")):
        raise SystemExit(f"{out}/{name}.zip 已存在，不覆蓋。")
    json.dump(dict(stack=args.stack, headon=args.headon, target="waypoint", steps=args.steps),
              open(os.path.join(out, "config.json"), "w"))
    vec = SubprocVecEnv if args.envs > 1 else DummyVecEnv
    env = make_vec_env(StackTrainEnv, n_envs=args.envs, seed=args.seed,
                       env_kwargs=dict(stack=args.stack, headon=args.headon), vec_env_cls=vec)
    model = PPO("MlpPolicy", env, n_steps=512, batch_size=256, learning_rate=3e-4, gamma=0.99, ent_coef=0.01,
                verbose=0, seed=args.seed, device="cpu")
    t = time.time()
    print(f"[{out} {name}] 開始訓練 {args.steps:,} 步，{args.envs} 個環境", flush=True)
    model.learn(total_timesteps=args.steps, callback=[EpisodeLogger(os.path.join(out, name + "_log.csv"))])
    model.save(os.path.join(out, name))
    env.close()
    print(f"[{out} {name}] 完成，用時 {(time.time() - t) / 60:.1f} 分鐘", flush=True)


if __name__ == "__main__":
    main()
