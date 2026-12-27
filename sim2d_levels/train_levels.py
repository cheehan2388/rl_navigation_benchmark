"""
train_levels.py — 訓練第二版 PPO（給「過關挑戰」用）

三種模型（每種至少 3 個隨機種子）：
  ppo_goal      一般 PPO，目標 = 終點            → 用在「純 PPO」
  lstm_goal     PPO + LSTM（有記憶），目標 = 終點 → 用在「PPO+LSTM」
  ppo_waypoint  一般 PPO，目標 = A* 路點         → 用在「A*+PPO」和「Hybrid」

用法：
  python train_levels.py --kind ppo_goal --seed 0 --steps 1000000
  python train_levels.py --kind lstm_goal --seed 0 --steps 1000000
  python train_levels.py --kind ppo_waypoint --seed 0 --w-smooth 0.05 --w-turn 0.05 --out models_v2_k0.05   # 獎勵 v2
輸出：models2/<kind>_s<seed>.zip，訓練紀錄 models2/<kind>_s<seed>_log.csv（每回合成功與否）
"""

import argparse
import csv
import os
import time

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

from train_env2 import LevelTrainEnv

KINDS = {"ppo_goal": ("goal", False), "lstm_goal": ("goal", True), "ppo_waypoint": ("waypoint", False)}


class EpisodeLogger(BaseCallback):
    """把每一回合的結果記下來，之後用來畫學習曲線、判斷有沒有收斂。"""

    def __init__(self, path):
        super().__init__()
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["timesteps", "success", "collided", "ep_return", "ep_len", "mean_dw"])
        self.t0 = time.time()

    def _on_step(self):
        for info in self.locals["infos"]:
            ep = info.get("episode")
            if ep is not None:
                self.w.writerow([self.num_timesteps, int(info.get("is_success", False)),
                                 int(info.get("collided", False)), round(ep["r"], 2), ep["l"],
                                 round(info.get("mean_dw", 0.0), 4)])
        if self.n_calls % 2000 == 0:
            self.f.flush()
        return True

    def _on_training_end(self):
        self.f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=list(KINDS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--envs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out", default="models2")
    ap.add_argument("--w-smooth", type=float, default=0.0, help="獎勵 v2：|ω − 上一步 ω| 的懲罰係數（0 = v1）")
    ap.add_argument("--w-turn", type=float, default=0.0, help="獎勵 v2：|ω| > 1 時 |ω| 的懲罰係數（0 = v1）")
    ap.add_argument("--w-progress", type=float, default=10.0, help="前進獎勵係數（v1/v2 = 10；v3 試 1）")
    ap.add_argument("--fast-ped", type=float, default=0.0, help="每回合加一個撞擊路線行人（快速迎面／橫越）的機率；0 = 原版")
    ap.add_argument("--init", default=None, help="從這個 .zip 接著練（微調），例如 models2/ppo_goal_s0.zip")
    ap.add_argument("--overwrite", action="store_true", help="允許覆蓋已存在的模型（預設不允許）")
    args = ap.parse_args()

    # ---- 保護：不同獎勵的模型不能放同一個資料夾，也不能蓋掉已經練好的模型 ----
    if args.fast_ped > 0 and os.path.normpath(args.out) == "models2":
        raise SystemExit("--fast-ped 的模型不能存進 models2（那是原版訓練的）。請用 --out models_fastped。")
    v2 = args.w_smooth > 0 or args.w_turn > 0 or args.w_progress != 10.0
    if v2 and os.path.normpath(args.out) == "models2":
        raise SystemExit("獎勵 v2 的模型不能存進 models2（那是 v1 的）。請用 --out models_v2_k<數值>。")
    zip_path = os.path.join(args.out, f"{args.kind}_s{args.seed}.zip")
    if os.path.exists(zip_path) and not args.overwrite:
        raise SystemExit(f"{zip_path} 已存在，不覆蓋。要重練請先改 --out，或加 --overwrite。")
    cfg_path = os.path.join(args.out, "reward_config.json")
    if os.path.exists(cfg_path):
        import json
        old = json.load(open(cfg_path))
        if (old.get("w_smooth"), old.get("w_turn"), old.get("w_progress", 10.0)) != (args.w_smooth, args.w_turn, args.w_progress):
            raise SystemExit(f"{args.out} 裡的模型是用 w_smooth={old.get('w_smooth')}, w_turn={old.get('w_turn')}, "
                             f"w_progress={old.get('w_progress', 10.0)} 練的，"
                             f"跟這次設定不同。請換一個 --out 資料夾。")

    import torch
    torch.set_num_threads(1)          # 小網路在 CPU 上用 1 個執行緒反而比較快（實測快約 20%）
    target, recurrent = KINDS[args.kind]
    os.makedirs(args.out, exist_ok=True)
    name = f"{args.kind}_s{args.seed}"
    import json
    with open(cfg_path, "w") as f:          # 這個資料夾的獎勵設定（整個資料夾只能有一種）
        json.dump({"reward": "custom" if v2 else "v1", "w_smooth": args.w_smooth, "w_turn": args.w_turn,
                   "w_progress": args.w_progress, "fast_ped": args.fast_ped, "init": args.init}, f)
    vec_cls = SubprocVecEnv if args.envs > 1 else DummyVecEnv
    env = make_vec_env(LevelTrainEnv, n_envs=args.envs, seed=args.seed, env_kwargs=dict(target=target, w_smooth=args.w_smooth, w_turn=args.w_turn,
                                                                                      w_progress=args.w_progress, fast_ped=args.fast_ped), vec_env_cls=vec_cls)

    common = dict(n_steps=512, batch_size=256, learning_rate=3e-4, gamma=0.99, ent_coef=0.01, verbose=0, seed=args.seed,
                  device="cpu")
    if args.init:
        if recurrent:
            from sb3_contrib import RecurrentPPO
            model = RecurrentPPO.load(args.init, env=env, device="cpu", custom_objects=dict(seed=args.seed))
        else:
            model = PPO.load(args.init, env=env, device="cpu", custom_objects=dict(seed=args.seed))
    elif recurrent:
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO("MlpLstmPolicy", env, policy_kwargs=dict(lstm_hidden_size=64, n_lstm_layers=1), **common)
    else:
        model = PPO("MlpPolicy", env, **common)

    cbs = [EpisodeLogger(os.path.join(args.out, f"{name}_log.csv")),
           CheckpointCallback(save_freq=max(250_000 // args.envs, 1), save_path=os.path.join(args.out, f"{name}_ckpt"), name_prefix=name)]
    t = time.time()
    print(f"[{name}] 開始訓練 {args.steps:,} 步，{args.envs} 個環境", flush=True)
    model.learn(total_timesteps=args.steps, callback=cbs)
    model.save(os.path.join(args.out, name))
    env.close()
    print(f"[{name}] 完成，用時 {(time.time() - t) / 60:.1f} 分鐘 → {args.out}/{name}.zip", flush=True)


if __name__ == "__main__":
    main()
