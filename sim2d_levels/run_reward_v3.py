"""
run_reward_v3.py — 前進係數實驗：短視是不是因為「往前的獎勵 > 倒退」？

只練純 PPO（ppo_goal，最容易走進 U 形死路的那個），種子 0，三種獎勵：
  p10_k0.02   前進係數 10（原本）＋ ω 平順 k=0.02      ← 對照組：只有平順
  p1_k0.02    前進係數 1         ＋ ω 平順 k=0.02      ← 你的提議
  p1_k0       前進係數 1         ，不加平順            ← 看「前進係數」單獨的效果
再跟 v1（前進 10、不加平順，models2 的 ppo_goal_s0）比。

用法（sim2d_levels 資料夾、conda activate nav2d）：
  python run_reward_v3.py --quick     試跑約 5 分鐘
  python run_reward_v3.py             正式：3 個模型 × 1M 步 + 考全部關卡，約 1–1.5 小時
輸出：models_v3_<設定>\、results_v3_<設定>\、results_v3_compare\
"""
import argparse
import os
import subprocess
import sys
import time

CONFIGS = [("p10_k0.02", 10.0, 0.02), ("p1_k0.02", 1.0, 0.02), ("p1_k0", 1.0, 0.0)]


def run(cmd, log):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 執行：" + " ".join(cmd)
    print(line, flush=True)
    open(log, "a", encoding="utf-8").write(line + "\n")
    t = time.time()
    r = subprocess.run(cmd)
    msg = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 結束（{(time.time() - t) / 60:.1f} 分鐘，代碼 {r.returncode}）"
    print(msg, flush=True)
    open(log, "a", encoding="utf-8").write(msg + "\n")
    if r.returncode != 0:
        sys.exit("出錯了，停止。請把 run_log_v3.txt 給 Claude 看。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--steps", type=int, default=1_000_000)
    a = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    py, log = sys.executable, "run_log_v3.txt"
    steps, eps, barn, tag = a.steps, 200, 500, ""
    configs = CONFIGS
    if a.quick:
        steps, eps, barn, tag, configs = 20_000, 5, 10, "_quick", CONFIGS[1:2]
    v2_args, models = [], []
    for name, wp, k in configs:
        md, rd = f"models_v3_{name}{tag}", f"results_v3_{name}{tag}"
        if not os.path.exists(os.path.join(md, "ppo_goal_s0.zip")):
            run([py, "train_levels.py", "--kind", "ppo_goal", "--seed", "0", "--steps", str(steps),
                 "--w-progress", str(wp), "--w-smooth", str(k), "--w-turn", str(k), "--out", md], log)
        run([py, "eval_levels.py", "--models", md, "--seeds", "0", "--methods", "ppo",
             "--episodes", str(eps), "--barn-episodes", str(barn), "--out", rd], log)
        v2_args.append(f"{name}={rd}")
        models.append(md)
    run([py, "compare_reward.py", "--v1", "results2", "--seed", "0", "--methods", "ppo", "--kind", "ppo_goal",
         "--v2", *v2_args, "--models", *models, "--out", "results_v3_compare" + tag], log)
    print("全部完成：看 results_v3_compare" + tag + "\\", flush=True)


if __name__ == "__main__":
    main()
