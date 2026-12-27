"""
run_reward_v2.py — 獎勵 v2（ω 平順）實驗：練 → 考 → 跟 v1 比較

改了什麼：在原本的獎勵上多扣兩項（只影響 ppo_waypoint，也就是 A*+PPO 和 Hybrid 用的模型）
  - k × |ω − 上一步 ω|          左右來回切換（扭來扭去）
  - k × |ω|（只在 |ω| > 1.0）    急轉
掃 3 個 k（0.02、0.05、0.1），看「成功率／碰撞」和「平順度」怎麼取捨。

用法（在 sim2d_levels 資料夾、conda activate nav2d 之後）：
  python run_reward_v2.py --quick     試跑（約 5 分鐘），確認能跑
  python run_reward_v2.py             正式（3 個 k × 練 1M 步 + 考 A*+PPO、Hybrid 全部關卡，約 2–3 小時）

可以中斷，重跑會接著做（練好的模型會略過，考試有續跑）。
輸出：models_v2_k<k>\、results_v2_k<k>\、results_v2_compare\（比較圖與表）
"""
import argparse
import os
import subprocess
import sys
import time


def run(cmd, logpath):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 執行：" + " ".join(cmd)
    print(line, flush=True)
    open(logpath, "a", encoding="utf-8").write(line + "\n")
    t = time.time()
    r = subprocess.run(cmd)
    msg = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 結束（{(time.time() - t) / 60:.1f} 分鐘，代碼 {r.returncode}）"
    print(msg, flush=True)
    open(logpath, "a", encoding="utf-8").write(msg + "\n")
    if r.returncode != 0:
        sys.exit("出錯了，停止。請把 run_log_v2.txt 給 Claude 看。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", nargs="+", type=float, default=[0.02, 0.05, 0.1])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--barn-episodes", type=int, default=500)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    py, log = sys.executable, "run_log_v2.txt"
    tag = ""
    if a.quick:
        a.ks, a.steps, a.episodes, a.barn_episodes, tag = [0.05], 20_000, 5, 10, "_quick"
    outs = []
    for k in a.ks:
        md, rd = f"models_v2_k{k:g}{tag}", f"results_v2_k{k:g}{tag}"
        if not os.path.exists(os.path.join(md, f"ppo_waypoint_s{a.seed}.zip")):
            run([py, "train_levels.py", "--kind", "ppo_waypoint", "--seed", str(a.seed), "--steps", str(a.steps),
                 "--w-smooth", str(k), "--w-turn", str(k), "--out", md], log)
        run([py, "eval_levels.py", "--models", md, "--seeds", str(a.seed), "--methods", "astar_ppo", "hybrid",
             "--episodes", str(a.episodes), "--barn-episodes", str(a.barn_episodes), "--out", rd], log)
        outs.append(f"{k:g}={rd}")
    run([py, "compare_reward.py", "--v1", "results2", "--seed", str(a.seed), "--v2", *outs,
         "--models", *[f"models_v2_k{k:g}{tag}" for k in a.ks], "--out", "results_v2_compare" + tag], log)
    print("全部完成：看 results_v2_compare" + tag + "\\", flush=True)


if __name__ == "__main__":
    main()
