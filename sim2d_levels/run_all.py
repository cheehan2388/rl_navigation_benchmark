"""
run_all.py — 一鍵跑完「過關挑戰」：訓練全部模型 → 考全部關卡 → 產生過關表

在你的電腦上：
  python run_all.py --quick      先用很小的設定試跑（約 10–20 分鐘），確認環境裝好了
  python run_all.py              正式跑（訓練 9 個模型 + 考試，可能要好幾個小時，可以放著過夜）

可以中斷：已經訓練好的模型（models2/*.zip）會自動略過，重跑會接著做。
全部的輸出都在 results2/（正式）或 results2_quick/（試跑），跑完 Claude 會從資料夾讀取。
進度與時間記錄在 run_log.txt。
"""

import argparse
import os
import platform
import subprocess
import sys
import time


def log(msg, path):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd, logpath):
    log("執行：" + " ".join(cmd), logpath)
    t = time.time()
    # Windows 中文版終端機預設 cp950，印不出 ≥ ✅ 等符號會當掉；強制子程式用 UTF-8
    r = subprocess.run(cmd, env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
    log(f"結束（{(time.time() - t) / 60:.1f} 分鐘，代碼 {r.returncode}）", logpath)
    if r.returncode != 0:
        log("出錯了，停止。請把 run_log.txt 和終端機的錯誤訊息給 Claude 看。", logpath)
        sys.exit(r.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="小規模試跑")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--ppo-steps", type=int, default=1_000_000)
    ap.add_argument("--lstm-steps", type=int, default=1_000_000)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--barn-episodes", type=int, default=500)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)
    py = sys.executable
    if args.quick:
        args.seeds, args.ppo_steps, args.lstm_steps, args.episodes, args.barn_episodes = [0], 20_000, 10_000, 5, 10
    models = "models2_quick" if args.quick else "models2"
    out = "results2_quick" if args.quick else "results2"
    logpath = os.path.join(here, "run_log.txt")
    log(f"=== 開始（{'試跑' if args.quick else '正式'}）｜{platform.platform()}｜Python {platform.python_version()}｜CPU {os.cpu_count()} 核 ===", logpath)

    if not args.skip_train:
        for kind, steps in [("ppo_waypoint", args.ppo_steps), ("ppo_goal", args.ppo_steps), ("lstm_goal", args.lstm_steps)]:
            for s in args.seeds:
                if os.path.exists(os.path.join(models, f"{kind}_s{s}.zip")):
                    log(f"已有 {kind}_s{s}.zip，略過", logpath)
                    continue
                run([py, "train_levels.py", "--kind", kind, "--seed", str(s), "--steps", str(steps), "--out", models], logpath)

    seeds = [str(s) for s in args.seeds]
    common = ["--models", models, "--seeds", *seeds, "--episodes", str(args.episodes), "--barn-episodes", str(args.barn_episodes)]
    # 主要結果：A* 不重新規劃（跟 Hybrid 論文一樣）
    run([py, "eval_levels.py", *common, "--out", out], logpath)
    # 對照：有 A* 的方法改成每秒重新規劃（像 Nav2 預設），看結論會不會變
    run([py, "eval_levels.py", *common, "--methods", "astar_ppo", "astar_dwa", "hybrid", "--replan",
         "--out", out + "_replan"], logpath)
    # 敏感度：行人速度 0.5 與 1.2 m/s（只考行人關卡）
    for sp in ["0.5", "1.2"]:
        run([py, "eval_levels.py", *common, "--levels", "c3", "c4", "--ped-speed", sp, "--out", f"{out}_ped{sp}"], logpath)
    # 失敗分析與 PPO 定位：圖與表都在 <out>/analysis/
    run([py, "analyze_levels.py", "--main", out, "--replan", out + "_replan",
         "--ped", f"{out}_ped0.5", f"{out}_ped1.2", "--models", models], logpath)
    log(f"=== 全部完成。主要結果在 {out}/，失敗分析圖在 {out}/analysis/ ===", logpath)


if __name__ == "__main__":
    main()
