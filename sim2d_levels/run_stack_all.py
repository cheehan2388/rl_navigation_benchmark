"""
run_stack_all.py — 一個指令跑完整個「疊雷達 × 迎面行人」2×2：先訓練 9 個模型，再考試。
已經練好的模型會跳過，所以中途關掉、重新執行會接著做。

用法（在 sim2d_levels 資料夾裡）：
  python run_stack_all.py            全部（9 個模型 × 100 萬步，然後考試）
  python run_stack_all.py --quick    每個模型只練 2 萬步、每關只考 5 回合，先確認整條流程能跑
                                     （quick 的模型存在 *_quick 資料夾，不會跟正式的混在一起）
"""

import argparse, os, subprocess, sys, time

RUNS = [(1, 0.5), (4, 0.0), (4, 0.5)]        # (疊幾張, 迎面行人機率)；(1, 0) 就是 models2 的原本模型


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    steps = "20480" if args.quick else "1000000"
    suffix = "_quick" if args.quick else ""
    t0 = time.time()
    for seed in (0, 1, 2):
        for k, h in RUNS:
            out = f"models_stack{k}_h{h:g}{suffix}"
            if os.path.exists(os.path.join(out, f"ppo_waypoint_s{seed}.zip")):
                print(f"已存在，跳過：{out} 種子 {seed}")
                continue
            print(f"\n=== 訓練 {out} 種子 {seed}（已用 {(time.time() - t0) / 60:.0f} 分鐘）===", flush=True)
            subprocess.run([sys.executable, "train_stack.py", "--stack", str(k), "--headon", str(h),
                            "--seed", str(seed), "--steps", steps, "--suffix", suffix], check=True)
        if args.quick:
            break                                   # quick：只練種子 0
    print("\n=== 考試 ===", flush=True)
    cmd = [sys.executable, "eval_stack.py"] + (["--quick", "--suffix", "_quick", "--out", "results_stack_quick"] if args.quick else [])
    subprocess.run(cmd, check=True)
    print(f"\n全部完成，用時 {(time.time() - t0) / 60:.0f} 分鐘")


if __name__ == "__main__":
    main()
