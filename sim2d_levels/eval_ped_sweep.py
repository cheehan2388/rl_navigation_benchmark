"""
eval_ped_sweep.py — 行人情境（C3 迎面、C4 橫越）下，DWA 系列 vs PPO 系列：行人速度、DWA 參數、PPO 獎勵版本的影響

  python eval_ped_sweep.py --out results_ped_sweep              # 全部（行人 0.4 0.8 1.2 1.6 m/s，每格 50 回合）
  python eval_ped_sweep.py --n 10 --speeds 0.8 1.2 --out t0     # 試跑
輸出：episodes.csv, summary.md, ped_sweep.png

要比的東西（CONFIGS）：
  家族       DWA（無地圖）、A*+DWA 規劃一次 / 每秒重規劃；PPO（無地圖）、A*+PPO 規劃一次 / 重規劃；Hybrid
  DWA 參數   預演時間 1.5 s → 3.0 s；clearance 權重 β 0.4 → 1.0
  PPO 獎勵   v1（原版）、前進係數 w_p = 1、ω 平滑（k = 0.02）  ← 後兩個只有訓練種子 0
"""
import argparse
import csv
import os
from multiprocessing import Pool

import numpy as np

import dwa as D
from levels import make_level
from planners2 import Pipeline2
from episode2 import run_episode2
from eval_c4_delay import load_model

# 名稱, 家族, 方法, 模型資料夾, 訓練種子, 重規劃, DWA 預演秒數, DWA β
CONFIGS = [
    ("DWA (no map)",                "DWA",    "dwa",       None,        [""],        False, 1.5, 0.4),
    ("A*+DWA, plan once",           "DWA",    "astar_dwa", None,        [""],        False, 1.5, 0.4),
    ("A*+DWA, replan 1 Hz",         "DWA",    "astar_dwa", None,        [""],        True,  1.5, 0.4),
    ("A*+DWA, horizon 3 s",         "DWA-p",  "astar_dwa", None,        [""],        False, 3.0, 0.4),
    ("A*+DWA, clearance weight 1.0", "DWA-p", "astar_dwa", None,        [""],        False, 1.5, 1.0),
    ("PPO (no map)",                "PPO",    "ppo",       "models2",   [0, 1, 2],   False, 1.5, 0.4),
    ("A*+PPO, plan once",           "PPO",    "astar_ppo", "models2",   [0, 1, 2],   False, 1.5, 0.4),
    ("A*+PPO, replan 1 Hz",         "PPO",    "astar_ppo", "models2",   [0, 1, 2],   True,  1.5, 0.4),
    ("Hybrid, plan once",           "Hybrid", "hybrid",    "models2",   [0, 1, 2],   False, 1.5, 0.4),
    ("PPO, progress weight 1",      "PPO-r",  "ppo",       "MODELS_P1", [0],         False, 1.5, 0.4),
    ("A*+PPO, progress weight 1",   "PPO-r",  "astar_ppo", "MODELS_P1", [0],         False, 1.5, 0.4),
    ("A*+PPO, smooth turning",      "PPO-r",  "astar_ppo", "MODELS_V2", [0],         False, 1.5, 0.4),
]
LEVELS = ["c3", "c4"]


def _task(t):
    cfg, level, speed, i, seed0, tseed, models = t
    name, fam, method, _, _, replan, hor, beta = CONFIGS[cfg]
    D.HORIZON = hor
    pipe = Pipeline2(method, load_model(method, models, tseed) if models else None, replan=replan)
    if pipe.dwa is not None:
        pipe.dwa.t = np.arange(1, int(round(hor / D.PRED_DT)) + 1) * D.PRED_DT
        pipe.dwa.beta = beta
    scene = make_level(level, np.random.default_rng(seed0 + i), episode=i, ped_speed=speed)
    r = run_episode2(scene, pipe, seed=seed0 + i, dynamics="accel")
    return dict(config=name, family=fam, level=level, ped_speed=speed, train_seed=tseed, episode=i,
                outcome=r["outcome"], time=round(r["time"], 2), min_obs_clear=round(r["min_obs_clear"], 3))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="每個（方法、訓練種子、關卡、行人速度）幾個回合")
    ap.add_argument("--speeds", nargs="+", type=float, default=[0.4, 0.8, 1.2, 1.6])
    ap.add_argument("--seed0", type=int, default=90_000)
    ap.add_argument("--models-v1", default="models2")
    ap.add_argument("--models-p1", default="models_v3_p1")
    ap.add_argument("--models-v2", default="models_v2_k0.02")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 2))
    ap.add_argument("--out", default="results_ped_sweep")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mp = {"models2": a.models_v1, "MODELS_P1": a.models_p1, "MODELS_V2": a.models_v2, None: None}

    tasks = [(ci, lv, sp, i, a.seed0, ts, mp[c[3]]) for ci, c in enumerate(CONFIGS) for ts in c[4]
             for lv in LEVELS for sp in a.speeds for i in range(a.n)]
    print(len(tasks), "episodes", flush=True)
    with Pool(a.workers) as p:
        rows = p.map(_task, tasks, chunksize=8)
    with open(os.path.join(a.out, "episodes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- 摘要表：成功率 % （n） ----
    def cell(cfgname, lv, sp):
        rs = [r for r in rows if r["config"] == cfgname and r["level"] == lv and r["ped_speed"] == sp]
        k = sum(r["outcome"] == "success" for r in rs)
        c = sum(r["outcome"] == "collision" for r in rs)
        return k / len(rs) * 100, c / len(rs) * 100, len(rs), wilson(k, len(rs))
    lines = []
    for lv, ttl in (("c3", "C3 迎面行人"), ("c4", "C4 橫越行人")):
        lines += [f"\n### {ttl}：成功率 %（括號 = 碰撞 %）\n", "| 方法 | n | " + " | ".join(f"{s:g} m/s" for s in a.speeds) + " |",
                  "|---|---|" + "---|" * len(a.speeds)]
        for c in CONFIGS:
            cs = [cell(c[0], lv, s) for s in a.speeds]
            lines.append(f"| {c[0]} | {cs[0][2]} | " + " | ".join(f"{x[0]:.0f} ({x[1]:.0f})" for x in cs) + " |")
    open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- 圖 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    STY = {"DWA (no map)": ("#1f5fae", "-", "o"), "A*+DWA, plan once": ("#0b3d7a", "-", "s"), "A*+DWA, replan 1 Hz": ("#6fa8dc", "-", "^"),
           "A*+DWA, horizon 3 s": ("#1f5fae", ":", "s"), "A*+DWA, clearance weight 1.0": ("#1f5fae", "--", "s"),
           "PPO (no map)": ("#c8322b", "-", "o"), "A*+PPO, plan once": ("#8f1f1a", "-", "s"), "A*+PPO, replan 1 Hz": ("#e88a85", "-", "^"),
           "Hybrid, plan once": ("#d9761e", "-", "D"),
           "PPO, progress weight 1": ("#c8322b", "--", "o"), "A*+PPO, progress weight 1": ("#8f1f1a", "--", "s"),
           "A*+PPO, smooth turning": ("#8f1f1a", ":", "s")}
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, lv, ttl in zip(axs, LEVELS, ("C3  head-on pedestrian", "C4  crossing pedestrian")):
        for c in CONFIGS:
            col, ls, mk = STY[c[0]]
            ys = [cell(c[0], lv, s)[0] for s in a.speeds]
            ax.plot(a.speeds, ys, color=col, ls=ls, marker=mk, ms=5, lw=1.6, label=c[0])
        ax.set_title(ttl, fontsize=11, loc="left")
        ax.set_xlabel("pedestrian speed (m/s)")
        ax.set_xticks(a.speeds)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("success (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle("Pedestrian scenarios: DWA family (blue) vs PPO family (red) vs Hybrid (orange); dashed/dotted = changed parameters", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(os.path.join(a.out, "ped_sweep.png"), dpi=200)


if __name__ == "__main__":
    main()
