"""
compare_reward.py — 獎勵 v1 vs v2（不同 k）的比較圖與表

  python compare_reward.py --v1 results2 --seed 0 --v2 0.02=results_v2_k0.02 0.05=results_v2_k0.05 0.1=results_v2_k0.1 \
                           --models models_v2_k0.02 models_v2_k0.05 models_v2_k0.1 --out results_v2_compare
v1 只取同一個訓練種子（預設 0），才是公平比較。
平順度 = 每一步實際角速度的變化量 |Δω| 的平均（rad/s），越小越平順。
"""
import argparse
import csv
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LV = ["u05", "u15", "u25", "c1", "c2", "c3", "c4", "barn"]
LVN = ["U 0.5", "U 1.5", "U 2.5", "C1", "C2", "C3", "C4", "BARN"]
METHODS = [("astar_ppo", "A*+PPO"), ("hybrid", "Hybrid")]


def load(path, seed):
    agg = defaultdict(lambda: dict(n=0, s=0, c=0, t=0, sm=[]))
    with open(os.path.join(path, "episodes.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["method"] not in dict(METHODS) or r["train_seed"] != str(seed):
                continue
            a = agg[(r["method"], r["level"])]
            a["n"] += 1
            a["s"] += r["outcome"] == "success"
            a["c"] += r["outcome"] == "collision"
            a["t"] += r["outcome"] == "timeout"
            if r["smooth"] != "":
                a["sm"].append(float(r["smooth"]))
    return {k: dict(s=v["s"] / v["n"], c=v["c"] / v["n"], t=v["t"] / v["n"], sm=float(np.mean(v["sm"])) if v["sm"] else np.nan, n=v["n"])
            for k, v in agg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default="results2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--v2", nargs="+", required=True, help="k=資料夾")
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--out", default="results_v2_compare")
    ap.add_argument("--methods", nargs="+", default=["astar_ppo", "hybrid"])
    ap.add_argument("--kind", default="ppo_waypoint", help="訓練紀錄用哪種模型的 log")
    a = ap.parse_args()
    global METHODS
    names = {"ppo": "PPO", "lstm": "PPO+LSTM", "astar_ppo": "A*+PPO", "hybrid": "Hybrid"}
    METHODS = [(m, names.get(m, m)) for m in a.methods]
    os.makedirs(a.out, exist_ok=True)

    vers = [("v1 (original)", load(a.v1, a.seed))]
    for item in a.v2:
        k, d = item.split("=", 1)
        try:
            float(k); label = f"v2 k={k}"
        except ValueError:
            label = k
        vers.append((label, load(d, a.seed)))
    colors = ["#8a8f98", "#9cc5e8", "#3f88c5", "#16426b", "#e08a2c"][:len(vers)]

    # ---- 圖：每個方法一列成功率（撞的部分用斜線），最後一列平順度 ----
    nm = len(METHODS)
    fig, axs = plt.subplots(nm + 1, 1, figsize=(13, 3.5 * (nm + 1)), sharex=True)
    x = np.arange(len(LV))
    bw = 0.8 / len(vers)
    for ax, (m, mn) in zip(axs[:nm], METHODS):
        for i, (name, D) in enumerate(vers):
            s = [D.get((m, lv), {}).get("s", np.nan) * 100 for lv in LV]
            c = [D.get((m, lv), {}).get("c", np.nan) * 100 for lv in LV]
            xs = x - 0.4 + bw * (i + 0.5)
            ax.bar(xs, s, bw * 0.92, color=colors[i], label=name)
            ax.bar(xs, c, bw * 0.92, bottom=s, color="none", edgecolor="#c8322b", hatch="////", lw=0)
            for xi, si in zip(xs, s):
                if not np.isnan(si):
                    ax.text(xi, si + 1.5, f"{si:.0f}", ha="center", fontsize=7)
        ax.set_ylim(0, 112)
        ax.set_ylabel("success %")
        ax.set_title(f"{mn}: success rate (bars)  /  collision (red hatch on top)", loc="left", fontsize=11)
        ax.grid(axis="y", alpha=.3)
    axs[0].legend(ncol=len(vers), fontsize=9, loc="upper right")
    ax = axs[nm]
    m0, mn0 = METHODS[0]
    for i, (name, D) in enumerate(vers):
        sm = [D.get((m0, lv), {}).get("sm", np.nan) for lv in LV]
        ax.bar(x - 0.4 + bw * (i + 0.5), sm, bw * 0.92, color=colors[i], label=name)
    ax.set_ylabel("mean |Δω| per step (rad/s)")
    ax.set_title(f"{mn0}: smoothness (lower = smoother)", loc="left", fontsize=11)
    ax.grid(axis="y", alpha=.3)
    ax.set_xticks(x, LVN)
    fig.suptitle(f"Reward v1 vs v2 (ω smoothing), training seed {a.seed}", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "compare.png"), dpi=140)
    plt.close(fig)

    # ---- 訓練時的平順度與成功率（只有 v2 的紀錄有 mean_dw）----
    if a.models:
        fig, axs = plt.subplots(1, 2, figsize=(12, 4))
        for i, md in enumerate(a.models):
            p = os.path.join(md, f"{a.kind}_s{a.seed}_log.csv")
            if not os.path.exists(p):
                continue
            d = np.genfromtxt(p, delimiter=",", names=True)
            w = min(300, max(1, len(d) // 5))
            ts = d["timesteps"][w - 1:]
            axs[0].plot(ts, np.convolve(d["success"], np.ones(w) / w, "valid"), color=colors[i + 1], label=vers[i + 1][0])
            axs[1].plot(ts, np.convolve(d["mean_dw"], np.ones(w) / w, "valid"), color=colors[i + 1], label=vers[i + 1][0])
        axs[0].set_title("training success rate"); axs[1].set_title("training mean |Δω command| per step")
        for ax in axs:
            ax.set_xlabel("training steps"); ax.grid(alpha=.3); ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "training.png"), dpi=130)
        plt.close(fig)

    # ---- 表 ----
    L = [f"# 獎勵 v1 vs v2（ω 平順），訓練種子 {a.seed}\n",
         "格內：成功率 ／ 碰撞率 ／ 平順度 Δω（每步角速度變化的平均絕對值，rad/s，越小越平順）\n"]
    for m, mn in METHODS:
        L.append(f"\n## {mn}\n")
        L.append("| 版本 | " + " | ".join(LVN) + " | 平均成功 | 平均 Δω |")
        L.append("|---|" + "---|" * (len(LV) + 2))
        for name, D in vers:
            cells, ss, sms = [], [], []
            for lv in LV:
                d = D.get((m, lv))
                if d is None:
                    cells.append("—"); continue
                cells.append(f"{d['s']*100:.0f}% ／ {d['c']*100:.0f}% ／ {d['sm']:.3f}")
                ss.append(d["s"]); sms.append(d["sm"])
            L.append(f"| {name} | " + " | ".join(cells) + f" | {np.mean(ss)*100:.1f}% | {np.nanmean(sms):.3f} |")
    open(os.path.join(a.out, "compare.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("比較完成：" + a.out)


if __name__ == "__main__":
    main()
