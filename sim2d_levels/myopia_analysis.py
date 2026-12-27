"""
myopia_analysis.py — 用數學（不用訓練）算出：卡在 U 形死路底部時，
「待著不動」和「退出去繞路」哪一個的折扣回報比較高。

用的就是 train_env2.py 的 reward（v1）：
    r_t = 10 * (d_t - d_{t+1}) - 0.01      每步
    +20 到終點，-20 撞牆
以及 train_levels.py 的 gamma = 0.99、最高速度 0.22 m/s、DT = 0.2 s。

比較三種 reward：
  v1      你的原始 reward：10 (d - d')
  pbrs    改成 potential-based shaping：10 (d - γ d')（Ng et al. 1999），保證不改變最佳策略
  sparse  只有 -0.01/步 和 +20 到終點（沒有 shaping）

用法：python myopia_analysis.py          （只需要 numpy、matplotlib）
"""

import math
import numpy as np

V = 0.22 * 0.2            # 每步最多前進 0.044 m
GOAL = np.array([0.0, 3.4])
TOL = 0.25
TURN_STEPS = 10           # 一開始原地轉 180°（1.5 rad/s → 約 2 秒 = 10 步）


def escape_path(depth):
    """卡在 U 底部 → 退出開口 → 從外側繞上去 → 終點。牆外留 0.3 m 間距。"""
    return np.array([
        [0.0, depth - 0.2],        # 卡住的位置：U 底牆前面
        [1.55, -0.3],              # 繞過 U 右側牆的下端
        [1.9, depth + 0.4],        # 沿外側往上，越過 U 右上角
        GOAL,
    ])


def distances_along(path):
    """沿路徑以每步 0.044 m 前進，回傳每一步到終點的距離 d_0, d_1, ..., d_T。"""
    pts = [path[0]] * (TURN_STEPS + 1)
    pos = path[0].astype(float)
    for q in path[1:]:
        while np.linalg.norm(q - pos) > V:
            pos = pos + V * (q - pos) / np.linalg.norm(q - pos)
            pts.append(pos.copy())
            if np.linalg.norm(GOAL - pos) < TOL:
                return np.array([np.linalg.norm(GOAL - p) for p in pts])
        pos = q.astype(float)
        pts.append(pos.copy())
    return np.array([np.linalg.norm(GOAL - p) for p in pts])


def escape_return(d, gamma, kind):
    T = len(d) - 1
    g = gamma ** np.arange(T)
    if kind == "v1":
        r = 10 * (d[:-1] - d[1:]) - 0.01
    elif kind == "pbrs":
        r = 10 * (d[:-1] - gamma * d[1:]) - 0.01
    else:
        r = -0.01 * np.ones(T)
    return float((g * r).sum() + gamma ** (T - 1) * 20.0)


def stay_return(d0, gamma, kind):
    """原地不動：d 不變。v1 每步 -0.01；pbrs 每步 10 d0 (1-γ) - 0.01；無限期（SB3 截斷時會 bootstrap）。"""
    per_step = -0.01 + (10 * d0 * (1 - gamma) if kind == "pbrs" else 0.0)
    return per_step / (1 - gamma) if gamma < 1 else (-0.01 * 500 if kind != "pbrs" else -5 + 0)


def critical_gamma(d, kind):
    """二分法：找出 γ 大於多少時「退出繞路」才比「待著」好。"""
    lo, hi = 0.5, 0.99999
    f = lambda g: escape_return(d, g, kind) - stay_return(d[0], g, kind)
    if f(hi) < 0:
        return None
    if f(lo) > -1e-9:      # PBRS / sparse：任何 γ 都偏好繞路（差距可能小到 1e-8，二分法會被浮點雜訊騙）
        return lo
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return hi


def main():
    gamma = 0.99
    print(f"γ = {gamma}，有效時程 1/(1-γ) = {1 / (1 - gamma):.0f} 步 = {0.2 / (1 - gamma):.0f} 秒 ≈ {V / (1 - gamma):.1f} m\n")
    print("| U 深度 | 卡住時離終點 | 繞路長度 | 步數 | V(待著) | V(繞路) v1 | 誰贏 | 臨界 γ (v1) | 臨界 γ (pbrs) |")
    print("|---|---|---|---|---|---|---|---|---|")
    rows = {}
    for depth in (0.5, 1.5, 2.5):
        p = escape_path(depth)
        d = distances_along(p)
        L = sum(np.linalg.norm(p[i + 1] - p[i]) for i in range(len(p) - 1))
        vs, ve = stay_return(d[0], gamma, "v1"), escape_return(d, gamma, "v1")
        cg1, cg2 = critical_gamma(d, "v1"), critical_gamma(d, "pbrs")
        cg2 = "任何 γ" if cg2 is not None and cg2 <= 0.5 else f"{cg2:.4f}"
        rows[depth] = d
        print(f"| {depth} m | {d[0]:.2f} m | {L:.1f} m | {len(d) - 1} | {vs:.2f} | {ve:.2f} | "
              f"{'繞路' if ve > vs else '**待著**'} | {cg1:.4f} | {cg2} |")

    print("\n各種 reward 在 γ=0.99 下的 V(繞路) − V(待著)（> 0 表示最佳策略會退出去）：")
    for depth, d in rows.items():
        s = "  ".join(f"{k}: {escape_return(d, gamma, k) - stay_return(d[0], gamma, k):+.2f}"
                      for k in ("v1", "pbrs", "sparse"))
        print(f"  U {depth} m  {s}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        gs = np.linspace(0.95, 0.9995, 300)
        fig, ax = plt.subplots(figsize=(7, 4))
        for depth, d in rows.items():
            ax.plot(gs, [escape_return(d, g, "v1") - stay_return(d[0], g, "v1") for g in gs], label=f"U {depth} m")
        ax.axhline(0, color="k", lw=0.8)
        ax.axvline(0.99, color="gray", ls="--", lw=0.8)
        ax.text(0.9902, ax.get_ylim()[0] * 0.9, "your γ=0.99", color="gray")
        ax.set_xlabel("γ")
        ax.set_ylabel("V(escape) − V(stay)   (reward v1)")
        ax.set_title("Below 0: the optimal policy under this γ stays stuck")
        ax.legend()
        fig.tight_layout()
        fig.savefig("myopia_gamma.png", dpi=150)
        print("\n圖：myopia_gamma.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
