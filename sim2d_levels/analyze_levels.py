"""
analyze_levels.py — 把考試結果變成「失敗分析」與「PPO 定位」的圖表

run_all.py 跑完會自動呼叫；也可以自己重跑（不用重新考試）：
  python analyze_levels.py --main results2 --replan results2_replan --ped results2_ped0.5 results2_ped1.2 --models models2

輸出（<main>/analysis/）：
  fig1_pass_heatmap.png      過關表（顏色 = 成功率，✓ = 依過關定義通過）
  fig2_outcomes.png          每關每方法：成功／撞牆／撞靜態障礙／撞突現障礙／撞行人／卡住不動／繞圈逾時
  fig3_u_depth.png           U 形深度 vs 失敗率（劑量反應）
  fig4_failmap_<關卡>.png    失敗地點：失敗回合的軌跡與停下的位置
  fig5_barn_difficulty.png   BARN 障礙物多寡 vs 失敗率
  fig6_ped_speed.png         行人速度 vs 失敗率（C3、C4）
  fig7_replan.png            A* 重新規劃 開／關 的失敗率
  fig8_prefail.png           撞到前 3 秒的速度與角速度（在做什麼？）
  fig9_series_<關卡>.png     C2–C4 第 0 回合的速度、角速度、前方距離時間序列（仿 Hybrid 論文圖 8）
  fig10_learning.png         9 個模型的學習曲線（有沒有收斂）
  analysis.md                PPO 定位表、失敗類型統計、Hybrid 論文指標（反應時間、繞過時間、前方距離）
"""

import argparse
import csv
import glob
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from levels import make_level, LEVELS, BARN_N, _barn

METHOD_ORDER = ["ppo", "lstm", "astar_ppo", "hybrid", "astar_dwa", "dwa"]
LABEL = {"ppo": "PPO", "lstm": "PPO+LSTM", "astar_ppo": "A*+PPO", "hybrid": "Hybrid",
         "astar_dwa": "A*+DWA", "dwa": "DWA"}
COLOR = {"ppo": "tab:red", "lstm": "tab:purple", "astar_ppo": "tab:green", "hybrid": "tab:orange",
         "astar_dwa": "tab:blue", "dwa": "tab:gray"}
LV_LABEL = {"u05": "U 0.5m", "u15": "U 1.5m", "u25": "U 2.5m", "c1": "C1 winding", "c2": "C2 sudden",
            "c3": "C3 head-on", "c4": "C4 crossing", "barn": "BARN (boss)"}
LV_ZH = {"u05": "U 形 0.5 m", "u15": "U 形 1.5 m", "u25": "U 形 2.5 m", "c1": "C1 蜿蜒", "c2": "C2 突現障礙",
         "c3": "C3 迎面行人", "c4": "C4 橫越行人", "barn": "BARN"}
FAIL_TYPES = [("success", "", "success", "tab:green"),
              ("collision", "wall", "hit wall/map", "#8c2d04"),
              ("collision", "static", "hit static obstacle", "#d94801"),
              ("collision", "sudden", "hit sudden obstacle", "#fd8d3c"),
              ("collision", "pedestrian", "hit pedestrian", "#fdd0a2"),
              ("timeout", "stuck", "timeout: stuck", "#3f007d"),
              ("timeout", "wander", "timeout: wandering", "#9e9ac8")]
FT_ZH = {"wall": "撞牆／地圖", "static": "撞靜態障礙", "sudden": "撞突現障礙", "pedestrian": "撞行人",
         "stuck": "卡住不動", "wander": "繞圈逾時"}
GROUPS = [("需要全域資訊（繞遠路）", ["u05", "u15", "u25"]),
          ("窄空間精細控制", ["c1"]),
          ("突發／移動障礙", ["c2", "c3", "c4"]),
          ("沒看過的雜亂環境", ["barn"])]
PASS_LOWER = 0.80


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load_rows(d):
    p = os.path.join(d, "episodes.csv")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_json(d, name):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return json.load(f)


def by(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def fail_rate(rs):
    n = len(rs)
    k = sum(r["outcome"] != "success" for r in rs)
    lo, hi = wilson(k, n)
    return (k / n if n else float("nan")), lo, hi, n


def passed(rs):
    seeds = sorted({r["train_seed"] for r in rs})
    if not seeds:
        return False
    for s in seeds:
        rr = [r for r in rs if r["train_seed"] == s]
        k = sum(r["outcome"] == "success" for r in rr)
        if k / len(rr) < PASS_LOWER:
            return False
    return True


def draw_walls(ax, walls, color="0.35"):
    for cx, cy, sx, sy in walls:
        ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color=color, lw=0))


def methods_in(rows):
    have = {r["method"] for r in rows}
    return [m for m in METHOD_ORDER if m in have]


def levels_in(rows):
    have = {r["level"] for r in rows}
    return [lv for lv in LEVELS if lv in have]


# ---------------------------------------------------------------------------
def fig_pass(rows, out):
    ms, ls = methods_in(rows), levels_in(rows)
    M = np.full((len(ms), len(ls)), np.nan)
    fig, ax = plt.subplots(figsize=(1.3 * len(ls) + 2, 0.6 * len(ms) + 1.8))
    for i, m in enumerate(ms):
        for j, lv in enumerate(ls):
            rs = by(rows, method=m, level=lv)
            if not rs:
                continue
            sr = 1 - fail_rate(rs)[0]
            M[i, j] = sr
            ok = passed(rs)
            ax.text(j, i, f"{'✓' if ok else '✗'}\n{sr:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if sr < 0.5 else "black", fontweight="bold" if ok else "normal")
    ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(ls)), [LV_LABEL[l] for l in ls], rotation=30, ha="right")
    ax.set_yticks(range(len(ms)), [LABEL[m] for m in ms])
    ax.set_title(f"Pass table (color = success rate; ✓ = success rate ≥ {PASS_LOWER:.0%} for every seed)")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig1_pass_heatmap.png"), dpi=110)
    plt.close(fig)


def fig_outcomes(rows, out):
    ms, ls = methods_in(rows), levels_in(rows)
    nc = 4
    nr = math.ceil(len(ls) / nc)
    fig, axs = plt.subplots(nr, nc, figsize=(4.2 * nc, 2.6 * nr), squeeze=False)
    for ax, lv in zip(axs.ravel(), ls):
        for i, m in enumerate(ms):
            rs = by(rows, method=m, level=lv)
            if not rs:
                continue
            left = 0.0
            for oc, sub, lab, col in FAIL_TYPES:
                k = sum(r["outcome"] == oc and (sub == "" or r["hit"] == sub or r["timeout_kind"] == sub) for r in rs)
                ax.barh(i, k / len(rs), left=left, color=col, label=lab if (lv == ls[0] and i == 0) else None)
                left += k / len(rs)
        ax.set_yticks(range(len(ms)), [LABEL[m] for m in ms], fontsize=8)
        ax.set_xlim(0, 1)
        ax.invert_yaxis()
        ax.set_title(LV_LABEL[lv], fontsize=10)
    for ax in axs.ravel()[len(ls):]:
        ax.axis("off")
    fig.legend(loc="lower center", ncol=7, fontsize=8)
    fig.suptitle("How each method ends: success vs. failure type (share of episodes)")
    plt.tight_layout(rect=(0, 0.06, 1, 0.97))
    plt.savefig(os.path.join(out, "fig2_outcomes.png"), dpi=110)
    plt.close(fig)


def fig_u_depth(rows, out):
    ls = [lv for lv in ["u05", "u15", "u25"] if by(rows, level=lv)]
    if not ls:
        return
    depth = {"u05": 0.5, "u15": 1.5, "u25": 2.5}
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for m in methods_in(rows):
        pts = [(depth[lv], *fail_rate(by(rows, method=m, level=lv))[:3]) for lv in ls if by(rows, method=m, level=lv)]
        if not pts:
            continue
        x, p, lo, hi = map(np.array, zip(*pts))
        ax.errorbar(x, p, yerr=[np.maximum(p - lo, 0), np.maximum(hi - p, 0)], marker="o", capsize=3, color=COLOR[m], label=LABEL[m])
    ax.set_xlabel("U-trap depth (m)")
    ax.set_ylabel("failure rate (95% CI)")
    ax.set_ylim(0, 1)
    ax.set_xticks([0.5, 1.5, 2.5])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Deeper dead end → who breaks first?")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig3_u_depth.png"), dpi=110)
    plt.close(fig)


def fig_failmaps(rows, fails, cfg, out):
    seed0 = cfg.get("seed0", 90000)
    ped = cfg.get("ped_speed", 0.8)
    markers = {"wall": ("x", "#8c2d04"), "static": ("x", "#d94801"), "sudden": ("x", "#fd8d3c"),
               "pedestrian": ("x", "#e6550d"), "stuck": ("s", "#3f007d"), "wander": ("o", "#9e9ac8")}
    for lv in levels_in(rows):
        if lv == "barn":
            continue
        ms = methods_in(rows)
        scene = make_level(lv, np.random.default_rng(seed0), episode=0, ped_speed=ped)
        fig, axs = plt.subplots(1, len(ms), figsize=(3.3 * len(ms), 3.6), squeeze=False)
        for ax, m in zip(axs[0], ms):
            draw_walls(ax, scene["walls"])
            rs = by(rows, method=m, level=lv)
            fr = fail_rate(rs)[0] if rs else float("nan")
            for e in fails.get(lv, {}).get(m, []):
                t = np.array(e["traj"])
                if len(t) > 1:
                    ax.plot(t[:, 0], t[:, 1], color=COLOR[m], lw=0.6, alpha=0.35)
                    ax.plot(t[0, 0], t[0, 1], "o", color="k", ms=2.5, zorder=4)     # 這一回合的起點
            for r in rs:
                if r["outcome"] != "success":
                    key = r["hit"] or r["timeout_kind"]
                    mk, col = markers.get(key, ("x", "k"))
                    ax.plot(float(r["end_x"]), float(r["end_y"]), mk, color=col, ms=5, mfc="none" if mk != "x" else col)
            if lv in ("c1", "c2"):
                # 這兩關一半回合起終點對調：兩端都畫星號，避免看成「從終點出發」
                sw = scene["start"][:2]
                ax.plot([scene["goal"][0], sw[0]], [scene["goal"][1], sw[1]], "k*", ms=9, ls="")
            else:
                ax.plot(*scene["goal"], "k*", ms=10)
            ax.set_aspect("equal")
            ax.autoscale()
            ax.set_title(f"{LABEL[m]}  fail {fr:.0%}", fontsize=9)
            ax.tick_params(labelsize=7)
        handles = [plt.Line2D([], [], ls="", marker=mk, color=c, label=k) for k, (mk, c) in markers.items()]
        handles += [plt.Line2D([], [], ls="", marker="o", color="k", ms=4, label="start"),
                    plt.Line2D([], [], ls="", marker="*", color="k", ms=8, label="goal")]
        fig.legend(handles=handles, loc="lower center", ncol=8, fontsize=8)
        note = "  — start/goal swapped in half the episodes, so both ends are marked ★" if lv in ("c1", "c2") else ""
        fig.suptitle(f"{LV_LABEL[lv]}: where failed episodes ended (x = collision type, ■ stuck, ○ wandering){note}")
        plt.tight_layout(rect=(0, 0.08, 1, 0.94))
        plt.savefig(os.path.join(out, f"fig4_failmap_{lv}.png"), dpi=100)
        plt.close(fig)


def fig_barn(rows, out):
    rs = by(rows, level="barn")
    if not rs:
        return
    grids, idx = _barn()
    density = grids[:, 34:, :].sum(axis=(1, 2))          # 障礙物區（y ≈ 5–9.6 m）的方柱數
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    q = np.quantile(density, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    for m in methods_in(rs):
        xs, ps, los, his = [], [], [], []
        for a, b in zip(q[:-1], q[1:]):
            maps = [k for k in range(BARN_N) if a <= density[k] <= b]
            rr = [r for r in by(rs, method=m) if r["barn_map"] != "" and int(r["barn_map"]) in maps]
            if rr:
                p, lo, hi, _ = fail_rate(rr)
                xs.append((a + b) / 2); ps.append(p); los.append(lo); his.append(hi)
        if xs:
            ps, los, his = map(np.array, (ps, los, his))
            ax.errorbar(xs, ps, yerr=[np.maximum(ps - los, 0), np.maximum(his - ps, 0)], marker="o", capsize=3, color=COLOR[m], label=LABEL[m])
    ax.set_xlabel("obstacle cells in the BARN field (more = more cluttered)")
    ax.set_ylabel("failure rate (95% CI)")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Boss level: does clutter break the method?")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig5_barn_difficulty.png"), dpi=110)
    plt.close(fig)


def fig_ped(main_rows, main_cfg, ped_dirs, out):
    sets = [(main_cfg.get("ped_speed", 0.8), main_rows)]
    for d in ped_dirs:
        cfg = load_json(d, "config.json")
        rr = load_rows(d)
        if rr and cfg:
            sets.append((cfg.get("ped_speed"), rr))
    if len(sets) < 2:
        return
    sets.sort(key=lambda s: s[0])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, lv in zip(axs, ["c3", "c4"]):
        for m in methods_in(main_rows):
            pts = []
            for sp, rr in sets:
                rs = by(rr, method=m, level=lv)
                if rs:
                    pts.append((sp, *fail_rate(rs)[:3]))
            if pts:
                x, p, lo, hi = map(np.array, zip(*pts))
                ax.errorbar(x, p, yerr=[np.maximum(p - lo, 0), np.maximum(hi - p, 0)], marker="o", capsize=3, color=COLOR[m], label=LABEL[m])
        ax.set_xlabel("pedestrian speed (m/s)")
        ax.set_ylabel("failure rate (95% CI)")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.set_title(LV_LABEL[lv])
    axs[0].legend(fontsize=8)
    fig.suptitle("Sensitivity: does the conclusion flip when pedestrians are slower/faster?")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig6_ped_speed.png"), dpi=110)
    plt.close(fig)


def fig_replan(main_rows, rep_rows, out):
    if not rep_rows:
        return
    ms = [m for m in methods_in(rep_rows)]
    ls = levels_in(rep_rows)
    fig, ax = plt.subplots(figsize=(1.4 * len(ls) + 2, 4.2))
    w = 0.8 / (2 * len(ms))
    for i, m in enumerate(ms):
        for k, (rows, hatch, tag) in enumerate([(main_rows, "", "replan off"), (rep_rows, "//", "replan on (Nav2-like)")]):
            vals = [fail_rate(by(rows, method=m, level=lv))[0] if by(rows, method=m, level=lv) else np.nan for lv in ls]
            ax.bar(np.arange(len(ls)) + (2 * i + k - len(ms)) * w + w / 2, vals, w, color=COLOR[m], hatch=hatch,
                   edgecolor="k", lw=0.3, label=f"{LABEL[m]} – {tag}")
    ax.set_xticks(range(len(ls)), [LV_LABEL[l] for l in ls], rotation=30, ha="right")
    ax.set_ylabel("failure rate")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("Global replanning: off (Hybrid paper) vs. every second (Nav2 default)")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig7_replan.png"), dpi=110)
    plt.close(fig)


def fig_prefail(fails, out):
    ls = [lv for lv in LEVELS if lv in fails]
    if not ls:
        return
    fig, axs = plt.subplots(2, len(ls), figsize=(2.8 * len(ls), 5), squeeze=False, sharey="row")
    for j, lv in enumerate(ls):
        for m in METHOD_ORDER:
            for e in fails[lv].get(m, []):
                pf = e.get("pre_fail")
                if not pf or e["outcome"] != "collision":
                    continue
                t = (np.arange(len(pf["v"])) - len(pf["v"]) + 1) * 0.2
                axs[0, j].plot(t, pf["v"], color=COLOR[m], lw=0.6, alpha=0.5)
                axs[1, j].plot(t, pf["w"], color=COLOR[m], lw=0.6, alpha=0.5)
        axs[0, j].set_title(LV_LABEL[lv], fontsize=9)
        axs[1, j].set_xlabel("s before collision")
    axs[0, 0].set_ylabel("v (m/s)")
    axs[1, 0].set_ylabel("ω (rad/s)")
    handles = [plt.Line2D([], [], color=COLOR[m], label=LABEL[m]) for m in METHOD_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8)
    fig.suptitle("Last 3 s before each collision: braking? turning? (one line per collision)")
    plt.tight_layout(rect=(0, 0.07, 1, 0.95))
    plt.savefig(os.path.join(out, "fig8_prefail.png"), dpi=100)
    plt.close(fig)


def fig_series(series, out):
    for lv in ["c2", "c3", "c4"]:
        d = series.get(lv)
        if not d:
            continue
        fig, axs = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
        for m in METHOD_ORDER:
            eps = [e for e in d.get(m, []) if e["episode"] == 0]
            if not eps:
                continue
            e = eps[0]
            t = np.array(e["t"])
            axs[0].plot(t, e["v"], color=COLOR[m], label=f"{LABEL[m]} ({e['outcome']})")
            axs[1].plot(t, e["w"], color=COLOR[m])
            axs[2].plot(t, e["front"], color=COLOR[m])
            if e.get("t_event") is not None:
                for ax in axs:
                    ax.axvline(e["t_event"], color=COLOR[m], ls=":", lw=0.8)
            if m == "hybrid":
                ppo = np.array([x == "ppo" for x in e["mode"]])
                for ax in axs:
                    ax.fill_between(t, 0, 1, where=ppo, transform=ax.get_xaxis_transform(), color="tab:orange", alpha=0.12)
        axs[0].set_ylabel("v (m/s)")
        axs[1].set_ylabel("ω (rad/s)")
        axs[2].set_ylabel("front ±45° dist (m)")
        axs[2].set_xlabel("time (s);  dotted line = event;  orange band = Hybrid using PPO")
        axs[0].legend(fontsize=8, ncol=3)
        fig.suptitle(f"{LV_LABEL[lv]}: episode 0, same scenario for every method")
        plt.tight_layout()
        plt.savefig(os.path.join(out, f"fig9_series_{lv}.png"), dpi=100)
        plt.close(fig)


def fig_learning(models_dir, out):
    logs = sorted(glob.glob(os.path.join(models_dir, "*_log.csv")))
    if not logs:
        return
    kinds = ["ppo_goal", "lstm_goal", "ppo_waypoint"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, kind in zip(axs, kinds):
        for p in logs:
            name = os.path.basename(p)
            if not name.startswith(kind + "_s"):
                continue
            with open(p) as f:
                rr = list(csv.DictReader(f))
            if len(rr) < 20:
                continue
            t = np.array([int(r["timesteps"]) for r in rr])
            s = np.array([int(r["success"]) for r in rr])
            c = np.array([int(r["collided"]) for r in rr])
            w = max(20, len(rr) // 50)
            k = np.ones(w) / w
            seed = name.split("_s")[-1].split("_")[0]
            ln, = ax.plot(t[w - 1:] / 1e3, np.convolve(s, k, "valid"), label=f"seed {seed} success")
            ax.plot(t[w - 1:] / 1e3, np.convolve(c, k, "valid"), ls="--", color=ln.get_color(), alpha=0.6)
        ax.set_title(f"{kind}  (solid = success, dashed = collision; training maps)")
        ax.set_xlabel("training steps (thousands)")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axs[0].set_ylabel("rate (moving average)")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig10_learning.png"), dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
def write_md(rows, rep_rows, out):
    ms, ls = methods_in(rows), levels_in(rows)
    L = ["# 失敗分析與 PPO 定位（自動產生）\n",
         "所有數字來自 2D 模擬；失敗率 = 碰撞 + 逾時，各訓練種子合併；括號內為 95% 信賴區間。\n"]

    L.append("## 一、PPO 定位表：每類能力 × 每種方法的失敗率（與最常見的失敗類型）\n")
    L.append("| 需要的能力 | 關卡 | " + " | ".join(LABEL[m] for m in ms) + " |")
    L.append("|---|---|" + "---|" * len(ms))
    for gname, glv in GROUPS:
        glv = [lv for lv in glv if lv in ls]
        if not glv:
            continue
        cells = []
        for m in ms:
            rs = [r for r in rows if r["method"] == m and r["level"] in glv]
            if not rs:
                cells.append("—")
                continue
            p, lo, hi, n = fail_rate(rs)
            types = Counter(r["hit"] or r["timeout_kind"] for r in rs if r["outcome"] != "success")
            top = FT_ZH.get(types.most_common(1)[0][0], "") if types else ""
            cells.append(f"{p:.0%}（{lo:.0%}–{hi:.0%}）{'，多為' + top if top else ''}")
        L.append(f"| {gname} | {'、'.join(LV_ZH[l] for l in glv)} | " + " | ".join(cells) + " |")

    L.append("\n## 二、失敗類型（回合數）\n")
    L.append("| 關卡 | 方法 | 回合 | 成功 | 撞牆／地圖 | 撞靜態障礙 | 撞突現障礙 | 撞行人 | 卡住不動 | 繞圈逾時 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for lv in ls:
        for m in ms:
            rs = by(rows, method=m, level=lv)
            if not rs:
                continue
            c = Counter(r["hit"] or r["timeout_kind"] or "success" for r in rs)
            L.append(f"| {LV_ZH[lv]} | {LABEL[m]} | {len(rs)} | {c['success']} | {c['wall']} | {c['static']} | {c['sudden']} | "
                     f"{c['pedestrian']} | {c['stuck']} | {c['wander']} |")

    L.append("\n## 三、Hybrid 論文的指標（C2–C4，平均值；反應與繞過只算有發生的回合）\n")
    L.append("反應時間 = 事件（障礙出現或行人進入前方 2 m）到開始轉彎或減速；繞過時間 = 開始反應到障礙落到車子後方；"
             "前方距離 = 車頭左右 45° 內最近距離的整回合最小值（0.12 = 光達最小量測距離，實際可能更近）。\n")
    L.append("| 關卡 | 方法 | 有反應的回合 | 反應時間 (s) | 繞過時間 (s) | 前方最近距離 (m) | 時間 (s, 成功) |")
    L.append("|---|---|---|---|---|---|---|")
    mean = lambda xs: f"{np.mean(xs):.2f}" if xs else "—"
    for lv in [l for l in ["c2", "c3", "c4"] if l in ls]:
        for m in ms:
            rs = by(rows, method=m, level=lv)
            if not rs:
                continue
            rt = [float(r["reaction_t"]) for r in rs if r["reaction_t"] != ""]
            bt = [float(r["bypass_t"]) for r in rs if r["bypass_t"] != ""]
            fm = [float(r["front_min"]) for r in rs if r["front_min"] != ""]
            tt = [float(r["time"]) for r in rs if r["outcome"] == "success"]
            L.append(f"| {LV_ZH[lv]} | {LABEL[m]} | {len(rt)}/{len(rs)} | {mean(rt)} | {mean(bt)} | {mean(fm)} | {mean(tt)} |")

    if rep_rows:
        L.append("\n## 四、A* 重新規劃 關 vs 開 的失敗率\n")
        L.append("| 關卡 | 方法 | 關（同 Hybrid 論文） | 開（每秒，同 Nav2） |")
        L.append("|---|---|---|---|")
        for lv in levels_in(rep_rows):
            for m in methods_in(rep_rows):
                a, b = by(rows, method=m, level=lv), by(rep_rows, method=m, level=lv)
                if a and b:
                    L.append(f"| {LV_ZH[lv]} | {LABEL[m]} | {fail_rate(a)[0]:.0%} | {fail_rate(b)[0]:.0%} |")

    with open(os.path.join(out, "analysis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="results2")
    ap.add_argument("--replan", default=None)
    ap.add_argument("--ped", nargs="*", default=[])
    ap.add_argument("--models", default="models2")
    args = ap.parse_args()
    rows = load_rows(args.main)
    if not rows:
        raise SystemExit(f"{args.main}/episodes.csv 不存在，先跑 eval_levels.py")
    out = os.path.join(args.main, "analysis")
    os.makedirs(out, exist_ok=True)
    cfg = load_json(args.main, "config.json")
    fails = load_json(args.main, "failures.json")
    series = load_json(args.main, "series.json")
    rep_rows = load_rows(args.replan) if args.replan else []

    fig_pass(rows, out)
    fig_outcomes(rows, out)
    fig_u_depth(rows, out)
    fig_failmaps(rows, fails, cfg, out)
    fig_barn(rows, out)
    fig_ped(rows, cfg, args.ped, out)
    fig_replan(rows, rep_rows, out)
    fig_prefail(fails, out)
    fig_series(series, out)
    fig_learning(args.models, out)
    write_md(rows, rep_rows, out)
    print(f"分析完成：{out}/", flush=True)


if __name__ == "__main__":
    main()
