"""
eval_levels.py — 「過關挑戰」的考試：每種方法 × 每一關，跑很多回合，判定過關與否

過關定義（跑之前就定好，不能看完結果再改）：
  每個訓練種子各自跑 N 回合（預設 200）；成功率 ≥ 80% 才算這個種子過關。
  一個方法要「所有訓練種子都過關」，這一關才打勾。DWA 沒有訓練種子，只跑一組。
  BARN 預設 500 回合（50 張地圖 × 10 次），一樣用這個標準。

配對：同一個回合編號 i，所有方法面對的是同一張地圖、同一個起點、同樣的行人時機（亂數種子 = seed0 + i）。

用法：
  python eval_levels.py                         # 全部方法、全部關卡
  python eval_levels.py --episodes 50 --levels u15 c3 --methods astar_ppo dwa   # 只跑一部分
輸出（results2/）：
  episodes.csv        每一回合的結果
  pass_table.md       過關表（方法 × 關卡）＋ 各項指標
  traj_<關卡>.png     每種方法前幾回合的軌跡
  barn_by_map.csv     BARN 每張地圖的成功率（畫難度曲線用）
"""

import argparse
import csv
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np

import sim2d
from levels import make_level, LEVELS, LEVEL_NAMES, BARN_N
from planners2 import METHODS2, Pipeline2
from episode2 import run_episode2

PASS_LOWER = 0.80
TRAJ_KEEP = 3          # 每種方法每關，前幾回合存完整軌跡與速度時間序列（只存訓練種子 0）
FAIL_KEEP = 40         # 每種方法每關每個種子，最多存幾個失敗回合的軌跡（失敗地點圖用）
_models = {}


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _load(path, recurrent):
    if path not in _models:
        import torch
        torch.set_num_threads(1)
        if recurrent:
            from sb3_contrib import RecurrentPPO
            _models[path] = RecurrentPPO.load(path, device="cpu")
        else:
            from stable_baselines3 import PPO
            _models[path] = PPO.load(path, device="cpu")
    return _models[path]


def work(task):
    method, tseed, level, i, seed0, models_dir, ped_speed, replan = task
    kind = METHODS2[method][2]
    model = None
    if kind:
        model = _load(os.path.join(models_dir, f"{kind}_s{tseed}.zip"), kind == "lstm_goal")
    rng = np.random.default_rng(seed0 + i)
    scene = make_level(level, rng, episode=i, ped_speed=ped_speed)
    pipe = Pipeline2(method, model, replan=replan)
    t = time.time()
    keep = i < TRAJ_KEEP and tseed in ("", 0)
    r = run_episode2(scene, pipe, seed=seed0 + i, dynamics="accel", keep_series=keep)
    r["wall_s"] = time.time() - t
    r["barn_map"] = scene.get("barn_map", "")
    if not keep:
        if r["outcome"] == "success":
            r["traj"] = None
        else:
            r["traj"] = r["traj"][::3] + [r["traj"][-1]]     # 失敗回合：軌跡每 3 點存 1 點
    return method, tseed, level, i, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=list(METHODS2))
    ap.add_argument("--levels", nargs="+", default=LEVELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2], help="訓練種子（models2/<種類>_s<種子>.zip）")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--barn-episodes", type=int, default=500)
    ap.add_argument("--seed0", type=int, default=90_000, help="考試用的亂數種子起點（訓練不會用到）")
    ap.add_argument("--ped-speed", type=float, default=0.8)
    ap.add_argument("--replan", action="store_true", help="A* 每秒依光達重新規劃（像 Nav2）。預設關閉（同 Hybrid 論文）")
    ap.add_argument("--models", default="models2")
    ap.add_argument("--out", default="results2")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tasks = []
    for m in args.methods:
        seeds = args.seeds if METHODS2[m][2] else [""]
        for ts in seeds:
            if METHODS2[m][2] and not os.path.exists(os.path.join(args.models, f"{METHODS2[m][2]}_s{ts}.zip")):
                print(f"略過 {m}（種子 {ts}）：找不到模型 {METHODS2[m][2]}_s{ts}.zip")
                continue
            for lv in args.levels:
                n = args.barn_episodes if lv == "barn" else args.episodes
                tasks += [(m, ts, lv, i, args.seed0, args.models, args.ped_speed, args.replan) for i in range(n)]
    # 長的（BARN）先跑，比較不會最後只剩一個核心在忙
    tasks.sort(key=lambda t: t[2] != "barn")
    print(f"共 {len(tasks)} 個回合，{args.workers} 個核心", flush=True)

    # ---- 續跑：每考完一回合就寫進 _progress.jsonl；中斷後重跑會略過已考過的回合 ----
    prog = os.path.join(args.out, "_progress.jsonl")
    sig = dict(seed0=args.seed0, ped_speed=args.ped_speed, replan=args.replan, models=args.models)
    done = []
    if os.path.exists(prog):
        with open(prog, encoding="utf-8") as f:
            lines = f.read().splitlines()
        if lines and json.loads(lines[0]) == sig:
            for ln in lines[1:]:
                try:
                    done.append(tuple(json.loads(ln)))
                except ValueError:          # 中斷時寫到一半的最後一行
                    pass
        else:
            print("舊的進度檔設定不同，重新開始", flush=True)
            done = []
    if not done:
        with open(prog, "w", encoding="utf-8") as f:
            f.write(json.dumps(sig) + "\n")
    have = {(m, ts, lv, i) for m, ts, lv, i, _ in done}
    want = {(t[0], t[1], t[2], t[3]) for t in tasks}
    done = [d for d in done if (d[0], d[1], d[2], d[3]) in want]
    todo = [t for t in tasks if (t[0], t[1], t[2], t[3]) not in have]
    if done:
        print(f"接續上次：已完成 {len(done)} 回合，剩 {len(todo)} 回合", flush=True)

    def results():
        yield from done
        if not todo:
            return
        with Pool(args.workers) as pool, open(prog, "a", encoding="utf-8") as pf:
            for res in pool.imap_unordered(work, todo, chunksize=4):
                pf.write(json.dumps(list(res), default=float) + "\n")
                pf.flush()
                yield res

    rows, trajs, series, fails = [], {}, {}, {}
    t0 = time.time()
    rnd = lambda v, k=3: "" if v is None or not np.isfinite(v) else round(float(v), k)
    if True:
        for k, (m, ts, lv, i, r) in enumerate(results(), 1):
            if "series" in r:
                trajs.setdefault(lv, {}).setdefault(m, []).append((i, r["outcome"], r["traj"]))
                series.setdefault(lv, {}).setdefault(m, []).append(dict(episode=i, outcome=r["outcome"], **r["series"]))
            if r["outcome"] != "success":
                lst = fails.setdefault(lv, {}).setdefault(m, [])
                if sum(1 for e in lst if e["seed"] == ts) < FAIL_KEEP:
                    lst.append(dict(seed=ts, episode=i, outcome=r["outcome"], hit=r["hit"], timeout_kind=r["timeout_kind"],
                                    traj=[[round(x, 2), round(y, 2)] for x, y in r["traj"]], pre_fail=r.get("pre_fail")))
            rows.append(dict(method=m, train_seed=ts, level=lv, episode=i, outcome=r["outcome"],
                             hit=r["hit"], timeout_kind=r["timeout_kind"],
                             end_x=round(r["end_x"], 3), end_y=round(r["end_y"], 3),
                             time=round(r["time"], 2), path_len=round(r["path_len"], 3),
                             mean_speed=round(r["mean_speed"], 4), smooth=round(r["smooth"], 4),
                             min_clear=round(r["min_clear"], 3), min_obs_clear=rnd(r["min_obs_clear"]),
                             front_min=rnd(r["front_min"]), t_event=rnd(r["t_event"], 2),
                             reaction_t=rnd(r["reaction_t"], 2), bypass_t=rnd(r["bypass_t"], 2),
                             ppo_frac=round(r["ppo_frac"], 3), barn_map=r["barn_map"]))
            kk = k - len(done)
            if kk > 0 and (kk % 200 == 0 or k == len(tasks)):
                el = time.time() - t0
                print(f"  {k}/{len(tasks)}  已用 {el / 60:.1f} 分，預估還要 {el / kk * (len(tasks) - k) / 60:.1f} 分", flush=True)

    rows.sort(key=lambda r: (r["method"], str(r["train_seed"]), r["level"], r["episode"]))
    with open(os.path.join(args.out, "episodes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "series.json"), "w") as f:
        json.dump(series, f)
    with open(os.path.join(args.out, "failures.json"), "w") as f:
        json.dump(fails, f)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out, "trajectories.json"), "w") as f:
        json.dump({lv: {m: [(i, o, [[round(x, 3), round(y, 3)] for x, y in tr]) for i, o, tr in v] for m, v in d.items()}
                   for lv, d in trajs.items()}, f)

    write_tables(rows, args)
    plot_trajectories(trajs, args.out, args.seed0, args.ped_speed)
    print(f"完成，用時 {(time.time() - t0) / 60:.1f} 分鐘。結果在 {args.out}/", flush=True)


def write_tables(rows, args):
    methods = [m for m in args.methods if any(r["method"] == m for r in rows)]
    levels = [lv for lv in args.levels if any(r["level"] == lv for r in rows)]
    L = []
    L.append("# 過關表（2D 模擬）\n")
    L.append(f"過關定義：每個訓練種子的成功率 ≥ {PASS_LOWER:.0%}，且所有種子都過。"
             f"格內：通過與否、合併成功率、碰撞率（各種子合併）。考試亂數種子從 {args.seed0} 起，行人速度 {args.ped_speed} m/s，"
             f"A* 重新規劃：{'開（每秒）' if args.replan else '關'}。\n")
    L.append("| 方法 | " + " | ".join(LEVEL_NAMES[lv] for lv in levels) + " | 過關數 |")
    L.append("|---|" + "---|" * (len(levels) + 1))
    detail = []
    for m in methods:
        cells, n_pass = [], 0
        for lv in levels:
            rs = [r for r in rows if r["method"] == m and r["level"] == lv]
            if not rs:
                cells.append("—")
                continue
            seeds = sorted({r["train_seed"] for r in rs}, key=str)
            ok_all = True
            for s in seeds:
                rr = [r for r in rs if r["train_seed"] == s]
                k = sum(r["outcome"] == "success" for r in rr)
                lo, hi = wilson(k, len(rr))
                ok_all &= k / len(rr) >= PASS_LOWER
                detail.append((m, s, lv, k, len(rr), lo, hi,
                               sum(r["outcome"] == "collision" for r in rr), sum(r["outcome"] == "timeout" for r in rr)))
            k = sum(r["outcome"] == "success" for r in rs)
            col = sum(r["outcome"] == "collision" for r in rs)
            n_pass += ok_all
            cells.append(f"{'✅' if ok_all else '❌'} {k / len(rs):.0%}（撞 {col / len(rs):.0%}）")
        L.append(f"| {m} | " + " | ".join(cells) + f" | {n_pass}/{len(levels)} |")

    L.append("\n## 每個訓練種子的成功率\n")
    L.append("| 方法 | 種子 | 關卡 | 成功 | 回合 | 成功率 | 碰撞 | 逾時 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for m, s, lv, k, n, lo, hi, col, to in detail:
        L.append(f"| {m} | {s if s != '' else '—'} | {LEVEL_NAMES[lv]} | {k} | {n} | {k / n:.1%} | {col} | {to} |")

    L.append("\n## 其他指標（只算成功的回合，各種子合併，平均值）\n")
    L.append("| 方法 | 關卡 | 時間 (s) | 路徑長 (m) | 平均速度 (m/s) | 平滑度 mean|Δω| (rad/s) | 最小離障礙距離 (m) | PPO 駕駛比例 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for m in methods:
        for lv in levels:
            rs = [r for r in rows if r["method"] == m and r["level"] == lv and r["outcome"] == "success"]
            if not rs:
                continue
            mean = lambda key: np.mean([float(r[key]) for r in rs if r[key] != ""]) if any(r[key] != "" for r in rs) else float("nan")
            L.append(f"| {m} | {LEVEL_NAMES[lv]} | {mean('time'):.1f} | {mean('path_len'):.2f} | {mean('mean_speed'):.3f} | "
                     f"{mean('smooth'):.3f} | {mean('min_clear'):.3f} | {mean('ppo_frac'):.2f} |")
    with open(os.path.join(args.out, "pass_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:len(methods) + 5]))

    barn = [r for r in rows if r["level"] == "barn"]
    if barn:
        with open(os.path.join(args.out, "barn_by_map.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["method", "barn_map", "episodes", "success", "success_rate"])
            for m in methods:
                for k in range(BARN_N):
                    rr = [r for r in barn if r["method"] == m and r["barn_map"] == k]
                    if rr:
                        s = sum(r["outcome"] == "success" for r in rr)
                        w.writerow([m, k, len(rr), s, round(s / len(rr), 3)])


def plot_trajectories(trajs, out, seed0, ped_speed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    colors = {"ppo": "tab:red", "lstm": "tab:purple", "astar_ppo": "tab:green", "dwa": "tab:gray",
              "astar_dwa": "tab:blue", "hybrid": "tab:orange"}
    for lv, d in trajs.items():
        fig, ax = plt.subplots(figsize=(7, 7))
        scene = make_level(lv, np.random.default_rng(seed0), episode=0, ped_speed=ped_speed)
        for cx, cy, sx, sy in scene["walls"]:
            ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color="0.3"))
        for o in scene["obstacles"]:
            ax.add_patch(Circle((o.x, o.y), o.r, color="tab:orange", alpha=0.3))
        for m, eps in d.items():
            for n, (i, outcome, tr) in enumerate(sorted(eps)):
                if i != 0:
                    continue        # 只畫第 0 回合：大家同一張地圖
                tr = np.array(tr)
                ax.plot(tr[:, 0], tr[:, 1], color=colors.get(m, "k"), lw=1.5, label=f"{m} ({outcome})")
                if outcome != "success":
                    ax.plot(*tr[-1], "x", color=colors.get(m, "k"), ms=10, mew=2)
        ax.plot(*scene["start"][:2], "ko")
        ax.plot(*scene["goal"], "k*", ms=14)
        ax.set_aspect("equal")
        ax.autoscale()
        ax.legend(fontsize=8, loc="best")
        ax.set_title(f"{lv}: episode 0 (orange circle = obstacle start position)")
        plt.tight_layout()
        plt.savefig(os.path.join(out, f"traj_{lv}.png"), dpi=90)
        plt.close(fig)


if __name__ == "__main__":
    main()
