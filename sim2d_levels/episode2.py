"""
episode2.py — 跑一個考試回合，並記下「失敗分析」需要的所有資料

除了 sim2d.run_episode 原本的結果與指標，多記：
  失敗的細節
    end_x, end_y      回合結束時車子在哪（失敗地點圖）
    hit               撞到什麼：wall（牆／地圖上的障礙，含 BARN 圓柱）、static（靜止的圓柱）、
                      sudden（突然出現的圓柱）、pedestrian（會動的行人）
    timeout_kind      逾時的種類：stuck（最後 10 秒幾乎沒移動 → 卡住不動）、wander（還在動但到不了 → 繞圈徘徊）
  Hybrid 論文的指標（只有 C2、C3、C4 這種「有東西出現或靠近」的關卡才有）
    t_event           事件時刻：突現障礙出現、或行人進入危險範圍（表面距離 < 2.0 m 且在車子前方）
    reaction_t        反應時間：事件發生到車子開始反應（轉彎指令變化 ≥ 0.5 rad/s，或速度降到事件時的一半以下）
    bypass_t          繞過時間：開始反應到障礙物落到車子後方（沿出發→終點方向）
  front_min           前方障礙距離：整回合中，車頭左右 45° 內光達讀到的最近距離（取最小值；0.12 = 光達最小量測距離，實際可能更近）
  時間序列（keep_series=True 時）：t, x, y, v, w, front, mode；失敗回合另存撞前 3 秒的 v、w
"""

import math
import numpy as np

from sim2d import Sim
from nav2d_env import clean_scan, ROBOT_RADIUS, DT, LIDAR_MIN

DANGER = 2.0          # 行人「進入危險範圍」的距離（表面到車中心，m）
REACT_W = 0.5         # 轉彎指令變化多少算「開始反應」（rad/s）
STUCK_WINDOW = 10.0   # 最後幾秒用來判斷卡住（s）
STUCK_DIST = 0.3      # 這段時間淨移動少於這個距離 = 卡住不動（m）
PRE_FAIL = 3.0        # 失敗前存幾秒的速度（s）


def _wall_clear(world, x, y):
    a = world.segs[:, :2]
    e = world.segs[:, 2:] - a
    p = np.array([x, y])
    s = np.clip(((p - a) * e).sum(1) / (e * e).sum(1), 0, 1)
    return float(np.sqrt(((a + s[:, None] * e - p) ** 2).sum(1)).min())


def _obstacle_kind(o):
    if abs(o.vx) > 1e-9 or abs(o.vy) > 1e-9:
        return "pedestrian"
    if o.appear is not None:
        return "sudden"
    return "static"


def run_episode2(scene, pipeline, seed=0, dynamics="accel", keep_series=False):
    sim = Sim(scene, seed, dynamics)
    pipeline.reset(scene)
    gx, gy = scene["goal"]
    sx, sy = scene["start"][:2]
    fwd = np.array([gx - sx, gy - sy])
    fwd = fwd / (np.hypot(*fwd) + 1e-9)
    front_idx = np.r_[0:46, 315:360]          # 光達第 0 條在正前方、每度一條 → 左右 45°

    T, X, Y, V, W, F, M = [], [], [], [], [], [], []
    front_min = np.inf
    t_event = reaction_t = bypass_t = None
    w_at_event = v_at_event = None
    react_time = None
    event_obs = None

    while not sim.done:
        scan = sim.scan()
        fs = scan[front_idx]
        fs = np.where(np.isneginf(fs), LIDAR_MIN, fs)      # 比光達最小量測距離還近 → 記成 0.12（實際更近）
        f = float(clean_scan(fs).min())
        front_min = min(front_min, f)
        v_cmd, w_cmd, mode = pipeline.act(sim.x, sim.y, sim.yaw, sim.v, sim.w, scan)

        # ---- 事件偵測：突現障礙出現，或行人進入前方危險範圍 ----
        if t_event is None:
            for o in sim.world.obstacles:
                if not o.active or _obstacle_kind(o) == "static":
                    continue
                rel = np.array([o.x - sim.x, o.y - sim.y])
                surf = np.hypot(*rel) - o.r
                heading = np.array([math.cos(sim.yaw), math.sin(sim.yaw)])
                if surf < DANGER and rel @ heading > 0:
                    t_event, event_obs = sim.t, o
                    w_at_event, v_at_event = w_cmd, max(sim.v, 1e-3)
                    break
        elif react_time is None:
            if abs(w_cmd - w_at_event) >= REACT_W or v_cmd <= 0.5 * v_at_event:
                react_time = sim.t
                reaction_t = react_time - t_event
        if react_time is not None and bypass_t is None and event_obs is not None:
            if (np.array([event_obs.x - sim.x, event_obs.y - sim.y]) @ fwd) < 0:
                bypass_t = sim.t - react_time

        T.append(sim.t); X.append(sim.x); Y.append(sim.y); V.append(sim.v); W.append(sim.w); F.append(f); M.append(mode)
        sim.step(v_cmd, w_cmd)

    if sim.reached:
        outcome = "success"
    elif sim.collided:
        outcome = "collision"
    else:
        outcome = "timeout"

    hit = timeout_kind = ""
    if outcome == "collision":
        wc = _wall_clear(sim.world, sim.x, sim.y)
        best, kind = wc, "wall"
        for o in sim.world.obstacles:
            if o.active:
                d = math.hypot(o.x - sim.x, o.y - sim.y) - o.r
                if d < best:
                    best, kind = d, _obstacle_kind(o)
        hit = kind
    elif outcome == "timeout":
        n = int(STUCK_WINDOW / DT)
        if len(X) > n:
            moved = math.hypot(X[-1] - X[-n], Y[-1] - Y[-n])
        else:
            moved = math.hypot(X[-1] - X[0], Y[-1] - Y[0])
        timeout_kind = "stuck" if moved < STUCK_DIST else "wander"

    Wa = np.array(W)
    r = {
        "outcome": outcome, "hit": hit, "timeout_kind": timeout_kind,
        "time": sim.t, "path_len": sim.path_len, "mean_speed": sim.path_len / max(sim.t, 1e-9),
        "smooth": float(np.abs(np.diff(Wa)).mean()) if len(Wa) > 1 else 0.0,
        "min_clear": sim.min_clear, "min_obs_clear": sim.min_obs_clear,
        "ppo_frac": float(np.mean([m == "ppo" for m in M])) if M else 0.0,
        "front_min": front_min,
        "t_event": t_event, "reaction_t": reaction_t, "bypass_t": bypass_t,
        "end_x": sim.x, "end_y": sim.y,
        "traj": list(zip(X + [sim.x], Y + [sim.y])),
    }
    if outcome != "success":
        k = int(PRE_FAIL / DT)
        r["pre_fail"] = {"v": [round(v, 3) for v in V[-k:]], "w": [round(w, 3) for w in W[-k:]]}
    if keep_series:
        r["series"] = {"t": [round(t, 2) for t in T], "v": [round(v, 3) for v in V], "w": [round(w, 3) for w in W],
                       "front": [round(f, 3) for f in F], "mode": M, "t_event": t_event}
    return r
