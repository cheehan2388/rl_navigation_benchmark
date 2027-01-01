"""
predict_pipeline.py — 「會預測行人」的重新規劃（不用重新訓練）

想法：一般的 replan 只把光達「現在」看到的點當成障礙物（＝假設行人不動）。
這裡多做兩件事：
  1. 追蹤：把不在地圖上的光達點分群（每群＝一個物體），跟上一步的群配對 → 估計速度
  2. 預測：會動的物體（速度 > 0.15 m/s），把它未來 HORIZON 秒會經過的位置也標成障礙物，
           讓 A* 提早把路線改到旁邊（離行人還遠的時候就開始側移）
局部規劃器（DWA / PPO / Hybrid）完全不變，只是跟著新的 A* 路線走。
光達只有 3.5 m、只看得到靠車子那一側的弧，所以群的中心會偏向車子；速度用連續幾步的平均。
"""

import math, os
import numpy as np

from astar import GridMap, DYN_INFLATION
from planners2 import Pipeline2
from planners import REPLAN_EVERY
from sim2d import hit_points
from nav2d_env import DT

CLUSTER_GAP = 0.25     # 相鄰光達點距離 < 這個 → 同一個物體
MATCH_DIST = 0.6       # 這一步的群跟上一步的群，中心距離 < 這個 → 同一個物體
EMA = 0.5              # 速度平滑
MOVING = 0.15          # 速度 > 這個才算會動（m/s）
HORIZON = float(os.environ.get("P_H", 3.0))          # 往未來預測幾秒
PRED_STEP = 0.2        # 預測的時間間隔
PRED_INFLATION = float(os.environ.get("P_INF", 0.6))
FEED = os.environ.get("P_FEED", "0") == "1"
DYN_SWITCH = os.environ.get("P_DYN", "1") == "1"   # Hybrid：有「朝車子靠近的移動物體」就交給 PPO
DYN_RANGE = 3.0      # 移動物體在幾公尺內才算   # 預測點也給局部規劃器（Hybrid 會提早換 PPO）  # 預測位置往外膨脹：行人半徑（未知，取 0.25）+ 車子 0.11 + 餘裕


def clusters(pts):
    """依序掃描的光達點 → 群（list of arrays）。點已經依角度排好，相鄰點距離大就切開。"""
    if len(pts) == 0:
        return []
    out, cur = [], [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        if math.hypot(b[0] - a[0], b[1] - a[1]) < CLUSTER_GAP:
            cur.append(b)
        else:
            out.append(np.array(cur)); cur = [b]
    out.append(np.array(cur))
    if len(out) > 1 and math.hypot(*(out[0][0] - out[-1][-1])) < CLUSTER_GAP:   # 頭尾接起來
        out[0] = np.vstack([out[-1], out[0]]); out.pop()
    return out


class PredictPipeline(Pipeline2):
    def __init__(self, method, model=None, every=int(os.environ.get("P_EVERY", 2)), **kw):
        super().__init__(method, model, replan=True, **kw)
        self.every = every             # 幾個決策重新規劃一次（2 = 0.4 s；一般 replan 是 5 = 1 s）

    def reset(self, scene):
        super().reset(scene)
        self.wallmap = GridMap(scene["walls"], inflation=0.06)   # 判斷光達點是不是打在牆上
        self.tracks = []               # [center(2), velocity(2)]
        self.pred_pts = np.zeros((0, 2))

    def _track(self, hits):
        if len(hits):
            c = np.stack([((hits[:, 0] - self.wallmap.x0) / self.wallmap.res).astype(int),
                          ((hits[:, 1] - self.wallmap.y0) / self.wallmap.res).astype(int)], axis=1)
            c[:, 0] = np.clip(c[:, 0], 0, self.wallmap.nx - 1); c[:, 1] = np.clip(c[:, 1], 0, self.wallmap.ny - 1)
            hits = hits[~self.wallmap.blocked[c[:, 1], c[:, 0]]]
        new = []
        for g in clusters(hits):
            ctr = g.mean(axis=0)
            vel = np.zeros(2)
            if self.tracks:
                d = [np.hypot(*(ctr - t[0])) for t in self.tracks]
                i = int(np.argmin(d))
                if d[i] < MATCH_DIST:
                    raw = (ctr - self.tracks[i][0]) / DT
                    n = self.tracks[i][2]
                    vel = raw if n == 0 else EMA * raw + (1 - EMA) * self.tracks[i][1]   # 第一次配對直接用量到的速度
                    new.append([ctr, vel, n + 1]); continue
            new.append([ctr, vel, 0])
        self.tracks = new
        pts = []
        for ctr, vel, _ in self.tracks:
            if np.hypot(*vel) > MOVING:
                for tau in np.arange(PRED_STEP, HORIZON + 1e-9, PRED_STEP):
                    pts.append(ctr + vel * tau)
        self.pred_pts = np.array(pts) if pts else np.zeros((0, 2))

    def act(self, x, y, yaw, v, w, scan):
        hits = hit_points(scan, x, y, yaw, self.angles)
        self._track(hits)
        if self.k % self.every == 0:
            extra = self.grid.mark_hits(hits, inflation=DYN_INFLATION)
            if len(self.pred_pts):
                extra |= self.grid.mark_hits(self.pred_pts, inflation=PRED_INFLATION)
            new = self.grid.plan((x, y), self.goal, extra=extra)
            if new is not None:
                self.path = new
        self.replan = False                      # 父類別不要再做自己的 1 Hz replan
        # Hybrid 原本只在「A* 路線被擋」才換 PPO；但預測會讓 A* 一直繞開行人，路線永遠不會被擋，
        # 結果永遠是 DWA 在開。所以多一個換手條件：附近有東西正朝車子靠近 → PPO
        forced = False
        if DYN_SWITCH and self.local == "hybrid":
            me = np.array([x, y])
            for ctr, vel, _ in self.tracks:
                rel = me - ctr
                dist = float(np.hypot(*rel))
                if np.hypot(*vel) > MOVING and dist < DYN_RANGE and float(vel @ rel) / max(dist, 1e-6) > 0.1:
                    forced = True
                    break
            if forced:
                self.local = "ppo"
        if FEED and len(self.pred_pts):
            # 把「行人等一下會在的位置」也當成光達點，交給折線檢查（Hybrid 換手）、路點挑選、DWA
            import planners
            orig = planners.hit_points
            extra = self.pred_pts
            planners.hit_points = lambda *a: np.vstack([orig(*a), extra])
            try:
                out = super().act(x, y, yaw, v, w, scan)
            finally:
                planners.hit_points = orig
        else:
            out = super().act(x, y, yaw, v, w, scan)
        self.replan = True
        if forced:
            self.local = "hybrid"
        return out
