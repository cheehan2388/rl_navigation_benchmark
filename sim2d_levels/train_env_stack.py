"""
train_env_stack.py — 「疊雷達 + 迎面直撞行人」的訓練環境（新檔案，不改 train_env2.py）

要回答的問題：PPO 為什麼閃不過迎面走來的人？
  假設 A：只看一張雷達圖，分不出「靜止的柱子」和「走過來的人」→ 缺資訊
  假設 B：訓練時很少遇到「人正面走過來、一直走到底」→ 缺資料
所以兩件事分開開關：

1. 疊雷達（--stack K）
   每一步的觀測 = 最近 K 張雷達的 24 格（新的在前）+ 原本 4 個數字（目標距離、目標角度、上一步 v、上一步 ω）
     K = 1：24 + 4 = 28 個數字（跟原本一模一樣）
     K = 4：96 + 4 = 100 個數字（看得到過去 0.8 秒，能算出每個方向的靠近速度）
   回合開始時，歷史用第一張雷達補滿。

2. 迎面直撞行人（--headon p）
   每回合有 p 的機率多放一個行人：
     - 在 A* 路徑上挑一點 p（離起點 1.8 m 以後），行人從 p 再往前 3–5 m 的路徑上出發
     - 沿著路徑方向朝車子走過來，一路走到底（不停、不轉彎）
     - 速度 0.2–1.0 m/s，半徑 0.08–0.30 m，橫向偏移 ±0.15 m
     - 先站著等，時間算到「車子若全速 0.22 m/s 沿路徑走，剛好在 p 點撞上」
   ＝ 車子不能原地等（停下來會被撞），只能側身閃開。
   放不下的地圖（路徑太短、行人會穿牆）就不放，所以 --headon 0.5 實際約 40% 的回合有這個行人。

其餘（隨機地圖、原本的行人與突現障礙、獎勵、500 步上限）跟 train_env2 完全一樣。
"""

import math
from collections import deque

import numpy as np
from gymnasium import spaces

from sim2d import Obstacle
from policy2 import make_obs2
from nav2d_env import N_RAYS
from train_env2 import LevelTrainEnv, _point_on_path, _line_clear

N_EXTRA = 4


def stack_dim(k):
    return N_RAYS * k + N_EXTRA


def build_obs(history, base):
    """history：最近 K 張雷達的 24 格（deque，新的在最右邊）；base：make_obs2 的 28 個數字。"""
    frames = list(history)[::-1]                       # 新的在前
    return np.clip(np.concatenate(frames + [base[N_RAYS:]]), -1.0, 1.0).astype(np.float32)


def headon_ped(rng, walls, path, start):
    """迎面直撞行人（說明見檔案開頭）。不合格回傳 None。"""
    L = path.length
    if L < 3.0:
        return None
    s_m = rng.uniform(1.8, L - 0.3)
    p, t = _point_on_path(path, s_m)
    p, t = np.array(p, float), np.array(t, float)
    nrm = np.array([-t[1], t[0]])
    v = rng.uniform(0.2, 1.0)
    r = rng.uniform(0.08, 0.30)
    D = rng.uniform(3.0, 5.0)
    a = p + nrm * rng.uniform(-0.15, 0.15) + t * D     # 起點：交會點再往前 D 公尺
    b = p - t * 1.0                                     # 走過交會點再走 1 m
    if not _line_clear(walls, a, b, r + 0.05) or math.hypot(a[0] - start[0], a[1] - start[1]) < 1.0:
        return None
    t_meet = s_m / 0.22 + rng.uniform(-0.5, 0.5)
    wait = max(0.0, t_meet - D / v)
    return Obstacle(a[0], a[1], r, vx=-t[0] * v, vy=-t[1] * v, wait=wait, stop_after=(D + 1.0) / v)


class StackTrainEnv(LevelTrainEnv):
    def __init__(self, stack=4, headon=0.0, target="waypoint", **kw):
        super().__init__(target=target, **kw)
        self.k = stack
        self.headon = headon
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(stack_dim(stack),), dtype=np.float32)

    def _observe(self):
        self.scan = self.sim.scan()
        self.tgt = self._target(self.scan)
        base, _ = make_obs2(self.scan, self.sim.x, self.sim.y, self.sim.yaw, self.tgt, self.last_v, self.last_w)
        base = np.clip(base, -1.0, 1.0)
        if not self.hist:                                   # 回合開始：用第一張補滿
            self.hist.extend([base[:N_RAYS]] * self.k)
        else:
            self.hist.append(base[:N_RAYS])
        return build_obs(self.hist, base)

    def reset(self, seed=None, options=None):
        self.hist = deque(maxlen=self.k)
        obs, info = super().reset(seed=seed, options=options)
        if self.headon > 0 and self.np_random.random() < self.headon:
            self.planner.reset(self.scene)                  # A* 路徑（跟產生地圖時同一條）
            for _ in range(30):                             # 實測：約 78% 的地圖放得下（路徑太短、會穿牆的放不下）
                o = headon_ped(self.np_random, self.scene["walls"], self.planner.path, self.scene["start"][:2])
                if o is not None:
                    self.scene["obstacles"].append(o)
                    self.sim.world.obstacles.append(o)
                    break
            self.hist.clear()
            obs = self._observe()
        return obs, info
