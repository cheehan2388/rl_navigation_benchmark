"""
train_env_revisit.py — 在 train_env2 的訓練環境上加「重複造訪懲罰」（新檔案，不改 train_env2.py）

想法：車子在同一個地方待越久、回來越多次，扣分越多，逼它離開（例如退出 U 形死路）。

做法：
  - 地圖切成 0.3 m 的格子，每回合重新計數；每一步車子在哪一格，那一格的次數 +1
  - 正常開過一格大約要 7 步（0.22 m/s、每步 0.2 s），所以前 FREE_STEPS = 10 次不扣分
  - 每步額外獎勵：-beta × min(次數 - 10, 50)   （次數 ≤ 10 時是 0；上限避免分數爆掉）
    在原地打轉 → 次數一直加 → 每步扣分越來越多
  - 觀測多 2 個數字（共 30 個），讓車子「看得到」自己為什麼被扣分：
      這一格已經待了幾步 ÷ 60
      多久沒進入新的格子 ÷ 60（步數）
其餘（地圖、行人、原本的獎勵）跟 train_env2 完全一樣。
"""

import math
import numpy as np
from gymnasium import spaces

from train_env2 import LevelTrainEnv
from policy2 import OBS_DIM

CELL = 0.3
FREE_STEPS = 10
CAP_STEPS = 50
NORM = 60.0
OBS_DIM_REVISIT = OBS_DIM + 2


class RevisitTracker:
    """訓練和考試共用：記每一格待過幾步、多久沒去新格子。"""

    def __init__(self):
        self.counts = {}
        self.since_new = 0

    def update(self, x, y):
        c = (math.floor(x / CELL), math.floor(y / CELL))
        n = self.counts.get(c, 0)
        self.since_new = 0 if n == 0 else self.since_new + 1
        self.counts[c] = n + 1
        return n + 1

    def features(self, x, y):
        c = (math.floor(x / CELL), math.floor(y / CELL))
        return [min(self.counts.get(c, 0) / NORM, 1.0), min(self.since_new / NORM, 1.0)]


def revisit_penalty(n, beta):
    return beta * min(max(n - FREE_STEPS, 0), CAP_STEPS)


class RevisitTrainEnv(LevelTrainEnv):
    def __init__(self, beta=0.01, **kw):
        super().__init__(target="goal", **kw)
        self.beta = beta
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(OBS_DIM_REVISIT,), dtype=np.float32)

    def _observe(self):
        base = super()._observe()
        return np.concatenate([base, np.array(self.tracker.features(self.sim.x, self.sim.y), np.float32)])

    def reset(self, seed=None, options=None):
        self.tracker = RevisitTracker()
        obs, info = super().reset(seed=seed, options=options)   # 內含 _observe（此時次數都是 0）
        self.tracker.update(self.sim.x, self.sim.y)
        self.sum_pen = 0.0
        return obs, info

    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)      # 父類別已經走完一步並算好原本的獎勵
        n = self.tracker.update(self.sim.x, self.sim.y)
        pen = revisit_penalty(n, self.beta)
        self.sum_pen += pen
        reward -= pen
        obs[-2:] = self.tracker.features(self.sim.x, self.sim.y)   # 用更新後的次數
        info["revisit_pen"] = self.sum_pen
        return obs, reward, term, trunc, info
