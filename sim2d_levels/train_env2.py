"""
train_env2.py — 第二版訓練環境：每回合隨機產生一張新地圖

為什麼要重練：第一版 PPO 只在一張「U 形房間」裡練過，車子下指令就立刻轉、不能停，
拿去考走廊、行人、BARN 等於考沒教過的東西，比較不公平。

這一版：
  - 世界就是 sim2d（跟考試用的同一個模擬器）：有加速度限制、光達雜訊、會動的行人、會突然出現的障礙物
  - 每回合地圖都是隨機的：U 形（隨機深度、位置、方向）、隨機隔牆走廊、雜亂的小方柱、空房間
  - 考試關卡（levels.py）的固定地圖、BARN 地圖都「不會」出現在訓練裡

兩種目標模式（target）：
  goal      PPO 看到的目標 = 終點。給「純 PPO」和「PPO+LSTM」用（它們沒有地圖）
  waypoint  PPO 看到的目標 = A* 路徑上的路點（跟考試時 A*+PPO、Hybrid 的規則一樣）

獎勵（v1，跟第一版一樣）：每步朝「目前目標」前進的距離 × 10、每步 -0.01、撞到 -20、到終點 +20
獎勵 v2（可選，讓 ω 平順、少急轉；預設關閉，v1 的模型與結果不受影響）：
  - w_smooth × |ω − 上一步 ω|        懲罰左右來回切換（扭來扭去）
  - w_turn   × |ω|（只在 |ω| > 1.0）  懲罰急轉（仿 Long et al. 2018、DRL-VO 2023）
  數值怎麼選：每步扣分要大於時間成本 0.01、小於全速前進一步的獎勵 0.44 的約 1/4。
獎勵 v3（可選）：前進係數 w_progress 從 10 改小（例如 1），讓「到終點 +20」相對變重要，
  測試能不能減少短視（為了眼前的前進分走進死路、不肯倒退）。
"""

import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces

import sim2d
from sim2d import Sim, Obstacle, hit_points, N_SCAN
from nav2d_env import ROBOT_RADIUS
from levels import box, T
from planners import Pipeline
from policy2 import ACTIONS, OBS_DIM, make_obs2

MAX_EP_STEPS = 500


def _rot(x, y, k):
    """把點繞原點轉 k × 90 度。"""
    for _ in range(k % 4):
        x, y = -y, x
    return x, y


def _rot_wall(w, k, ox, oy):
    cx, cy, sx, sy = w
    cx, cy = _rot(cx, cy, k)
    if k % 2:
        sx, sy = sy, sx
    return (cx + ox, cy + oy, sx, sy)


def _clear_of_walls(x, y, walls, margin):
    for cx, cy, sx, sy in walls:
        if math.hypot(max(abs(x - cx) - sx / 2, 0), max(abs(y - cy) - sy / 2, 0)) < margin:
            return False
    return True


def random_walls(rng):
    walls = box(-4, 4, -4, 4)
    kind = rng.choice(["u", "corridor", "clutter", "open"], p=[0.35, 0.3, 0.2, 0.15])
    if kind == "u":
        d, wdt = rng.uniform(0.6, 2.2), rng.uniform(1.8, 3.2)
        hw = wdt / 2
        u = [(0.0, d + T / 2, wdt + 2 * T, T), (-hw - T / 2, d / 2, T, d), (hw + T / 2, d / 2, T, d)]
        k, ox, oy = int(rng.integers(4)), rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)
        walls += [_rot_wall(w, k, ox, oy) for w in u]
    elif kind == "corridor":
        for _ in range(int(rng.integers(2, 4))):
            L = rng.uniform(1.5, 4.5)
            cx, cy = rng.uniform(-3, 3), rng.uniform(-3, 3)
            walls.append((cx, cy, L, T) if rng.random() < 0.5 else (cx, cy, T, L))
    elif kind == "clutter":
        for _ in range(int(rng.integers(8, 25))):
            s = rng.choice([0.15, 0.3, 0.45])
            walls.append((rng.uniform(-3.5, 3.5), rng.uniform(-3.5, 3.5), s, rng.choice([0.15, 0.3])))
    if kind != "clutter":
        for _ in range(int(rng.integers(0, 4))):
            s = rng.uniform(0.15, 0.5)
            walls.append((rng.uniform(-3.5, 3.5), rng.uniform(-3.5, 3.5), s, s))
    return walls


def random_scene(rng, planner, fast_ped=0.0):
    """回傳 (scene, A* 路徑)。planner 是用來算 A* 的 Pipeline。"""
    for _ in range(50):
        walls = random_walls(rng)
        pts = []
        while len(pts) < 2:
            p = (rng.uniform(-3.6, 3.6), rng.uniform(-3.6, 3.6))
            if _clear_of_walls(*p, walls, 0.45):
                pts.append(p)
        (sx, sy), g = pts
        if math.hypot(g[0] - sx, g[1] - sy) < 2.5:
            continue
        scene = dict(name="train", walls=walls, obstacles=[], start=(sx, sy, rng.uniform(-math.pi, math.pi)), goal=g)
        try:
            planner.reset(scene)
        except (RuntimeError, ValueError):
            continue
        path = planner.path
        if path.length > 14:
            continue
        scene["obstacles"] = _dynamic_obstacles(rng, walls, path, (sx, sy))
        if fast_ped > 0 and rng.random() < fast_ped:
            for _ in range(8):                       # 不合格（會穿牆、太近）就換一組再抽
                o = _collision_course_ped(rng, walls, path, (sx, sy))
                if o is not None:
                    scene["obstacles"].append(o)
                    break
        return scene, path
    raise RuntimeError("產生不出可用的地圖")


def _point_on_path(path, s):
    i = int(np.clip(np.searchsorted(path.s, s), 1, len(path.pts) - 1))
    p, q = path.pts[i - 1], path.pts[i]
    d = q - p
    n = np.hypot(*d) + 1e-9
    return p, d / n


def _dynamic_obstacles(rng, walls, path, start):
    obs = []
    L = path.length
    # 突然出現的圓柱：放在 A* 路徑上，車子走到前方約 1 m 時才冒出來
    if rng.random() < 0.3 and L > 2.5:
        s = rng.uniform(1.5, L - 0.8)
        p, _ = _point_on_path(path, s)
        if _clear_of_walls(*p, walls, 0.25):
            trig = max(0.3, math.hypot(p[0] - start[0], p[1] - start[1]) - rng.uniform(0.8, 1.5))
            obs.append(Obstacle(p[0], p[1], rng.uniform(0.15, 0.25), appear=("dist", trig)))
    # 行人：0–2 個，速度 0.2–1.0 m/s，迎面走來或橫越路徑，有的會停下
    for _ in range(int(rng.choice([0, 1, 2], p=[0.45, 0.35, 0.2]))):
        if L < 2.0:
            break
        s = rng.uniform(1.5, L)
        p, t = _point_on_path(path, s)
        speed = rng.uniform(0.2, 1.0)
        if rng.random() < 0.5:     # 迎面：從路徑前方往回走
            pos = p + t * rng.uniform(0.5, 2.0)
            vel = -t * speed
        else:                      # 橫越：從側面穿過路徑
            nrm = np.array([-t[1], t[0]]) * rng.choice([-1, 1])
            pos = p + nrm * rng.uniform(1.0, 2.5)
            vel = -nrm * speed
        r = rng.uniform(0.2, 0.3)
        if not _clear_of_walls(*pos, walls, r + 0.05) or math.hypot(pos[0] - start[0], pos[1] - start[1]) < 1.0:
            continue
        stop = None if rng.random() < 0.5 else rng.uniform(1.0, 5.0)
        appear = None if rng.random() < 0.5 else ("dist", rng.uniform(0.2, 1.5))
        obs.append(Obstacle(pos[0], pos[1], r, vx=vel[0], vy=vel[1], appear=appear, stop_after=stop))
    return obs


def _line_clear(walls, a, b, margin):
    for f in np.linspace(0.0, 1.0, 12):
        p = a + (b - a) * f
        if not _clear_of_walls(p[0], p[1], walls, margin):
            return False
    return True


def _collision_course_ped(rng, walls, path, start):
    """撞擊路線行人（訓練用）：行人沿直線走過路徑上的某一點 p，時間算到
    「車子若維持全速 0.22 m/s 走 A* 路徑，剛好在 p 跟行人撞上」→ 車子必須提早閃或停。
    迎面（沿路徑反方向走來）或橫越（從側面）各一半；速度 0.3–1.8 m/s；
    行人先站著（wait）到時間剛好才開始走；起點、時間、橫向位置都有抖動，地圖是隨機的。
    跟考試關卡 C3b/C4b 的差別：地圖隨機、位置隨機、速度連續、行人不一定正對車子。"""
    L = path.length
    if L < 3.0:
        return None
    s_m = rng.uniform(1.8, L - 0.3)
    p, t = _point_on_path(path, s_m)
    p = np.array(p, dtype=float)
    t = np.array(t, dtype=float)
    nrm = np.array([-t[1], t[0]])
    v = rng.uniform(0.3, 1.8)
    t_meet = s_m / 0.22 + 0.1 + rng.uniform(-0.5, 0.5)
    lat = rng.uniform(-0.15, 0.15)
    if rng.random() < 0.5:                       # 迎面
        D = rng.uniform(3.0, 5.0)
        a = p + nrm * lat + t * D
        direction = -t
    else:                                        # 橫越
        D = rng.uniform(1.0, 2.5)
        side = rng.choice([-1.0, 1.0])
        a = p + t * lat + nrm * side * D
        direction = -nrm * side
    r = rng.uniform(0.2, 0.3)
    b = p + direction * 1.0                       # 走過交會點後再走 1 m
    if not _line_clear(walls, a, b, r + 0.05) or math.hypot(a[0] - start[0], a[1] - start[1]) < 1.0:
        return None
    wait = max(0.0, t_meet - D / v)
    return Obstacle(a[0], a[1], r, vx=direction[0] * v, vy=direction[1] * v, wait=wait,
                    stop_after=(D + 1.0) / v)


class LevelTrainEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, target="goal", w_smooth=0.0, w_turn=0.0, turn_free=1.0, w_progress=10.0, fast_ped=0.0):
        assert target in ("goal", "waypoint")
        self.target_mode = target
        self.w_smooth, self.w_turn, self.turn_free = w_smooth, w_turn, turn_free
        self.w_progress = w_progress
        self.fast_ped = fast_ped          # 每回合加一個「撞擊路線行人」的機率（0 = 原版訓練）
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.planner = Pipeline("astar_ppo", ppo_model=None)    # 只借用它的 A* 與「挑路點」規則
        self.angles = np.linspace(0, 2 * math.pi, N_SCAN, endpoint=False)

    def _target(self, scan):
        if self.target_mode == "goal":
            return self.scene["goal"]
        hits = hit_points(scan, self.sim.x, self.sim.y, self.sim.yaw, self.angles)
        t, _ = self.planner._target(self.sim.x, self.sim.y, hits)
        return t

    def _observe(self):
        self.scan = self.sim.scan()
        self.tgt = self._target(self.scan)
        obs, _ = make_obs2(self.scan, self.sim.x, self.sim.y, self.sim.yaw, self.tgt, self.last_v, self.last_w)
        return np.clip(obs, -1.0, 1.0)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.scene, _ = random_scene(self.np_random, self.planner, self.fast_ped)
        self.sim = Sim(self.scene, seed=int(self.np_random.integers(1 << 31)), dynamics="accel")
        self.last_v = self.last_w = 0.0
        self.steps = 0
        self.sum_dw = 0.0
        return self._observe(), {}

    def step(self, action):
        v, w = ACTIONS[int(action)]
        tx, ty = self.tgt
        d0 = math.hypot(tx - self.sim.x, ty - self.sim.y)
        self.sim.step(v, w)
        d1 = math.hypot(tx - self.sim.x, ty - self.sim.y)
        dw = abs(w - self.last_w)
        self.last_v, self.last_w = v, w
        self.steps += 1
        self.sum_dw += dw
        reward = self.w_progress * (d0 - d1) - 0.01                   # v1/v2：w_progress = 10
        reward -= self.w_smooth * dw                                  # v2：ω 變化
        if abs(w) > self.turn_free:
            reward -= self.w_turn * abs(w)                            # v2：急轉
        terminated = False
        if self.sim.collided:
            reward -= 20.0
            terminated = True
        elif self.sim.reached:
            reward += 20.0
            terminated = True
        truncated = self.steps >= MAX_EP_STEPS
        obs = self._observe()
        return obs, reward, terminated, truncated, {"is_success": self.sim.reached, "collided": self.sim.collided,
                                                    "mean_dw": self.sum_dw / self.steps}
