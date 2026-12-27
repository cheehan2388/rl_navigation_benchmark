import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.dont_write_bytecode = True; os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sim2d import Sim, Obstacle
from levels import C3_WALLS, PED_R
from planners2 import Pipeline2
from animate_levels import _load
R = PED_R / 3
models = {s: _load(f"models2/ppo_waypoint_s{s}.zip", False) for s in (0, 1, 2)}
for v in (0.03, 0.3):
    for m in ("astar_ppo", "hybrid"):
        res = []; sides = []; react = []
        for s in (0, 1, 2):
            for ep in range(10):
                rng = np.random.default_rng(1000 + ep); sy = rng.uniform(-0.05, 0.05); yaw = rng.uniform(-0.05, 0.05)
                sc = dict(name="h", walls=C3_WALLS, start=(0.5, sy, yaw), goal=(6.5, 0.0),
                          obstacles=[Obstacle(6.6, sy, R, vx=-v, stop_after=(6.2) / v)])
                pipe = Pipeline2(m, models[s]); sim = Sim(sc, 90000 + ep, "accel"); pipe.reset(sc)
                y0 = sim.y; first = None
                while not sim.done:
                    o = sim.world.obstacles[0]; gap = math.hypot(o.x - sim.x, o.y - sim.y) - o.r - 0.11
                    vv, ww, mode = pipe.act(sim.x, sim.y, sim.yaw, sim.v, sim.w, sim.scan())
                    if first is None and abs(sim.y - y0) > 0.05: first = gap
                    sim.step(vv, ww)
                res.append("S" if sim.reached else ("C" if sim.collided else "T")); react.append(first if first is not None else 0)
        print(f"ped {v} m/s  {m:9s}  success {res.count('S')}/30  collision {res.count('C')}  timeout {res.count('T')}  "
              f"median gap when it first moved sideways 5 cm: {np.median(react):.2f} m", flush=True)
