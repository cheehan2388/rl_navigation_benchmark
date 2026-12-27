"""Record LSTM hidden/cell states inside the U-trap. Read-only use of project code."""
import os, sys, json
SIM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SIM); sys.dont_write_bytecode = True; os.chdir(SIM)
import numpy as np
from sim2d import Sim
from levels import make_level
from planners2 import Pipeline2
from animate_levels import _load
from policy2 import make_obs2
out = sys.argv[1]; levels = sys.argv[2].split(","); n_ep = int(sys.argv[3])
rows = []
for ts in (0, 1, 2):
    model = _load(f"models2/lstm_goal_s{ts}.zip", True)
    for lv in levels:
        depth = {"u05": .5, "u15": 1.5, "u25": 2.5}[lv]
        for ep in range(n_ep):
            sc = make_level(lv, np.random.default_rng(90000 + ep), episode=ep)
            pipe = Pipeline2("lstm", model); sim = Sim(sc, 90000 + ep, "accel"); pipe.reset(sc)
            t_enter = None; k = 0
            while not sim.done:
                scan = sim.scan()
                v, w, _ = pipe.act(sim.x, sim.y, sim.yaw, sim.v, sim.w, scan)
                h, c = pipe.ppo.state            # state AFTER seeing this step's observation
                obs, _ = make_obs2(scan, sim.x, sim.y, sim.yaw, sc["goal"], sim.v, sim.w)
                inside = (abs(sim.x) < 1.5) and (0.0 < sim.y < depth)
                if inside and t_enter is None: t_enter = sim.t
                rows.append(dict(seed=ts, level=lv, ep=ep, k=k, t=round(sim.t, 2), x=sim.x, y=sim.y, inside=inside,
                                 tin=(sim.t - t_enter) if t_enter is not None else -1.0,
                                 h=np.asarray(h).ravel().tolist(), c=np.asarray(c).ravel().tolist(), obs=obs.tolist(), v=v, w=w))
                sim.step(v, w); k += 1
            outc = "success" if sim.reached else ("collision" if sim.collided else "timeout")
            for r in rows:
                if r["seed"] == ts and r["level"] == lv and r["ep"] == ep: r["outcome"] = outc
            print(ts, lv, ep, outc, "t_end", round(sim.t, 1), "entered", t_enter, "time_inside", round(sim.t - t_enter, 1) if t_enter is not None else None, flush=True)
import pickle; pickle.dump(rows, open(out, "wb"))
