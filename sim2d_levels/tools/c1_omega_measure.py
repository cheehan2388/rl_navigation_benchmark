"""C1, A*+PPO plan-once, seed 0: no penalty (models2) vs omega penalty k=0.02. Min distance to the wall tip, turn sharpness."""
import math, os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.dont_write_bytecode = True; os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools_out"), exist_ok=True)
os.chdir(os.path.dirname(HERE))
import numpy as np
from multiprocessing import Pool
from sim2d import Sim
from levels import make_level
from planners2 import Pipeline2
from animate_levels import _load
from nav2d_env import ROBOT_RADIUS
TIP = (3.2, 1.05)          # end of the middle wall (wall thickness T: tip face at x=3.2)
M = {"v1": "models2/ppo_waypoint_s0.zip", "v2": "models_v2_k0.02/ppo_waypoint_s0.zip"}
_m = {}
def work(task):
    tag, ep = task
    if tag not in _m:
        import torch; torch.set_num_threads(1)
        _m[tag] = _load(M[tag], False)
    sc = make_level("c1", np.random.default_rng(90000 + ep), episode=ep, ped_speed=0.8)
    pipe = Pipeline2("astar_ppo", _m[tag]); sim = Sim(sc, 90000 + ep, "accel"); pipe.reset(sc)
    dmin, W, X = 9.0, [], []
    while not sim.done:
        v, w, _ = pipe.act(sim.x, sim.y, sim.yaw, sim.v, sim.w, sim.scan())
        W.append(w); X.append((sim.x, sim.y)); sim.step(v, w)
        dmin = min(dmin, math.hypot(sim.x - TIP[0], sim.y - TIP[1]) - ROBOT_RADIUS)
    W = np.array(W)
    near = [abs(w) for (x, y), w in zip(X, W) if x > 2.6]          # the turn region
    out = "success" if sim.reached else ("collision" if sim.collided else "timeout")
    return dict(tag=tag, ep=ep, out=out, end=(round(sim.x, 2), round(sim.y, 2)), tip=dmin,
                dw=float(np.mean(np.abs(np.diff(W)))) if len(W) > 1 else 0, sharp=float(np.mean(np.abs(W) > 1.0)),
                turn_w=float(np.mean(near)) if near else 0)
if __name__ == "__main__":
    with Pool(4) as p:
        R = p.map(work, [(t, e) for t in M for e in range(40)])
    json.dump(R, open("tools_out/c1_omega.json", "w"), indent=0)
    for t in M:
        r = [x for x in R if x["tag"] == t]
        col = [x for x in r if x["out"] == "collision"]
        tipc = [x for x in col if x["end"][0] > 3.0]
        print(t, "success", sum(x["out"] == "success" for x in r), "/40  collision", len(col), " at tip", len(tipc),
              " min dist to tip median %.3f m" % np.median([x["tip"] for x in r]),
              " mean|dw| %.3f" % np.mean([x["dw"] for x in r]), " frac |w|>1 %.3f" % np.mean([x["sharp"] for x in r]),
              " mean|w| in turn %.3f" % np.mean([x["turn_w"] for x in r]))
    a = {x["ep"]: x["out"] for x in R if x["tag"] == "v1"}; b = {x["ep"]: x["out"] for x in R if x["tag"] == "v2"}
    print("v1 crash & v2 success eps:", [e for e in a if a[e] == "collision" and b[e] == "success"])
