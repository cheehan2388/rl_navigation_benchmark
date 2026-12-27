import pickle, sys, os, collections
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import r2_score
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from levels import u_trap_walls
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = "tools_out/lstm_probe"; os.makedirs(OUT, exist_ok=True)
R = pickle.load(open(sys.argv[1] if len(sys.argv) > 1 else "tools_out/probe.pkl", "rb"))
eps = collections.defaultdict(list)
for r in R: eps[(r["seed"], r["level"], r["ep"])].append(r)

# 1. trajectories
fig, axs = plt.subplots(1, 2, figsize=(9, 4.6))
for ax, lv, d in zip(axs, ["u15", "u25"], [1.5, 2.5]):
    for cx, cy, sx, sy in u_trap_walls(d):
        ax.add_patch(plt.Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color="k"))
    for (s, l, e), rs in eps.items():
        if l != lv: continue
        ax.plot([r["x"] for r in rs], [r["y"] for r in rs], color=f"C{s}", lw=1)
        ax.plot(rs[-1]["x"], rs[-1]["y"], "x", color=f"C{s}")
    ax.plot(0, 3.4, "*", ms=12, color="k")
    ax.set_aspect("equal"); ax.set_xlim(-4.2, 4.2); ax.set_ylim(-4.2, 4.2)
    ax.set_title(f"U-trap depth {d} m"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
for s in range(3): axs[1].plot([], [], color=f"C{s}", label=f"seed {s}")
axs[1].plot([], [], "kx", label="collision"); axs[1].legend(loc="lower right", fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/1_trajectories.png", dpi=150); plt.close(fig)

# 2. speed and front distance vs time in trap
fig, axs = plt.subplots(2, 1, figsize=(6.5, 5), sharex=True)
for (s, l, e), rs in eps.items():
    rs = [r for r in rs if r["tin"] >= 0]
    t = [r["tin"] for r in rs]
    axs[0].plot(t, [r["v"] for r in rs], color="C0" if l == "u15" else "C1", lw=1, alpha=.6)
    axs[1].plot(t, [r["obs"][0] * 3.5 for r in rs], color="C0" if l == "u15" else "C1", lw=1, alpha=.6)
axs[0].set_ylabel("commanded v (m/s)"); axs[0].set_ylim(-0.01, 0.25)
axs[1].set_ylabel("front lidar distance (m)"); axs[1].set_xlabel("time in trap (s)")
axs[0].plot([], [], "C0", label="depth 1.5 m"); axs[0].plot([], [], "C1", label="depth 2.5 m"); axs[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/2_speed_front_distance.png", dpi=150); plt.close(fig)

# probe
ins = [r for r in R if r["tin"] >= 0]
y = np.array([r["tin"] for r in ins]); keys = sorted({(r["seed"], r["level"], r["ep"]) for r in ins}); g = np.array([keys.index((r["seed"], r["level"], r["ep"])) for r in ins])
feats = {"cell c": np.array([r["c"] for r in ins]), "hidden h": np.array([r["h"] for r in ins]),
         "obs only": np.array([r["obs"] for r in ins]), "front lidar": np.array([[r["obs"][0]] for r in ins])}
pred, r2 = {}, {}
for k, X in feats.items():
    pred[k] = cross_val_predict(RidgeCV(alphas=np.logspace(-3, 3, 13)), X, y, groups=g, cv=GroupKFold(6))
    r2[k] = r2_score(y, pred[k])

# 3. R2 bars
fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.bar(list(r2), list(r2.values()), color=["C0", "C0", "C7", "C7"])
for i, v in enumerate(r2.values()): ax.text(i, v + 0.015, f"{v:.2f}", ha="center")
ax.set_ylim(0, 1.08); ax.set_ylabel("cross-validated $R^2$"); ax.set_title("Linear probe: predict time in trap")
fig.tight_layout(); fig.savefig(f"{OUT}/3_probe_r2.png", dpi=150); plt.close(fig)

# 4. predicted vs true
fig, axs = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
for ax, k in zip(axs, ["cell c", "obs only"]):
    ax.scatter(y, pred[k], s=4, alpha=.4)
    ax.plot([0, 12], [0, 12], "k--", lw=1)
    ax.set_title(f"{k}  ($R^2$ = {r2[k]:.2f})"); ax.set_xlabel("true time in trap (s)")
axs[0].set_ylabel("predicted (s)")
fig.tight_layout(); fig.savefig(f"{OUT}/4_pred_vs_true.png", dpi=150); plt.close(fig)

# 5. single cell dims vs time
c = feats["cell c"]
cor = np.array([np.corrcoef(c[:, i], y)[0, 1] for i in range(c.shape[1])])
top = np.argsort(-np.abs(cor))[:3]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharex=True)
for ax, i in zip(axs, top):
    for (s, l, e), rs in eps.items():
        rs = [r for r in rs if r["tin"] >= 0]
        ax.plot([r["tin"] for r in rs], [r["c"][i] for r in rs], color="C0" if l == "u15" else "C1", lw=.8, alpha=.6)
    ax.set_title(f"cell dim {i}  (r = {cor[i]:+.2f})"); ax.set_xlabel("time in trap (s)")
axs[0].set_ylabel("cell state value")
axs[0].plot([], [], "C0", label="depth 1.5 m"); axs[0].plot([], [], "C1", label="depth 2.5 m"); axs[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/5_cell_dims_vs_time.png", dpi=150); plt.close(fig)

# 6. |r| across all 64 dims
fig, ax = plt.subplots(figsize=(7, 3))
ax.bar(range(64), np.abs(cor), color="C0")
ax.set_xlabel("cell dimension"); ax.set_ylabel("|corr with time in trap|"); ax.set_ylim(0, 1)
fig.tight_layout(); fig.savefig(f"{OUT}/6_cell_corr_all_dims.png", dpi=150); plt.close(fig)
print({k: round(v, 3) for k, v in r2.items()}, "top dims", top.tolist(), cor[top].round(2).tolist())
