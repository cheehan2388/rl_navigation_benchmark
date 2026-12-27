"""
verify.py — check that YOUR machine reproduces the stored results episode by episode.

For each stored result folder it re-runs a sample of episodes with the shipped models and compares
outcome (success / collision / timeout) and episode time with the CSV. Everything in the simulator is
seeded (test seed = 90000 + episode, deterministic policy), so a correct install should give 100 % match.
(Checked: results generated on Windows / Python 3.11 match a Linux / Python 3.13 re-run exactly.)

Usage (inside sim2d_levels/):
  python verify.py                 # ~1 episode per (method, seed, level) in each folder, a few minutes
  python verify.py --per 5         # more episodes
  python verify.py --full          # every stored episode (hours)
  python verify.py --only results_revisit
"""
import argparse, json, math, os, random, sys, time
from multiprocessing import Pool

import pandas as pd

# folders produced by eval_levels.py (have config.json) + the revisit evaluation
LEVEL_FOLDERS = ["results_ppo_final", "results_all_planonce", "results_all_replan",
                 "results2", "results2_replan", "results_v2_k0.02", "results_v3_p1"]
REVISIT = "results_revisit"


def run(job):
    kind, args = job
    if kind == "levels":
        import eval_levels
        method, tseed, level, i, r = eval_levels.work(args)
        return job, r["outcome"], float(r["time"])
    import eval_revisit
    r = eval_revisit.work(args)
    return job, r["outcome"], float(r["time"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=1, help="episodes per (method, seed, level)")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    rnd = random.Random(0)
    jobs, expect = [], {}
    for folder in LEVEL_FOLDERS + [REVISIT]:
        if a.only and folder not in a.only:
            continue
        if not os.path.exists(os.path.join(folder, "episodes.csv")):
            continue
        d = pd.read_csv(os.path.join(folder, "episodes.csv"))
        cfg = json.load(open(os.path.join(folder, "config.json"))) if folder != REVISIT else None
        d["ts"] = d.train_seed.apply(lambda x: "" if pd.isna(x) else int(x))
        for key, g in d.groupby(["method", "ts", "level"]):
            rows = g.to_dict("records") if a.full else rnd.sample(g.to_dict("records"), min(a.per, len(g)))
            for r in rows:
                if folder == REVISIT:
                    beta = float(r["method"].split("_b")[1])
                    job = ("revisit", (beta, r["ts"], r["level"], int(r["episode"])))
                else:
                    job = ("levels", (r["method"], r["ts"], r["level"], int(r["episode"]), cfg["seed0"],
                                      cfg["models"], cfg["ped_speed"], cfg["replan"]))
                jobs.append(job)
                expect[job] = (folder, r["outcome"], float(r["time"]))
    print(f"re-running {len(jobs)} stored episodes on {a.workers} CPU(s) ...", flush=True)
    t0 = time.time()
    bad, per_folder = [], {}
    with Pool(a.workers) as pool:
        for job, out, tm in pool.imap_unordered(run, jobs, chunksize=2):
            folder, out0, tm0 = expect[job]
            ok = out == out0 and abs(tm - tm0) < 0.06          # CSV times are rounded; one step = 0.05 s
            n, k = per_folder.get(folder, (0, 0))
            per_folder[folder] = (n + 1, k + ok)
            if not ok:
                bad.append((folder, job[1][:4], out0, out, tm0, round(tm, 2)))
    print()
    for f, (n, k) in per_folder.items():
        print(f"  {f:<24} {k}/{n} episodes identical")
    print(f"\n{'ALL MATCH' if not bad else f'{len(bad)} MISMATCHES'}  ({(time.time() - t0) / 60:.1f} min)")
    for b in bad[:20]:
        print("  mismatch:", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
