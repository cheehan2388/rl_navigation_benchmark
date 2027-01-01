# Experiments: how every result was produced

Run every command from inside `sim2d_levels/`. Training commands refuse to overwrite an existing model, so to re-train
either delete/rename the shipped model folder or use a new `--out` folder.

| # | Question | Models | Results | Status |
|---|---|---|---|---|
| E1 | Main benchmark: which method passes which level? | `models2/` | `results_ppo_final/`, `results_all_planonce/`, `results_all_replan/` | headline (RESULTS.md) |
| E2 | Same benchmark with 200 episodes / 500 BARN, pedestrian speed sensitivity | `models2/` | `results2/`, `results2_replan/`, `results2_ped0.5/`, `results2_ped1.2/` | earlier, larger run |
| E3 | Revisit penalty ("curiosity"): does punishing staying in the same place get PPO out of U-traps? | `models_revisit_b*/` | `results_revisit/` | headline |
| E4 | ω penalty (reward v2): smoother turning, and does it fix the C1 corner? | `models_v2_k*/` | `results_v2_k*/`, `results_v2_compare/`, `results_c1_omega/` | seed 0 only |
| E5 | Smaller progress weight (reward v3): is PPO short-sighted because progress reward is too large? | `models_v3_p1/` | `results_v3_p1/` | seed 0 only |
| E6 | Stress levels C3b / C4b at several pedestrian speeds | `models2/` | `results_c3b_c4b_speed/` | |
| E7 | Pedestrian speed sweep (C3 / C4) for several planner variants | `models2/`, `models_v3_p1/`, `models_v2_k0.02/` | `results_ped_sweep/` | |
| E8 | C4: pedestrian start delay vs planner | `models2/` | `results_c4_delay*/` | |
| E9 | Training with extra fast collision-course pedestrians | `models_fastped/` | — (models only) | not in tables |
| E10 | Frame stacking (4 LiDAR frames) × head-on pedestrian training data, 2×2 | (to be trained) | (`results_stack/`) | code ready, not run |
| E11 | LSTM hidden-state probe: does the LSTM encode time-in-trap? | `models2/lstm_goal_s*` | figures in `docs/figures/lstm_probe/` | analysis |

---

## E1 Main benchmark (headline)

Train (9 models, 1 M steps each; PPO+LSTM seeds 1 and 2 were trained 500 k steps for time reasons):

```bash
python train_levels.py --kind ppo_goal     --seed 0 --steps 1000000 --out models2      # pure PPO, target = goal
python train_levels.py --kind ppo_waypoint --seed 0 --steps 1000000 --out models2      # PPO for A*+PPO and Hybrid, target = A* waypoint
python train_levels.py --kind lstm_goal    --seed 0 --steps 1000000 --out models2      # PPO + LSTM (seeds 1, 2: --steps 500000)
# ... same for --seed 1 and --seed 2
```

Evaluate (40 episodes per level per seed, 50 BARN maps):

```bash
python eval_levels.py --models models2 --methods ppo --episodes 40 --barn-episodes 50 --levels u05 u15 u25 c1 c2 c3 c4 c3b c4b barn --out results_ppo_final
python eval_levels.py --models models2 --methods lstm dwa astar_ppo astar_dwa hybrid --episodes 40 --barn-episodes 50 --levels u05 u15 u25 c1 c2 c3 c4 c3b c4b barn --out results_all_planonce
python eval_levels.py --models models2 --methods astar_ppo astar_dwa hybrid --replan --episodes 40 --barn-episodes 50 --levels u05 u15 u25 c1 c2 c3 c4 c3b c4b barn --out results_all_replan
python make_tables.py
```

Methods (`planners2.py`): `ppo` (no map), `lstm` (no map), `dwa` (no map), `astar_dwa`, `astar_ppo` (A* waypoint ≈ 1 m ahead is PPO's target = subgoal), `hybrid` (DWA, switches to PPO after 3 blocked checks).
`--replan` = A* recomputed every 1 s with LiDAR hits added as obstacles (like Nav2); default plans once.

## E2 Larger earlier run (200 episodes, 500 BARN) — `run_log.txt`

```bash
python eval_levels.py --models models2 --seeds 0 1 2 --episodes 200 --barn-episodes 500 --out results2
python eval_levels.py --models models2 --seeds 0 1 2 --episodes 200 --barn-episodes 500 --methods astar_ppo astar_dwa hybrid --replan --out results2_replan
python eval_levels.py --models models2 --seeds 0 1 2 --episodes 200 --barn-episodes 500 --levels c3 c4 --ped-speed 0.5 --out results2_ped0.5
python eval_levels.py --models models2 --seeds 0 1 2 --episodes 200 --barn-episodes 500 --levels c3 c4 --ped-speed 1.2 --out results2_ped1.2
python analyze_levels.py --main results2 --replan results2_replan --ped results2_ped0.5 results2_ped1.2 --models models2
```

The first 40 episodes of `results2` are identical to E1 (same seeds). Note: `results2/pass_table.md` was written when the
pass rule was still a Wilson lower bound; the current rule is "every seed ≥ 80 %" (see `make_tables.py`).

## E3 Revisit penalty ("curiosity", episodic count-based)

The map is cut into 0.3 m cells; `N_t` = steps spent so far in the current cell this episode. Extra reward per step
`−β · min(max(N_t − 10, 0), 50)`; the observation gets 2 extra numbers (count in this cell / 60, steps since a new cell / 60).
Details in `train_env_revisit.py`.

```bash
python train_revisit.py --beta 0.01 --seed 0        # -> models_revisit_b0.01/ppo_goal_s0.zip   (also β 0.003, 0.03; seeds 0-2)
python eval_revisit.py --betas 0.003 0.01 0.03 --out results_revisit
```

β = 0.01 and β = 0.03 have seeds 0 and 1 only (seed 2 was not trained).

## E4 ω penalty (reward v2) — `run_log_v2.txt`

Reward adds `− k·|ω_t − ω_{t−1}| − k·|ω_t|·[|ω_t| > 1.0]`.

```bash
python train_levels.py --kind ppo_waypoint --seed 0 --steps 1000000 --w-smooth 0.02 --w-turn 0.02 --out models_v2_k0.02   # also 0.05, 0.1
python eval_levels.py --models models_v2_k0.02 --seeds 0 --methods astar_ppo hybrid --episodes 200 --barn-episodes 500 --out results_v2_k0.02
python compare_reward.py --v1 results2 --seed 0 --v2 0.02=results_v2_k0.02 0.05=results_v2_k0.05 0.1=results_v2_k0.1 --models models_v2_k0.02 models_v2_k0.05 models_v2_k0.1 --out results_v2_compare
python tools/c1_omega_measure.py      # C1, 40 episodes: min distance to the wall tip, share of sharp-turn steps -> results_c1_omega/
```

Finding (seed 0, C1, A*+PPO plan once): success 62 % → 95 %, crashes at the wall tip 14 → 2 of 40, sharp-turn steps (|ω| > 1) 5.7 % → 1.0 %;
the minimum distance to the wall tip barely changes (5.0 → 5.8 cm median), i.e. the gain comes from avoiding sudden hard turns.

## E5 Progress weight 1 instead of 10 (reward v3)

```bash
python train_levels.py --kind ppo_goal     --seed 0 --steps 1000000 --w-progress 1.0 --out models_v3_p1
python train_levels.py --kind ppo_waypoint --seed 0 --steps 1000000 --w-progress 1.0 --out models_v3_p1
python eval_levels.py --models models_v3_p1 --seeds 0 --methods ppo astar_ppo --episodes 200 --barn-episodes 500 --out results_v3_p1
```

## E6 Stress levels vs pedestrian speed

```bash
python eval_levels.py --models models2 --methods astar_dwa astar_ppo hybrid --levels c3b c4b --episodes 40 --ped-speed 0.8 --out results_c3b_ped0.8
# repeated for --ped-speed 0.4 1.2 1.6 2.0; each episodes.csv was then saved as results_c3b_c4b_speed/episodes_ped<speed>.csv
```

## E7 Pedestrian speed sweep

```bash
python eval_ped_sweep.py --out results_ped_sweep          # speeds 0.4 0.8 1.2 1.6 m/s, 50 episodes per cell
```

## E8 Pedestrian start delay in C4

```bash
python eval_c4_delay.py --out results_c4_delay                                      # A*+DWA, plan once and replan
python eval_c4_delay.py --method astar_ppo --out results_c4_delay_astar_ppo
python eval_c4_delay.py --method hybrid --out results_c4_delay_hybrid
python eval_c4_delay.py --method hybrid --switch-n 1 --out results_c4_delay_hybrid_sw1
```

## E9 Fast-pedestrian training (models only)

```bash
python train_levels.py --kind ppo_goal  --seed 0 --steps 1000000 --fast-ped 0.5 --out models_fastped
python train_levels.py --kind lstm_goal --seed 0 --steps 1000000 --fast-ped 0.5 --out models_fastped
```

## E10 Frame stack × head-on data (code ready, not yet run)

```bash
python run_stack_all.py --quick     # 5-minute smoke test
python run_stack_all.py             # 9 models x 1 M steps, then eval -> results_stack/summary.md
```

## E11 LSTM probe and figures / videos

```bash
python tools/probe_collect.py tools_out/probe.pkl u15,u25 20     # record LSTM states in the U-traps
python tools/probe_plots.py tools_out/probe.pkl                   # -> tools_out/lstm_probe/*.png
python tools/fig_test_levels.py tools_out/test_levels.png
python tools/render_utrap_single.py          # needs env WHICH=ppo|cur|astar ; videos -> tools_out/
```

Other video scripts in `tools/` (`render_*.py`) re-create every demo video; they read the same models and seeds.

## E12 Pedestrian motion prediction (code only; results from the presentation)

`predict_pipeline.py` defines `PredictPipeline(method, model)`, a drop-in replacement for `planners2.Pipeline2` with
replanning on: LiDAR points that are not on the map are clustered and tracked, velocity = EMA 0.5 of the centre
displacement / 0.2 s, objects faster than 0.15 m/s are predicted 3 s ahead at constant velocity, and the predicted
positions (inflated 0.6 m) are added to the A* map; A* replans every 2 decisions (0.4 s). For `hybrid` it also forces
PPO while a moving object within 3 m approaches the robot faster than 0.1 m/s. Settings can be changed through the
environment variables `P_H` (horizon, s), `P_INF` (inflation, m), `P_EVERY` (replan interval, decisions) and `P_DYN`
(hand-over rule on/off). A control run without prediction uses `P_H=0 P_DYN=0`.

The evaluation script and the per-episode logs of the presentation runs (methods astar_ppo / hybrid / astar_dwa,
40 episodes per level per seed, test seeds 90000 + episode, C3b at 0.8 and 0.4 m/s) are not in this repository; the
numbers are in `docs/final_matrix_presentation.md` and have not been re-run here.

## E13 Model mismatch, quick test

```bash
python mismatch_eval.py --quick     # 5 episodes per level (u15, c1, c2, c3, barn), training seed 0
```

Factors, one at a time: LiDAR noise and dropout, control delay (0–3 decisions of 0.2 s), achieved speed, acceleration
limit, real wheel-speed limit |v| + 0.08|ω| ≤ 0.22, localisation noise. Methods A*+DWA, A*+PPO, Hybrid with 1 Hz
replanning. The stored summary of the quick run is `results_mismatch_quick/summary.md` (per-episode file not kept).
The full run (`python mismatch_eval.py`, 30 episodes, seeds 0–2) has not been done.
