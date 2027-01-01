# RL Navigation Benchmark: when does PPO help a mobile robot?

Part 1 of the project *"Take Me to the chair nearest to the table: Scene Graph Item Search and PPO Navigation in a Digital Twin"*.

**Question.** What role should a PPO policy play in the navigation stack of a small differential-drive robot
(TurtleBot3 Burger: 0.22 m/s, 360° LiDAR, 3.5 m range)?

**Answer.** A fast reflex inside a classical stack, not a replacement for it. On its own, PPO passes 1 of 8 test
levels. Each of its failures needed a different fix (A* subgoals, replanning, a turning penalty, a DWA safety net),
and in the final system PPO drives only when the path is blocked or something moves toward the robot.

| | |
|---|---|
| Pure PPO | **1/8** levels passed: reacts fast, but gets stuck in dead ends |
| Classical A* + DWA (replan 1 Hz) | **7/8**: fails only the head-on walker |
| Hybrid: DWA drives, PPO takes over when blocked | **6/8** in 2D, **20/20** BARN worlds in Gazebo |
| Head-on walker that never stops (C3b) | **0 %** for every method; with a LiDAR-based pedestrian prediction (no retraining): A*+PPO **16 → 88 %** at 0.4 m/s, Hybrid **0 → 62 %** at 0.8 m/s |

Pass = every training seed ≥ 80 % success on that level. Test levels: U-trap 0.5 / 1.5 / 2.5 m, C1 winding corridor,
C2 pop-up obstacle, C3 pedestrian that stops, C3b head-on pedestrian that never stops, 50 BARN maps.

**Contents:** [Demo](#demo) · [Each method and the problem it solves](#each-method-and-the-problem-it-solves) ·
[Final success matrix](#final-success-matrix) · [Back to the goal: what does RL add?](#back-to-the-goal-what-does-rl-concretely-add) ·
[Limitations](#limitations) · [Reproduce](#reproducibility-in-one-minute) · [Gazebo](#gazebo-barn-worlds-ros-2-jazzy--gazebo-harmonic) ·
[中文說明](#中文說明)

## Demo

### Head-on pedestrian: Hybrid without vs with pedestrian prediction

![C3b: Hybrid without vs with pedestrian prediction](docs/media/c3b_hybrid_vs_prediction.gif)

Same episode on both sides (C3b, pedestrian 0.8 m/s, episode 0, PPO seed 0, ×2.9 speed).
Left: the planner treats the walker as a static pillar and drives straight at it. Right: the predicted positions
(red dots) push the A* path aside while the walker is still far away, and PPO (green) takes over while the walker
approaches. This is one successful episode; over 3 seeds × 40 episodes Hybrid + prediction succeeds 62 % of the time.
[MP4](docs/media/c3b_hybrid_vs_prediction.mp4)

### Gazebo: Hybrid on BARN worlds

| BARN world 18 | BARN world 126 |
|---|---|
| ![BARN 18](docs/media/barn_18_top.gif) | ![BARN 126](docs/media/barn_126_top.gif) |
| **BARN world 168** | **BARN world 294** |
| ![BARN 168](docs/media/barn_168_top.gif) | ![BARN 294](docs/media/barn_294_top.gif) |

TurtleBot3 Burger in Gazebo (ROS 2 Jazzy + Gazebo Harmonic), top view, ×3 speed. The red ring and line mark the robot
and its path (added afterwards for visibility); the blue dot is the start, the green disc is the goal area (1 m, the
BARN success radius). The policy is the 2D Hybrid with its trained PPO model, unchanged.

<img src="docs/media/barn_168_chase.jpg" width="480" alt="Gazebo 3D view of BARN world 168">

**Result: 20 of 20 BARN worlds reached** (95 % Wilson interval 84–100 %; worlds 0, 18, 30, 48, 60, 78, 90, 108, 126,
138, 156, 168, 186, 204, 216, 234, 246, 264, 276, 294; one run each, about 45–50 s of simulated time per run).
[Last frame of every run](docs/media/barn_gazebo_20_final_frames.jpg) ·
[all 40 videos (top + chase view)](docs/media/gazebo_videos/).
Caveats: the BARN challenge uses a Jackal (about 0.5 m wide); the Burger (about 0.18 m) passes more easily, so these
numbers are **not comparable with the BARN leaderboard**. The 20 worlds are part of the same 50-map subset used in the
2D tests, so they are not unseen maps. The per-run log (`~/barn_results.csv`) is not in the repository; the videos are
the record.

### 2D simulator: U-shaped dead ends

![U-trap: revisit penalty vs A* subgoal](docs/media/utrap_revisit_vs_subgoal.gif)

Top row: pure PPO with the revisit penalty escapes the 0.5 m U-trap but not the 1.5 m and 2.5 m ones.
Bottom row: A* subgoal + PPO (the A* path is the grey dashed line) passes all three.

![test levels](docs/figures/test_levels.png)

## Each method and the problem it solves

The project is a chain: each step fixes the failure found in the previous one, and the next failure motivates the
next step.

| Step | Method | Problem it targets | How it works | What it fixed | What still fails |
|---|---|---|---|---|---|
| 0 | **PPO** (map-free, pure RL) | Baseline: can a learned policy navigate on its own? | MLP 28 → 64 → 64 → 15 actions; input = 24 LiDAR sectors, goal distance and angle, last v and ω; one decision ≈ 0.7 ms | Fast reactions; passes C3 (98 %) | Dead ends (local minimum): U0.5 70 %, U1.5 0 %, U2.5 0 %; **1/8** |
| 1 | **Count-based revisit penalty** (β = 0.01) | PPO circles inside U-traps | Reward −β·min(max(n − 10, 0), 50), n = visits to the current 0.3 m cell this episode | U0.5 70 → 99 %, U1.5 0 → 51 %, C2 42 → 99 %, BARN 39 → 72 %; **3/8** | U2.5 0 %, C1 0 % |
| 2 | **A* subgoal + PPO** (plan once) | Long routes with dead ends: PPO must move away from the goal to escape | A* on the known map; PPO drives to a waypoint about 1 m ahead on the path | All U-traps 100 %, BARN 89 % | C2 18 % (pop-up obstacle is not in the plan), C1 38 % (clips corners); **3/8** |
| 3 | **A* replanning, 1 Hz** | Stale path: obstacles that appear after planning | A* re-plans every second with the current LiDAR hits marked as obstacles | A*+PPO C2 18 → 89 %; **4/8** | C1 47 %, BARN 89 % |
| 4 | **ω penalty** (k = 0.02, reward shaping) | C1: the subgoal is already past the wall tip, so PPO turns hard and clips the corner | Reward −k·\|Δω\| − k·\|ω\|·1[\|ω\| > 1] | C1 62 → 95 % (seed 0); sharp-turn steps 5.7 → 1.0 % | Still occasional corner hits; C2 18 % with plan-once A* |
| 5 | **Hybrid** (DWA by default, PPO when blocked) | A*+DWA is safe on static maps but cannot dodge moving obstacles; A*+PPO is weaker on static maps | DWA follows the A* path; if a LiDAR hit is within 0.12 m of the path for 3 checks in a row (0.6 s), PPO takes over; one clear check hands back to DWA. Same PPO model, no retraining | **6/8** (A*+PPO 4/8, A*+DWA 7/8); smoother C1 (mean \|Δω\| 0.040 vs 0.096 for A*+PPO with ω penalty; plan once, seed 0); Gazebo **20/20** | C3b head-on walker 0 % |
| 6 | **Pedestrian motion prediction** (inspired by DRL-VO) | One LiDAR frame cannot tell a walker from a pillar, so every method hits the head-on walker | Cluster LiDAR points that are not on the map, track them, estimate velocity, predict 3 s ahead at constant velocity; predicted positions (inflated 0.6 m) go into the A* map, replan every 0.4 s; Hybrid also hands over to PPO when something within 3 m approaches. PPO never sees the velocity and is not retrained | C3b at 0.4 m/s: A*+PPO 16 → 88 %, Hybrid 0 → 75 %, A*+DWA 0 → 58 %. At 0.8 m/s: A*+PPO 59 %, Hybrid 62 %, A*+DWA 10 % (all 0 % before) | No method reaches the 80 % pass bar on C3b at 0.8 m/s |

Notes. Success = mean over 3 training seeds × 40 episodes (revisit penalty: 2 seeds; ω penalty: seed 0 only; A*+DWA
has no training seed, one run). At 0.4 m/s the "before" numbers use the same 0.4 s replanning without prediction, so
they isolate the effect of the prediction; at 0.8 m/s the "before" numbers use 1 Hz replanning, so part of the gain may
come from the faster replanning. How the prediction reaches A*: the planner is unchanged; the predicted positions
are drawn into its grid as extra blocked cells, so A* simply routes around where the walker is going to be.

## Final success matrix

Success (%) per level, **bold = passed** (every training seed ≥ 80 %). 40 episodes per level per seed (BARN: 50 maps;
prediction rows: 40), pedestrians 0.8 m/s. † seed 0 only. Source: [docs/final_matrix_presentation.md](docs/final_matrix_presentation.md).

| Group | Method | U-0.5 | U-1.5 | U-2.5 | C1 | C2 | C3 | C3b | BARN | Passed | seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Map-free | PPO | 70 | 0 | 0 | 0 | 42 | **98** | 3 | 39 | 1/8 | 3 |
| Map-free | PPO + revisit penalty (β=0.01) | **99** | 51 | 0 | 0 | **99** | **100** | 30 | 72 | 3/8 | 2 |
| A* plan once | A*+PPO (subgoal) | **100** | **100** | **100** | 38 | 18 | 84 | 0 | 89 | 3/8 | 3 |
| A* plan once | A*+PPO + ω penalty † | **100** | **100** | **100** | **95** | 18 | **98** | 0 | **92** | 6/8 | 1 |
| A* plan once | Hybrid | **100** | **100** | **98** | 65 | 18 | 80 | 0 | **100** | 4/8 | 3 |
| A* plan once | A*+DWA | **100** | **100** | **100** | **100** | 0 | 0 | 0 | **100** | 5/8 | 1 |
| A* replan 1 Hz | A*+PPO | **100** | **100** | **100** | 47 | 89 | **100** | 0 | 89 | 4/8 | 3 |
| A* replan 1 Hz | Hybrid | **100** | **100** | **99** | 79 | **100** | **100** | 0 | **100** | 6/8 | 3 |
| A* replan 1 Hz | A*+DWA | **100** | **100** | **100** | **100** | **100** | **100** | 0 | **100** | 7/8 | 1 |
| Replan + pedestrian prediction | A*+PPO | **100** | **100** | **100** | 55 | **94** | **100** | 59 | 90 | 5/8 | 3 |
| Replan + pedestrian prediction | Hybrid | **100** | **100** | **100** | 83 | **100** | **100** | 62 | **100** | 6/8 | 3 |
| Replan + pedestrian prediction | A*+DWA | **100** | **100** | **100** | **100** | **100** | **100** | 10 | **100** | 7/8 | 1 |

**Two level sets.** This table (and the presentation) uses C3b as the 8th level. [RESULTS.md](RESULTS.md), which
`make_tables.py` generates from the CSV files, uses C4 (crossing pedestrian) instead and lists C3b as a stress level.
Every method passes C4 and fails C3b, so every pass count in RESULTS.md is exactly one higher. The prediction rows
come from the presentation: the code is included (`sim2d_levels/predict_pipeline.py`), but the per-episode logs are
not, and these rows have not been re-run in this repository.

## Back to the goal: what does RL concretely add?

The goal was to find the role PPO should play. Going back over the results:

| Finding | Evidence |
|---|---|
| PPO alone cannot plan | Pure PPO passes 1/8 levels; A*+PPO 4/8 vs A*+DWA 7/8 (replan 1 Hz, 3 seeds) |
| Each PPO failure has a different cause and fix | U-trap (local minimum) → A* subgoal: U2.5 0 → 100 %. C2 (stale path) → replanning: 18 → 89 %. C1 (corner cutting) → ω penalty: 62 → 95 % (seed 0) |
| PPO adds value for moving obstacles | Head-on walker with motion prediction: at 0.4 m/s A*+PPO 88 % vs A*+DWA 58 %; at 0.8 m/s 59 % vs 10 % |
| Classical control is more robust to model error | 0.6 s control delay: A*+PPO 52 %, A*+DWA and Hybrid 100 % (quick test: 5 levels × 5 episodes, seed 0; [summary](sim2d_levels/results_mismatch_quick/summary.md)) |
| Best compromise: Hybrid | 6/8 levels in 2D; 20/20 BARN worlds in Gazebo |

**Where RL helps.** Reacting to something that comes toward the robot. DWA treats every obstacle as static during its
1.5 s rollouts, and obstacles farther than 0.4 m from a rollout do not change its score, so against a walker that never stops it reacts
too late or stops in front of him. PPO has no such hand-written rule, and with the prediction it side-steps in time
far more often. A decision costs about 0.7 ms, and the same trained model was reused in the Hybrid, with the
prediction and in Gazebo without retraining.

**Where RL does not help.** Planning (dead ends need A* subgoals), static maps (A*+DWA is better) and robustness to
delays (PPO was trained without them).

**Takeaway:** give PPO a short goal (A*), a fresh path (replanning) and a classical safety net (DWA), and let it act
when something moves toward the robot.

## Limitations

* 2D simulator: the acceleration limits (1.0 m/s², 2.0 rad/s²) are assumed, not ROBOTIS specifications. v and ω are
  limited separately; the real wheel-speed coupling |v| + 0.08·|ω| ≤ 0.22 is not enforced, so 6 of the 15 actions
  cannot be executed exactly by a real Burger (quick test with the coupling: A*+PPO 96 %, A*+DWA and Hybrid 100 %).
* The test pedestrian walks at constant velocity in a straight line, which is the best case for the constant-velocity
  predictor.
* 40 episodes per seed leave a wide margin of error, so small differences (for example 59 % vs 62 %) are not
  meaningful.
* Gazebo: Burger instead of the BARN Jackal; 20 worlds from the same 50-map subset as the 2D tests.
* The pedestrian-prediction and model-mismatch results come from scripts that are included
  (`predict_pipeline.py`, `mismatch_eval.py`) but have not been re-run in this repository.

## Reproducibility in one minute

```bash
cd sim2d_levels
python verify.py        # re-runs ~480 stored episodes and compares them with the CSV files (≈ 2–5 min)
python make_tables.py   # rebuilds RESULTS.md from the CSV files
```

`verify.py` should print `ALL MATCH`. Every episode is seeded (test seed = 90000 + episode index, deterministic policy, single-thread torch),
so a correct install reproduces the stored episodes **exactly** (same outcome and same time, step by step).
We checked this across machines: results produced on Windows / Python 3.11 / NumPy 2.4 were reproduced exactly on Linux / Python 3.13 / NumPy 2.5.

**What is and is not bit-exact.** Evaluation with the shipped models is bit-exact. *Re-training* follows the same procedure and seeds,
but PPO training is not bit-identical across machines/library versions (multi-process environments, floating-point order),
so retrained models give numbers that differ within seed-to-seed variation. That is why the trained models themselves are included.

## Install

Python 3.11 is what the results were produced with (3.13 also verified).

```bash
conda create -n nav2d python=3.11 -y
conda activate nav2d
pip install -r requirements.txt
```

No ROS, Gazebo, GPU or display is needed.

## Repository layout

```
README.md            this file
RESULTS.md           success matrix generated by sim2d_levels/make_tables.py (level set with C4, see above)
EXPERIMENTS.md       every experiment: question -> model folder -> train command -> eval command -> result folder
requirements.txt     pinned versions
docs/final_matrix_presentation.md   the final matrix used in the presentation (level set with C3b)
docs/figures/        maps, result figures, LSTM probe figures
docs/media/          demo GIFs, the head-on pedestrian video and the 40 Gazebo videos (docs/media/gazebo_videos/)
gazebo/barn_gazebo/  ROS 2 package: 50 BARN worlds for Gazebo Harmonic, scoring node, run_method.py that drives
                     the robot with the same 2D planners and models (own copy in gazebo/barn_gazebo/sim2d, models/)
sim2d_levels/        all code, models and results (run every command from inside this folder)
  sim2d.py             simulator: unicycle kinematics, acceleration limits, 0.2 s decisions (4 x 0.05 s substeps), LiDAR, pedestrians
  levels.py            the 10 test levels (deterministic given the episode seed)
  barn_maps.npz        50 BARN maps converted to the 2D simulator
  train_env2.py        randomised training maps (test levels never appear in training)
  train_levels.py      train PPO / PPO+LSTM (reward variants via flags)
  train_env_revisit.py, train_revisit.py, eval_revisit.py   revisit-penalty ("curiosity") experiment
  train_env_stack.py, train_stack.py, eval_stack.py, run_stack_all.py   frame-stack x head-on-pedestrian experiment (code only, not yet run)
  planners.py, planners2.py, astar.py, dwa.py, policy2.py   the 6 navigation methods
  predict_pipeline.py  pedestrian tracking + 3 s prediction fed to A* and the Hybrid hand-over (PredictPipeline)
  mismatch_eval.py     model-mismatch test (LiDAR noise, control delay, speed, acceleration, wheel limit, pose noise)
  eval_levels.py       main evaluation -> results_*/episodes.csv, pass_table.md
  episode2.py          one episode + failure details
  verify.py            reproducibility check
  make_tables.py       builds ../RESULTS.md
  tools/               figure / video / analysis scripts (write into sim2d_levels/tools_out/)
  models*/             trained models (.zip, Stable-Baselines3) + training logs + reward config
  results*/            per-episode CSV files, pass tables and configs of every evaluation
  results_mismatch_quick/summary.md   summary of the quick model-mismatch test
```

## Gazebo (BARN worlds, ROS 2 Jazzy + Gazebo Harmonic)

`gazebo/barn_gazebo/` is a ROS 2 package. It converts the same 50 BARN maps used in 2D into Gazebo Harmonic worlds,
spawns a TurtleBot3 Burger, scores each run like BARN (success = within 1 m of the goal, collision = robot centre
closer than 0.11 m to a pillar, timeout = 100 s) and drives the robot with the **unchanged** 2D planners and PPO models:
`run_method.py` reads `/scan` and `/odom`, decides every 0.2 s and publishes `/cmd_vel`.
Full instructions (in Chinese): [gazebo/barn_gazebo/README.md](gazebo/barn_gazebo/README.md).

```bash
# once: build the package (Ubuntu / WSL with ROS 2 Jazzy, Gazebo Harmonic, turtlebot3_gazebo)
cp -r gazebo/barn_gazebo ~/ros2_ws/src/
cd ~/ros2_ws && colcon build --packages-select barn_gazebo && source install/setup.bash
python3 -m venv --system-site-packages ~/nav2d_venv && source ~/nav2d_venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "numpy<2" gymnasium stable-baselines3 sb3-contrib

# terminal 1: world + robot + scoring
export TURTLEBOT3_MODEL=burger
ros2 launch barn_gazebo barn.launch.py world:=168 method:=hybrid

# terminal 2: drive with the 2D Hybrid
python3 ~/ros2_ws/src/barn_gazebo/scripts/run_method.py --ros-args -p method:=hybrid -p world:=168 -p use_sim_time:=true

# many worlds and methods, no GUI; results go to ~/barn_results.csv
cd ~/ros2_ws/src/barn_gazebo/scripts && ./run_barn_batch.sh "hybrid astar_dwa astar_ppo" "0 18 30 48"
```

Methods: `ppo`, `lstm`, `astar_ppo`, `dwa`, `astar_dwa`, `hybrid` (add `-p replan:=true` for 1 Hz replanning,
`-p models:=v2` for the ω-penalty model).

## Settings fixed for all experiments

* Robot: TurtleBot3 Burger size (radius 0.11 m), v ≤ 0.22 m/s, no reversing.
* Observation (28 numbers): 24 LiDAR sectors / 3.5 m, goal distance / 8, goal angle / π, last v / 0.22, last ω / 1.5.
* Actions (15, discrete): v ∈ {0, 0.11, 0.22} m/s × ω ∈ {±1.5, ±0.75, 0} rad/s.
* Reward (v1): 10 · (progress toward target) − 0.01 per step, −20 collision, +20 goal (0.25 m), 500-step episode cap.
  The ω-penalty models (v2) add −k·|Δω| − k·|ω|·1[|ω| > 1]; the structure follows Long et al. (2018).
* PPO (SB3 `MlpPolicy` 64×64): n_steps 512 × 8 envs, batch 256, lr 3e-4, γ 0.99, λ 0.95, clip 0.2, entropy 0.01, 1 M steps, seeds 0/1/2.
* Training maps are random (8 × 8 m: U-traps, corridors, clutter, pop-up pillars, 0–2 pedestrians); test levels never appear in training.
* Evaluation: test seeds 90000 + episode, pedestrians 0.8 m/s, 120 s limit, deterministic policy.
* Pass rule: every training seed ≥ 80 % success on that level.

## References and credits

* Test levels C1–C4 follow Sharma, Lee, Andrews, Hadžić (Nokia Bell Labs), *Hybrid Classical/RL Local Planner for Ground Robot Navigation*; the Hybrid switching rule is based on the same work.
* BARN maps: Perille, Truong, Xiao, Stone, *Benchmarking Metric Ground Navigation*, IEEE SSRR 2020 (converted to this 2D simulator).
* Subgoals: Trott, Zheng, Xiong, Socher, *Keeping Your Distance: Solving Sparse Reward Tasks Using Self-Balancing Shaped Rewards* (Sibling Rivalry), NeurIPS 2019; Gao et al., *Mapless navigation via hierarchical reinforcement learning with memory-decaying novelty*, Robotics and Autonomous Systems 182, 104815, 2024.
* Turning penalty: Long et al., *Towards optimally decentralized multi-robot collision avoidance via deep reinforcement learning*, ICRA 2018.
* Pedestrian motion: Xie & Dames, *DRL-VO: Learning to Navigate Through Crowded Dynamic Scenes Using Velocity Obstacles*, IEEE Transactions on Robotics, 2023.
* PPO / RecurrentPPO: Stable-Baselines3 and sb3-contrib.

---

## 中文說明

**問題：** 一台小型差速機器人（TurtleBot3 Burger，0.22 m/s，360° 光達），PPO 在導航裡應該扮演什麼角色？

**答案：** 當傳統導航架構裡的「快速反射」，而不是取代它。單獨用 PPO 只過 8 關裡的 1 關；它的每一種失敗都需要不同的修法（A* 子目標、重新規劃、轉彎懲罰、DWA 當安全網）。最後的系統裡，PPO 只在路被擋住、或有東西朝車子過來時才接手。

### 每個方法解決什麼問題

| 步驟 | 方法 | 要解決的問題 | 做法 | 解決了什麼 | 還沒解決 |
|---|---|---|---|---|---|
| 0 | **PPO**（純 RL、不用地圖） | 基準：學出來的策略能不能自己導航？ | 輸入 28 個數字（24 個光達扇區、目標距離與角度、上一步 v、ω），輸出 15 個動作；一次決策約 0.7 ms | 反應快；C3 98 % | U 形死路（局部最小值）：U0.5 70 %、U1.5 0 %；**1/8** |
| 1 | **Count-based 重訪懲罰**（β = 0.01） | PPO 在 U 形死路裡打轉 | 同一個 0.3 m 格子待超過 10 次就開始扣分 | U0.5 70 → 99 %、U1.5 0 → 51 %、C2 42 → 99 %、BARN 39 → 72 %；**3/8** | U2.5 0 %、C1 0 % |
| 2 | **A* 子目標 + PPO**（只規劃一次） | 要先遠離目標才能走出死路 | A* 在已知地圖上找路，PPO 只追前方約 1 m 的路點 | 三種 U 形死路全部 100 %、BARN 89 % | C2 18 %（突然出現的柱子不在路線裡）、C1 38 %（切牆角）；**3/8** |
| 3 | **A* 每秒重新規劃** | 路線過期：規劃後才出現的障礙物 | 每秒把光達看到的點標進地圖重新規劃 | A*+PPO 的 C2 18 → 89 %；**4/8** | C1 47 %、BARN 89 % |
| 4 | **ω 轉彎懲罰**（k = 0.02） | C1：子目標已經在牆角後面，PPO 急轉切到牆角 | 獎勵扣 k·\|Δω\| 和急轉 k·\|ω\|（\|ω\| > 1） | C1 62 → 95 %（種子 0）；急轉步數 5.7 → 1.0 % | 偶爾還是會碰牆角 |
| 5 | **Hybrid**（平常 DWA，路被擋住換 PPO） | A*+DWA 靜態地圖很穩但閃不了會動的東西；A*+PPO 靜態地圖比較弱 | 連續 3 次（0.6 s）檢查到路線 0.12 m 內有障礙就換 PPO，一次沒擋就換回 DWA；PPO 不重新訓練 | **6/8**（A*+PPO 4/8、A*+DWA 7/8）；C1 更平順；Gazebo **20/20** | C3b 迎面行人 0 % |
| 6 | **行人運動預測**（受 DRL-VO 啟發） | 單張光達畫面分不出行人和柱子，所有方法都撞上迎面行人 | 追蹤光達點群、估速度、等速預測 3 秒；預測位置膨脹 0.6 m 放進 A* 地圖，每 0.4 秒重新規劃；有東西在 3 m 內靠近時 Hybrid 換 PPO；PPO 看不到速度、不重新訓練 | C3b 0.4 m/s：A*+PPO 16 → 88 %、Hybrid 0 → 75 %、A*+DWA 0 → 58 %；0.8 m/s：59 %、62 %、10 %（原本全部 0 %） | 0.8 m/s 沒有任何方法達到 80 % 過關標準 |

### 回到目標：RL 具體幫了什麼？

* **有幫助：** 面對朝車子過來的東西。DWA 預演時把所有障礙物當成靜止，而且離軌跡 0.4 m 以外的東西不影響分數，所以遇到不會停的迎面行人，它不是太晚反應，就是停在行人面前。加了預測之後，A*+PPO 在 0.4 m/s 是 88 %（A*+DWA 58 %），0.8 m/s 是 59 %（A*+DWA 10 %）。而且同一個 PPO 模型在 Hybrid、行人預測、Gazebo 裡都沒有重新訓練。
* **沒有幫助：** 規劃（死路要靠 A* 子目標）、靜態地圖（A*+DWA 比較好）、對延遲的耐受度（0.6 s 控制延遲：A*+PPO 52 %，A*+DWA 和 Hybrid 100 %，快速測試）。
* **結論：** 給 PPO 一個近的目標（A*）、一條新的路線（重新規劃）、一張傳統的安全網（DWA），只在有東西朝車子過來時讓它出手。

### 其他

* 限制：模擬器的加速度上限是假設值；真車的輪速耦合沒有加進模擬，15 個動作裡有 6 個真車做不到；測試的行人是等速直線走，正好是預測器最有利的情況；每個種子 40 回合，59 % 和 62 % 這種差距沒有意義。
* 過關數的兩種算法：簡報（和上面的總表）把 C4 換成 C3b；`RESULTS.md` 用 C4。每個方法都過 C4、都沒過 C3b，所以 `RESULTS.md` 的過關數剛好都多 1。
* 行人預測和模型誤差測試的程式有附上（`predict_pipeline.py`、`mismatch_eval.py`），但每回合紀錄沒有附上，這個 repo 裡也還沒重跑過；數字來自簡報。
* 想確認「在你的電腦上會得到一樣的答案」：進 `sim2d_levels` 資料夾執行 `python verify.py`，應該看到 `ALL MATCH`。用附上的模型考試是逐回合完全一樣的；重新訓練會得到「差不多但不完全一樣」的模型，所以模型本身也一起附上。
* 每個實驗怎麼練、怎麼考、結果在哪個資料夾：`EXPERIMENTS.md`。Gazebo 的 ROS 2 套件在 `gazebo/barn_gazebo/`（安裝說明是中文）。
