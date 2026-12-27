# RL Navigation Benchmark: when does PPO help a mobile robot?

Part 1 of the project *"Take Me to the chair nearest to the table: Scene Graph Item Search and PPO Navigation in a Digital Twin"*.

A TurtleBot3-Burger-sized differential-drive robot (0.22 m/s, radius 0.11 m, 24-sector LiDAR) must reach a goal in
U-shaped dead ends, a winding corridor, a pop-up obstacle, pedestrians and 50 BARN maps. We compare pure RL (PPO,
PPO+LSTM, PPO + a revisit penalty), classical planners (DWA, A*+DWA) and combinations (A* subgoal + PPO, and a
Hybrid where DWA drives and PPO takes over when the path is blocked). The same code then drives the robot in Gazebo.

This repository contains everything needed to **re-create every number, table and video** of the 2D benchmark
(simulator, test levels, all trained models, every per-episode result file, the scripts), plus the ROS 2 / Gazebo
package that runs the same planners on the BARN worlds.

## Demo: Gazebo (BARN worlds, Hybrid DWA→PPO)

| BARN world 18 | BARN world 126 |
|---|---|
| ![BARN 18](docs/media/barn_18_top.gif) | ![BARN 126](docs/media/barn_126_top.gif) |
| **BARN world 168** | **BARN world 294** |
| ![BARN 168](docs/media/barn_168_top.gif) | ![BARN 294](docs/media/barn_294_top.gif) |

TurtleBot3 Burger in Gazebo (ROS 2 Jazzy + Gazebo Harmonic), top view, ×3 speed. The red ring and line mark the robot
and its path (added afterwards for visibility); the blue dot is the start, the green disc is the goal area (1 m, the
BARN success radius). The policy is the 2D Hybrid with its trained PPO model, unchanged.

<img src="docs/media/barn_168_chase.jpg" width="480" alt="Gazebo 3D view of BARN world 168">

**Result: 20 of 20 BARN worlds reached** (worlds 0, 18, 30, 48, 60, 78, 90, 108, 126, 138, 156, 168, 186, 204, 216,
234, 246, 264, 276, 294; one run each, about 45–50 s of simulated time per run).
[Last frame of every run](docs/media/barn_gazebo_20_final_frames.jpg) ·
[all 40 videos (top + chase view)](docs/media/gazebo_videos/).
How to run it yourself: [Gazebo section](#gazebo-barn-worlds-ros-2-jazzy--gazebo-harmonic) below.

Caveats: the BARN challenge uses a Jackal (about 0.5 m wide); the Burger (about 0.18 m) passes more easily, so these
numbers are **not comparable with the BARN leaderboard**. The 20 worlds are part of the same 50-map subset used in the
2D tests, so they are not unseen maps. The per-run log (`~/barn_results.csv` written by `barn_eval`) is not in the
repository; the videos are the record.

## Demo: 2D simulator (U-shaped dead ends)

![U-trap: revisit penalty vs A* subgoal](docs/media/utrap_revisit_vs_subgoal.gif)

Top row: pure PPO with the revisit penalty escapes the 0.5 m U-trap but not the 1.5 m and 2.5 m ones.
Bottom row: A* subgoal + PPO (the A* path is the grey dashed line) passes all three.

![test levels](docs/figures/test_levels.png)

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

## Headline result

See [RESULTS.md](RESULTS.md) for the full table (generated, not hand-written). Summary (levels passed out of 8; pass = every training seed ≥ 80 % success):

| Method | Uses a map? | Passed |
|---|---|---|
| PPO (pure RL) | no | 2/8 |
| PPO + LSTM | no | 2/8 |
| PPO + revisit penalty ("curiosity", β = 0.01) | no (own footprints only) | 4/8 |
| A* subgoal + PPO, plan once | yes | 4/8 |
| Hybrid DWA→PPO, plan once | yes | 5/8 |
| Hybrid DWA→PPO, replan 1 Hz | yes | 7/8 |
| A* + DWA, replan 1 Hz | yes | 8/8 |

**Level set used in the presentation.** RESULTS.md counts C4 among the 8 levels and treats C3b (a head-on walker that
never stops) as an extra stress level. The presentation instead replaces C4, which every method passes, by C3b. With
that definition: A*+DWA replan 7/8, Hybrid replan 6/8, A*+PPO replan 4/8, A*+PPO plan once 3/8, revisit penalty
(β = 0.01) 3/8, pure PPO 1/8. Every method scores 0 % on C3b in this repository; the follow-up with pedestrian motion
prediction is not included here.

## Repository layout

```
README.md            this file
RESULTS.md           headline success matrix (generated by sim2d_levels/make_tables.py)
EXPERIMENTS.md       every experiment: question -> model folder -> train command -> eval command -> result folder
requirements.txt     pinned versions
docs/figures/        maps, result figures, LSTM probe figures
docs/media/          demo GIFs and the 40 Gazebo videos (docs/media/gazebo_videos/)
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
  eval_levels.py       main evaluation -> results_*/episodes.csv, pass_table.md
  episode2.py          one episode + failure details
  verify.py            reproducibility check
  make_tables.py       builds ../RESULTS.md
  tools/               figure / video / analysis scripts (write into sim2d_levels/tools_out/)
  models*/             trained models (.zip, Stable-Baselines3) + training logs + reward config
  results*/            per-episode CSV files, pass tables and configs of every evaluation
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

* Observation (28 numbers): 24 LiDAR sectors / 3.5 m, goal distance / 8, goal angle / π, last v / 0.22, last ω / 1.5.
* Actions (15, discrete): v ∈ {0, 0.11, 0.22} m/s × ω ∈ {±1.5, ±0.75, 0} rad/s.
* Reward (v1): 10 · (progress toward target) − 0.01 per step, −20 collision, +20 goal (0.25 m), 500-step episode cap.
* PPO (SB3 `MlpPolicy` 64×64): n_steps 512 × 8 envs, batch 256, lr 3e-4, γ 0.99, λ 0.95, clip 0.2, entropy 0.01, 1 M steps, seeds 0/1/2.
* Evaluation: test seeds 90000 + episode, pedestrians 0.8 m/s, 120 s limit, deterministic policy.
* Pass rule: every training seed ≥ 80 % success on that level. C3b / C4b are extra stress levels, not counted.

## Credits

* BARN maps: Perille, Truong, Xiao, Stone, *Benchmarking Metric Ground Navigation*, IEEE SSRR 2020 (converted to this 2D simulator).
* PPO / RecurrentPPO: Stable-Baselines3 and sb3-contrib.

Before publishing on GitHub, add a `LICENSE` file of your choice (e.g. MIT) and check the BARN dataset's own licence terms.

---

## 中文說明

這是「Take Me to the chair」專題第一部分（2D 模擬導航）的完整重現套件：程式、關卡地圖、所有訓練好的模型、每一回合的結果、產生結果的指令。

* Gazebo 示範：最上面的 GIF 是 Hybrid（DWA 開車、路被擋住才換 PPO）在 Gazebo 的 BARN 地圖上跑，20 張地圖全部到達；40 支完整影片在 `docs/media/gazebo_videos/`，ROS 2 套件在 `gazebo/barn_gazebo/`（安裝說明是中文）。
* 簡報的過關數把 C4 換成 C3b，所以和 `RESULTS.md` 的數字差一點，對照方式寫在上面的 *Level set used in the presentation*。
* 想確認「在你的電腦上會得到一樣的答案」：進 `sim2d_levels` 資料夾執行 `python verify.py`，應該看到 `ALL MATCH`。
* 想看完整結果表：`RESULTS.md`（由 `make_tables.py` 從 CSV 自動產生）。
* 想知道每個實驗怎麼練、怎麼考、結果在哪個資料夾：`EXPERIMENTS.md`。
* 用附上的模型考試是**逐回合完全一樣**的；重新訓練會得到「差不多但不完全一樣」的模型（PPO 訓練跨電腦無法逐位元重現），所以模型本身也一起附上。
