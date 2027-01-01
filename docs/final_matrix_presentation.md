# Final success matrix (%)

Bold = passed (every training seed ≥ 80 %). 40 episodes per level per seed (BARN: 50 maps; prediction rows 40), pedestrians 0.8 m/s. † seed 0 only.

| Group | Method | U-0.5 | U-1.5 | U-2.5 | C1 | C2 | C3 | C3b | BARN | Passed | seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Map-free | PPO | 70 | 0 | 0 | 0 | 42 | **98** | 3 | 39 | 1/8 | 3 |
| Map-free | PPO + curiosity (β=0.01) | **99** | 51 | 0 | 0 | **99** | **100** | 30 | 72 | 3/8 | 2 |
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
