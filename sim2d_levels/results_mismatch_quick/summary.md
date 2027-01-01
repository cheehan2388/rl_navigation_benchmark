# Model-mismatch sweep (A* replan 1 Hz)

Success % over levels u15, c1, c2, c3, barn.

## LiDAR noise σ (m) / dropout

| strength | A*+DWA | A*+PPO | Hybrid |
|---|---|---|---|
| (0.0, 0.0) | 100 | 100 | 100 |
| (0.03, 0.05) | 100 | 96 | 92 |
| (0.06, 0.1) | 100 | 96 | 96 |
| (0.1, 0.2) | 100 | 96 | 100 |

## control delay (s)

| strength | A*+DWA | A*+PPO | Hybrid |
|---|---|---|---|
| 0 | 100 | 100 | 100 |
| 1 | 100 | 84 | 100 |
| 2 | 100 | 68 | 100 |
| 3 | 100 | 52 | 100 |

## achieved speed (× command)

| strength | A*+DWA | A*+PPO | Hybrid |
|---|---|---|---|
| 1.0 | 100 | 100 | 100 |
| 0.85 | 100 | 96 | 100 |
| 0.7 | 100 | 96 | 100 |
| 0.55 | 100 | 100 | 100 |

## acceleration limit (× nominal)

| strength | A*+DWA | A*+PPO | Hybrid |
|---|---|---|---|
| 1.0 | 100 | 100 | 100 |
| 0.5 | 100 | 92 | 100 |
| 0.25 | 100 | 84 | 100 |
| 0.12 | 84 | 28 | 84 |

## real wheel-speed limit

| strength | A*+DWA | A*+PPO | Hybrid |
|---|---|---|---|
| False | 100 | 100 | 100 |
| True | 100 | 96 | 100 |

## localisation noise σ (m / rad)

| strength | A*+DWA | A*+PPO | Hybrid |
|---|---|---|---|
| (0.0, 0.0) | 100 | 100 | 100 |
| (0.03, 0.03) | 100 | 92 | 96 |
| (0.06, 0.06) | 100 | 92 | 100 |
| (0.1, 0.1) | 96 | 92 | 100 |
