> **註（打包時加上）**：這是最早給你在自己電腦上跑的操作說明，保留原文。之後有兩處更新：
> 1. 過關定義改為「每個訓練種子成功率 ≥ 80%」（不用 Wilson）；`eval_levels.py` 與 `make_tables.py` 已是新定義。
> 2. 正式結果表改用每關 40 回合（BARN 50 張圖），見 `../RESULTS.md`、`../EXPERIMENTS.md`。

# 過關挑戰：2D 模擬實驗（在自己的電腦上跑）

這個資料夾是「有沒有一個導航方法能過全部關卡」的完整實驗：
訓練 3 種 PPO 模型（各 3 個隨機種子），再讓 6 種方法考 8 個關卡，最後產生過關表。
**不需要 ROS、不需要 Gazebo、不需要螢幕或顯示卡**，只要 Python。

## 一、安裝（只做一次）

1. 打開 **Anaconda Prompt**（開始選單搜尋 Anaconda Prompt）。
2. 進到這個資料夾：
   ```
   cd "C:\Users\cheeh\car control project\sim2d_levels"
   ```
3. 建一個乾淨的環境並安裝套件（大約 5–10 分鐘）：
   ```
   conda create -n nav2d python=3.11 -y
   conda activate nav2d
   pip install -r requirements.txt
   ```

## 二、先試跑（約 10–20 分鐘）

```
conda activate nav2d
python run_all.py --quick
```

跑完會出現 `results2_quick\pass_table.md`。這一步只是確認程式在你的電腦上能跑，**數字沒有意義**（模型只練了幾萬步）。
跑完跟 Claude 說一聲，Claude 會讀 `run_log.txt` 確認沒問題。

## 三、正式跑（估計 5–8 小時，建議睡前開始）

```
conda activate nav2d
python run_all.py
```

- 先把電腦的「睡眠」關掉（設定 → 系統 → 電源 → 螢幕與睡眠 → 插電時睡眠：永不），不然跑到一半會停。
- 可以隨時按 Ctrl+C 中斷；再執行一次同樣的指令，已經訓練好的模型會自動略過，接著做。
- 進度看終端機，或打開 `run_log.txt`。
- 最花時間的是 3 個 PPO+LSTM 模型（LSTM 訓練比一般 PPO 慢很多）。如果時間不夠，可以先跑 `python run_all.py --lstm-steps 500000`，但報告要寫明 LSTM 練得比較少。

跑完後資料夾裡會有：

| 資料夾 | 內容 |
|---|---|
| `models2\` | 9 個訓練好的模型與學習紀錄（`*_log.csv`） |
| `results2\` | 主要結果：`pass_table.md`（過關表）、`episodes.csv`（每回合）、`traj_*.png`（軌跡圖）、`barn_by_map.csv` |
| `results2\analysis\` | **失敗分析與 PPO 定位**：`analysis.md`（定位表、失敗類型、反應時間等）＋ 10 種圖（過關熱力圖、失敗類型、失敗地點、U 深度、BARN 難度、行人速度、重新規劃、撞前速度、時間序列、學習曲線） |
| `results2_replan\` | 對照：A* 每秒重新規劃（像 Nav2） |
| `results2_ped0.5\`、`results2_ped1.2\` | 敏感度：行人速度 0.5、1.2 m/s |

跑完跟 Claude 說「跑完了」，Claude 會直接從這個資料夾讀結果、做分析。

## 檔案說明

| 檔案 | 用途 |
|---|---|
| `run_all.py` | 一鍵執行全部 |
| `levels.py` | 8 個測試關卡（U 形 ×3、C1–C4、BARN） |
| `train_env2.py` | 訓練用的隨機地圖（不會出現考試關卡） |
| `train_levels.py` | 訓練 PPO／PPO+LSTM |
| `planners2.py` | 6 種方法 |
| `eval_levels.py` | 考試、產生過關表 |
| `episode2.py` | 每回合記錄失敗細節（撞到什麼、卡住或繞圈、反應時間、繞過時間、前方距離） |
| `analyze_levels.py` | 產生失敗分析圖與 PPO 定位表（可單獨重跑，不用重新考試） |
| `barn_maps.npz` | BARN 50 張地圖（由 BARN 原始檔轉換） |
| 其他 `.py` | 共用零件：模擬器、A*、DWA |

## 過關定義（跑之前就定好）

每個訓練種子在每一關跑 200 回合（BARN 500 回合），成功率的 Wilson 95% 信賴區間下限 ≥ 90% 才算這個種子過關；
3 個種子都過，這個方法在這一關才打勾。
