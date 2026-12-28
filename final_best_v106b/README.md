# 中药处方推荐 V106b 最终源代码包

最终线上 F1@5 = **0.19427398889596653**，较热门基线 0.17427 提升 **11.48%**；提交时榜单第 12 名，截至 2026-12-28 最新榜单第 15 名（排名会随其他队伍提交变化）。

## 1. 最终方案

最终文件 = `0.85 × V79（5 折融合底座重排分） + 0.15 × V102a（一致 10 折底座重排分）`，再叠加：

- 全局折内去重 PMI：`eps=5.0`；
- 症状局部核 PMI：top-400 近邻、`eps=2.0`、局部权重 0.35；
- top-15 候选逐位贪心：锁定第 1 名，`gamma=0.06`。

最终提交文件为 `submission_v106b_w15_loc35.csv`（6,753 行）。

## 2. 目录说明

| 文件/目录 | 作用 |
|---|---|
| `final_v106b.py` | 最后一段的独立完整代码：混合 → PMI 贪心 → 6 项校验；在缓存输入上可独立运行 |
| `v28_fixed_weights.json` | Stage-1 固定的 18 路融合权重（`avg_w` 与每折 `fold_ws`），模型顺序见文件内 `model_order`；非零权重共 14 路 |
| `pipeline/` | 产生上游缓存的 17 个脚本，按第 4 节顺序运行 |
| `submission_v106b_w15_loc35.csv` | 最终提交文件（6,753 行） |
| `requirements.txt` | 原训练环境的 pip freeze |
| `environment.txt` | 原训练环境与本次最终复现环境 |
| `README_original.md` | 开发阶段原始 README（保留作对照） |

## 3. 运行环境

原训练环境：Python 3.10.22，NVIDIA GeForce RTX 3050 Laptop GPU（驱动 581.83）。完整依赖见 `requirements.txt`。

本次最终复现环境（2026-12-28，仅运行最后一段）：Windows 11，Python 3.12.16，torch 2.15.0+cpu，numpy 2.5.4，pandas 3.1.1，scipy 1.18.1，scikit-learn 1.9.1。最终脚本在纯 CPU 上约 9 秒完成，输出与提交文件逐行集合差异为 0。

## 4. 快速运行最后一段

项目根目录需包含 `data/`、`features/`、`result/`：

```
data/items.csv
data/symptoms.csv
data/user_features.csv
data/train_interactions.csv
data/test.csv
features/symptom_bge.npz
result/v79/v79_scores.npz
result/v102/v102_scores.npz
```

设置环境变量并运行：

```powershell
$env:HERB_ROOT = "D:\Jupyter\Herb_Recommendation_2026"
python final_best_v106b\final_v106b.py
```

输出为项目根目录下的 `submission_v106b_w15_loc35_REPRO.csv`。脚本末尾会自动打印：

- 行数、Top-10 集中度、覆盖药材数；
- 与已提交 `submission_v106b_w15_loc35.csv` 的逐行集合差异（应为 0）。

## 5. 从上游缓存开始的 pipeline 顺序

> 所有脚本都假设项目根目录有 `data/`、`features/`、`result/`；折划分一律是 `KFold(5, shuffle=True, random_state=42)`（10 折版同种子）。

| 顺序 | 产出缓存 | 脚本 |
|---|---|---|
| 1 | `result/oof_ease.npy, test_ease.npy`（EASE） | `run_v21.py` |
| 2 | `result/oof_v15.npy, test_v15.npy`（v15 原版） | `run_v15_bagged.py` |
| 3 | `result/v46/*_v12b_dedup.npy`、`*_v13_dedup.npy`、`*_v26_dedup.npy` | `v46_v12b.py`、`v46_v13.py`、`v46_v26.py` |
| 4 | `result/v49/*_v15_dedup.npy` | `v49_v15.py` |
| 5 | `result/v50/*_v12b_dedup_len.npy`、`*_v13_dedup_len.npy` | `v50_v12b.py`、`v50_v13.py` |
| 6 | Stage-1 固定融合权重 | `v28_fixed_weights.json`（不用再搜） |
| 7 | `result/v79/v79_scores.npz` | `run_v79_v15s1_soft.py` |
| 8 | `result/v90/v90_10fold_m456.npz` | `run_v90_10fold_core.py` |
| 9 | `result/v102/v102_scores.npz` | `run_v102_full_10fold.py`（约 30 分钟 GPU） |
| 10 | 最终文件 | `final_v106b.py` |

`pipeline/` 还保留了 `build_v106_followups.py`、`build_v107_pure_rocket.py`，用于复现参数扫描/后续版本；最终锁定 V106b 不需要它们。

## 6. 复现注意事项

1. **没有“一个脚本从原始数据一键到最终结果”**：基模型是多轮实验逐步迭代得到的，因此按第 5 节分步运行。最后一段 `final_v106b.py` 可独立复现。
2. `v28_scores.npz` 由早期实验脚本产出，该脚本没有单独保留；方法为“每折前向贪心（可重复，约 60 步）直接优化 F1@5”，结果已导出为 `v28_fixed_weights.json`。`run_v79_v15s1_soft.py` 需要同样的 `fold_ws / avg_w` 两个数组（原脚本读 `result/v42/v28_scores.npz`，可用 JSON 自行写回 npz）。
3. 步骤 2 的 `run_v15_bagged.py` 是 v15 早期原版；V79 中 v15-S1 使用 `0.8×原版 + 0.2×去重版(v49)`。若原版缓存缺失，可只用去重版代替，线上预计略低（实测 100% 去重替换比 20% 混合差）。
4. 数据与特征：`data/*.csv`、`features/symptom_bge.npz`（BGE 对症状名的 512 维句向量）；`features/herb_bge.npz` 为药名向量。竞赛数据未随代码包分发，需从课程/竞赛平台获取。
5. 外部药典知识、TCM-MKG、古籍文本、条件药组补全网络等方向均做过实验，但在本任务中未带来线上增益，未进入最终方案；详见项目根目录的 `V*.md` 与报告。
6. 最终复现日志见提交包的 `03_运行日志/final_v106b_repro.log`。日志显示：6,753 行，Top-10 59.64%，覆盖 218 味，逐行集合差异 0；另有 2 行仅推荐顺序不同，F1@5 与顺序无关。

## 7. 版本记录

| 版本 | 关键改动 | 线上 F1@5 |
|---|---|---:|
| V55 | 18 路固定权重 + LGBMRanker | 0.1937620925 |
| V79 | v15-S1 20% 温和去重 | 0.1940303074 |
| V98a | 全局 PMI 贪心 | 0.1940763183 |
| V100a | PMI 甜点 `eps=5, gamma=0.06` | 0.1940866253 |
| V104 | 融入 10% V102a | 0.1941032235 |
| V105 | 加入 25% 局部核 PMI | 0.1942194953 |
| V106e | 局部核收紧 `m=250, loc=35%` | 0.1942339510 |
| **V106b** | **w102=15%, loc=35%, m=400** | **0.1942739889** |
| V107a | 后续验证版本（低于 V106b） | 0.1942316797 |

## 8. 数据与代码可用性

- 代码：本包 `final_v106b.py`、`pipeline/` 与 `v28_fixed_weights.json`。
- 数据：课程/竞赛提供的 `data/` 与预训练向量；本包不分发原始数据。
- 日志：随提交包 `run_logs.zip` 提供最终复现日志、校验日志、线上成绩汇总与开发阶段原始 `.log`。
