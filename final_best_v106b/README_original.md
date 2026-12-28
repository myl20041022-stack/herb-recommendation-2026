# 最好那次（V106b，线上 F1@5 = 0.19427398889596653）完整代码包

## 一句话
最终文件 = `0.85 × V79底座重排分 + 0.15 × V102a(一致10折)重排分` → **全局PMI + 症状局部核PMI 逐位贪心**。

## 目录说明
| 文件 | 作用 |
|---|---|
| `final_v106b.py` | **最后一段的独立完整代码**（混合 → PMI 贪心 → 6 项校验）。已验证：对缓存输入运行后与已提交的 `submission_v106b_w15_loc35.csv` **逐行 0 差异** |
| `v28_fixed_weights.json` | Stage-1 固定的 18 路融合权重（`avg_w` 与每折 `fold_ws`），模型顺序见文件内 `model_order`；非零权重共 14 路 |
| `pipeline/` | 产生上游缓存的脚本（按下面顺序运行） |

运行最后一段（只需缓存，CPU 约 30 秒）：
```
set HERB_ROOT=<项目根目录>        # 含 data/ features/ result/
python final_v106b.py
```

## 需要的缓存与对应脚本（运行顺序）
> 所有脚本都假设项目根目录有 `data/ features/ result/`；折划分一律是 `KFold(5, shuffle=True, random_state=42)`（10 折版同种子）。

| 顺序 | 产出缓存 | 脚本 |
|---|---|---|
| 1 | `result/oof_ease.npy, test_ease.npy`（EASE） | `run_v21.py` |
| 2 | `result/oof_v15.npy, test_v15.npy`（v15 原版，S1/S2/S3） | `run_v15_bagged.py`（早期版本） |
| 3 | `result/v46/*_v12b_dedup.npy`、`*_v13_dedup.npy`、`*_v26_dedup.npy`（去重版基模型） | `v46_v12b.py`、`v46_v13.py`、`v46_v26.py` |
| 4 | `result/v49/*_v15_dedup.npy`（去重版 v15） | `v49_v15.py` |
| 5 | `result/v50/*_v12b_dedup_len.npy`、`*_v13_dedup_len.npy`（去重+长度加权） | `v50_v12b.py`、`v50_v13.py` |
| 6 | Stage-1 固定融合权重 | 见 `v28_fixed_weights.json`（不用再搜） |
| 7 | `result/v79/v79_scores.npz`（V79：18 路底座 + 13 维 LGBMRanker + 嵌套 alpha） | `run_v79_v15s1_soft.py` |
| 8 | `result/v90/v90_10fold_m456.npz`（10 折 v12b-M4/M5/M6） | `run_v90_10fold_core.py` |
| 9 | `result/v102/v102_scores.npz`（一致 10 折底座 + 10 折重排） | `run_v102_full_10fold.py`（内含 v26-M2/M3、v15-S1 的 10 折训练，约 30 分钟 GPU） |
| 10 | 最终文件 | `final_v106b.py`（或 `pipeline/build_v107_pure_rocket.py`，同一逻辑加参数扫描） |

## 诚实说明（请同学注意）
1. **没有"一个脚本从原始数据一键到最终结果"**：基模型是多轮实验逐步迭代得到的，所以按上表分步运行。每一步我们都存了缓存，最后一段 `final_v106b.py` 是可独立复现的。
2. `v28_scores.npz`（Stage-1 权重）当初由早期实验脚本产出，该脚本没有单独保留；方法是"每折前向贪心（可重复，约 60 步）直接优化 F1@5"，结果已导出为 `v28_fixed_weights.json`，`run_v79_v15s1_soft.py` 需要的是同样的 `fold_ws / avg_w` 两个数组（原脚本读 `result/v42/v28_scores.npz`，可用 json 自行写回 npz）。
3. 步骤 2 的 `run_v15_bagged.py` 是 v15 的早期原版；V79 里 v15-S1 用的是 `0.8×原版 + 0.2×去重版(v49)`。若原版缓存缺失，可只用去重版代替，线上预计略低（我们实测去重 100% 替换会比 20% 混合差）。
4. 数据与特征文件：`data/*.csv`、`features/symptom_bge.npz`、`features/herb_bge.npz`（BGE 对症状名/药名的 512 维句向量）。
5. 线上历程：V55 0.19376 → V79 0.19403 → V98a(PMI) 0.19408 → V100a 0.19409 → +10折 0.19410 → +局部核PMI 0.19422 → **V106b 0.19427**。
