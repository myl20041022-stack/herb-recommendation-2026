# 中药处方推荐（Herb Recommendation 2026）

课程项目：WEB 搜索与推荐系统导论 · 课程设计报告

- GitHub 仓库：<https://github.com/myl20041022-stack/herb-recommendation-2026>
- 报告内“代码链接”字段：<https://github.com/myl20041022-stack/herb-recommendation-2026>

**最终线上 F1@5 = `0.19427398889596653`**，较热门基线 `0.17427` 提升 **11.48%**，最终榜单第 **15** 名。

## 任务与结果

给定患者的症状集合（390 个症状），从 805 味中药材中推荐 5 味组成处方。训练集 27,012 条，测试集 6,753 条，真实处方平均 6.5 味。评价指标为逐记录 F1@5：

```
F1@5 = (1/N) · Σ_u  2·|R_u ∩ G_u| / (5 + |G_u|)
```

训练集中 35.4% 的记录处方完全相同，随机 5 折时约 30.9% 的验证行见过完整处方，常规 OOF 会系统性偏高。本项目花了不少精力重建离线评估，再用它来指导线上迭代。

## 方法

1. **Stage-1：18 路异构底座 + 固定权重融合**
   EASE、Ridge、SetLightGCN-Transformer、Clean/Deep SwiGLU、SetLightGCN-DCN、MultiDAE、Distill 系列、DenseCross 系列等，每路 5 折 × 3 种子；输出经 z-score 与符号保持的 1.05 次幂变换后，按每折前向贪心融合，权重由 V28 确定后冻结。
2. **Stage-2：LGBMRanker 重排**
   取融合分数 top-30，构造 13 维查询内共识特征（基础分、排名、分差、模型间标准差、家族分数、投票率、条件兼容度、相似度、流行度），LightGBM lambdarank，3 种子平均，α 由嵌套 5 折在 [0, 0.14] 内选择。
3. **5 折与 10 折低权重融合**
   把 v12b-M4/M5/M6 等主力升级为 10 折 × 3 种子，得到一致 10 折的 V102a；最终按 `0.85·V79 + 0.15·V102a` 混合分数。权重到 18% 时会把 12 条“脱发”样本的川芎批量换成只出现 2 次的冬虫夏草，线上掉约 0.00013，因此锁定 15%。
4. **集合级配伍重排（改动最大）**
   在 top-15 候选上固定第 1 名，其余 4 位逐位贪心。全局 PMI 在每折内按去重权重统计（ε=5，对角置 0 后除以矩阵标准差，5 折平均）；症状局部核 PMI 用症状向量检索 top-400 近邻（权重 `sim²·dw`，ε=2），按全局子矩阵标准差缩放；两者按 `0.65 : 0.35` 混合后，以 `γ = 0.06` 作为贪心增益。

最终提交：`final_best_v106b/submission_v106b_w15_loc35.csv`（6,753 行）。

## 仓库结构

```
.
├── README.md
├── final_best_v106b/            # 最终 V106b 的代码与提交文件
│   ├── final_v106b.py           # 最后一段独立代码：混合 → PMI 贪心 → 6 项校验
│   ├── pipeline/                # 产生上游缓存的 17 个脚本
│   ├── v28_fixed_weights.json   # Stage-1 固定融合权重
│   ├── submission_v106b_w15_loc35.csv
│   ├── requirements.txt         # 原训练环境 pip freeze
│   ├── environment.txt
│   ├── README.md                # 代码包说明（运行顺序、注意事项）
│   └── SHA256SUMS.txt
├── logs/                        # 运行日志与结果记录
│   ├── final_v106b_repro.log    # 2026-12-28 独立复跑日志
│   ├── final_v106b_validation.log
│   ├── online_results_summary.csv
│   ├── README_日志说明.md
│   └── raw_logs/                # 188 个开发阶段原始 .log
└── docs/
    └── 中药处方推荐_课程设计报告.pdf
```

## 快速复现（最后一段）

`final_v106b.py` 只读缓存，纯 CPU 即可运行。项目根目录需准备：

```
data/items.csv  data/symptoms.csv  data/user_features.csv
data/train_interactions.csv  data/test.csv
features/symptom_bge.npz
result/v79/v79_scores.npz
result/v102/v102_scores.npz
```

```powershell
$env:HERB_ROOT = "<你的项目根目录>"
python final_best_v106b/final_v106b.py
```

本机复跑（Python 3.12.16，torch 2.15.0+cpu，numpy 2.5.4，pandas 3.1.1，scipy 1.18.1，scikit-learn 1.9.1）约 **9 秒**，结果：

- 输出 `submission_v106b_w15_loc35_REPRO.csv`，6,753 行，Top-10 集中度 59.64%，覆盖药材 218 味；
- 与提交文件逐行集合比较差异 **0**；另有 2 行仅推荐顺序不同（F1@5 与顺序无关）；
- 参考文件为 LF、复现文件为 CRLF，字节级 SHA256 不同，以逐行集合差异为一致性判据。

完整重训需按 `final_best_v106b/README.md` 的顺序运行 `pipeline/` 下的 17 个脚本，其中 `run_v102_full_10fold.py` 约需 30 分钟 GPU（原环境：Python 3.10.22，RTX 3050 Laptop GPU，torch 2.5.1+cu121）。

## 数据说明

本仓库**不包含**竞赛提供的原始数据（`data/`）、预训练向量（`features/`）与中间缓存（`result/`），它们需从课程/竞赛平台获取。代码按原样保留，未针对公开数据做改动。

## 主要版本

| 版本 | 关键改动 | 线上 F1@5 |
|---|---|---:|
| 热门基线 | 两塔内积 | 0.174270 |
| V55 | 18 路固定权重 + LGBMRanker | 0.193762 |
| V79 | v15-S1 20% 温和去重 | 0.194030 |
| V98a | 全局 PMI 贪心 | 0.194076 |
| V100a | PMI 甜点 `ε=5, γ=0.06` | 0.194087 |
| V104 | 融入 10% V102a | 0.194103 |
| V105 | 加入 25% 局部核 PMI | 0.194219 |
| V106e | 局部核收紧 `m=250, loc=35%` | 0.194234 |
| **V106b** | **w102=15%, loc=35%, m=400** | **0.194274** |
| V107a | 后续验证（低于 V106b） | 0.194232 |

收益拆分（V55 → V106b，累计 +0.000512）：样本去重约 +0.000268（最大），PMI 线约 +0.000187（全局 0.000056 + 局部核 0.000116 + 核收紧 0.000015），其余约 +0.000057 来自 10 折融合。

## 报告

[课程设计报告 PDF](docs/中药处方推荐_课程设计报告.pdf)（7 页）

## 说明

- 外部药典知识、知识图谱、古籍文本、条件药组补全网络等方向做过实验，均未带来线上增益，未进入最终方案，负结果保留在 `logs/raw_logs/` 与报告中。
- 本项目仅用于课程作业与学术交流；第三方数据、预训练模型与开源工具遵循各自的许可协议。
