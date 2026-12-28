# 运行日志说明

本目录是最终提交 V106b（线上 F1@5 = 0.19427398889596653）的运行日志与结果记录。

## 文件说明

| 文件 | 内容 |
|---|---|
| `final_v106b_repro.log` | 2026-12-28 用最终脚本 `final_v106b.py` 在缓存输入上重新运行的完整日志：exit code、环境、耗时、stdout/stderr、逐行集合比较、SHA256 |
| `final_v106b_validation.log` | 最终提交文件的 6 项校验：6,753 行、user_id 对齐、无空值、每行 5 个互异合法药材、Top-10 集中度、覆盖药材数 |
| `online_results_summary.csv` | 从项目技术文档整理的线上成绩里程碑（含基线、正结果与主要负结果），含分数、相对基线提升与出处 |
| `raw_logs/` | 开发过程中保留的 188 个原始 `.log` 文件（按项目相对路径存放），包括 v5–v79 阶段与各诊断实验的终端输出 |

## 本次最终复现的结论

- 运行环境：Windows 11，Python 3.12.16，torch 2.15.0+cpu，numpy 2.5.4，pandas 3.1.1，scipy 1.18.1，sklearn 1.9.1。
- 运行耗时：约 8.8 秒（纯 CPU，仅使用 `data/`、`features/symptom_bge.npz`、`result/v79/v79_scores.npz`、`result/v102/v102_scores.npz` 缓存）。
- 输出：6,753 行，Top-10 集中度 59.64%，覆盖药材 218 味。
- 与已提交的 `submission_v106b_w15_loc35.csv` 逐行集合比较：不同行数 = 0。
- 有 2 行的 5 味药集合相同但推荐顺序不同；F1@5 与推荐顺序无关，因此不影响成绩。
- 两个文件的行尾不同（参考文件 LF，pandas 在 Windows 上写出的复现文件 CRLF），所以字节级 SHA256 不同；以逐行集合差异作为复现一致性判据。

## 关于原始日志的说明

- 原始日志是开发过程中的终端输出，覆盖早期基模型、重排器、去重/长度加权、外部知识、评估体系等实验；有些日志对应的是被线上证伪的版本，已由 `online_results_summary.csv` 和报告中的“负结果”说明。
- 后期部分实验在 WSL/GPU 环境运行，原始终端输出未完整落盘，项目以 `V*.md` 技术文档保留了成绩与配置；本目录的 `final_v106b_repro.log` 是对最终锁定代码的独立复跑，不依赖这些历史终端记录。
- 报告正文与源代码包中的 `final_best_v106b/README.md` 给出了完整 pipeline 的运行顺序；从原始数据全量重训需按该顺序运行 17 个脚本，其中 10 折训练约 30 分钟 GPU。

## 复现命令

```powershell
# 项目根目录需包含 data/、features/、result/，并已安装 requirements.txt
$env:HERB_ROOT = "D:\Jupyter\Herb_Recommendation_2026"
python final_best_v106b\final_v106b.py
```

输出文件为项目根目录下的 `submission_v106b_w15_loc35_REPRO.csv`。若需与提交文件比较：

```python
import pandas as pd, ast
a = pd.read_csv("submission_v106b_w15_loc35.csv")
b = pd.read_csv("submission_v106b_w15_loc35_REPRO.csv")
diff = sum(set(ast.literal_eval(x)) != set(ast.literal_eval(y)) for x, y in zip(a.item_ids, b.item_ids))
print("set difference rows =", diff)   # 应为 0
```
