# 九宫大成歌词驱动旋律预测

本项目是计算机音乐期末作业的一部分，目标是基于九宫大成数据集完成中文歌词驱动的旋律建模，并为后续旋律生成与曲牌风格相似度评价提供可复现的数据和模型流程。

当前仓库重点包含成员 A 的数据与特征工程产物，以及成员 B 的模型训练、评估和交接文档。

## 项目内容

- 从九宫大成原始 CSV 数据中筛选 10 个高频曲牌：`煞尾`, `尾聲`, `醋葫蘆`, `慶餘`, `上小樓`, `收尾`, `一枝花`, `新水令`, `端正好`, `粉蝶兒`。
- 构建音符级训练样本：396 首曲目，28,306 条音符样本。
- 按 `polyu_id` 分组划分 train/valid/test，避免同一曲目泄漏到多个 split。
- 训练两个监督学习任务：
  - `target_interval`：预测当前音相对上一音的音程差。
  - `target_duration`：预测当前音时值。
- 对比 Dummy、Logistic Regression 和 LightGBM，最终推荐 LightGBM。

## 目录结构

```text
src/
  data_prepare.py       # 成员 A：数据读取、统计和样本生成
  features.py           # 成员 A：特征工程
  modeling.py           # 成员 B：泄漏安全的建模工具
  train_baseline.py     # 成员 B：Dummy / Logistic Regression baseline
  train_lightgbm.py     # 成员 B：LightGBM 模型训练
  evaluate_models.py    # 成员 B：指标汇总

tests/
  test_features.py
  test_modeling.py
  test_training_scripts.py

outputs/
  processed/            # 处理后的样本和统计表
  figures/              # 数据统计图
  models/               # 指标、模型说明和交接文档
```

## 数据说明

原始数据目录 `JiuGongDataSet/` 不上传到 GitHub。复现成员 A 的完整数据处理流程时，需要在项目根目录手动放置：

```text
JiuGongDataSet/
  FINAL_SONGS.csv
  FINAL_NOTES.csv
  FINAL_BEATS.csv
  musicxml/
```

仓库已保留成员 A 输出的处理后样本：

```text
outputs/processed/note_samples.csv
```

因此如果只复现成员 B 的模型训练，可以直接使用该文件。

## 环境安装

建议使用 Python 3.10 或更高版本。

```powershell
python -m pip install -r requirements.txt
```

确认依赖可用：

```powershell
python -c "import pandas, sklearn, lightgbm, joblib; print('ok')"
```

## 运行测试

```powershell
python -m unittest discover -s tests -v
```

## 复现模型训练

训练 baseline：

```powershell
python -m src.train_baseline --input outputs/processed/note_samples.csv --output-dir outputs/models
```

训练 LightGBM：

```powershell
python -m src.train_lightgbm --input outputs/processed/note_samples.csv --output-dir outputs/models
```

汇总指标：

```powershell
python -m src.evaluate_models --metrics outputs/models/baseline_metrics.json outputs/models/lightgbm_metrics.json
```

## 模型结果

验证集以 `macro_f1` 作为主要选型指标，LightGBM 在两个目标上均表现最好。

| target | model | valid accuracy | valid macro_f1 | test accuracy | test macro_f1 |
| --- | --- | ---: | ---: | ---: | ---: |
| `target_interval` | LightGBM | 0.6023 | 0.3476 | 0.5783 | 0.3467 |
| `target_duration` | LightGBM | 0.8393 | 0.5685 | 0.8108 | 0.5082 |

详细说明见：

- `outputs/models/model_card.md`
- `outputs/models/b_handoff.md`

## 泄漏控制

训练时明确排除以下答案泄漏列：

```text
gongche
gongche_pitch
duration
target_interval
target_duration
```

另外，`polyu_id` 只用于分组划分，不作为模型特征。

## 模型文件

模型二进制文件不上传 GitHub，避免仓库过大。训练后会在本地生成：

```text
outputs/models/target_interval_lightgbm.joblib
outputs/models/target_duration_lightgbm.joblib
```

下游生成成员需要使用模型时，应从本地训练结果或线下文件包中获取 `.joblib` 文件。

## GitHub 上传说明

本仓库不包含：

- 原始 `JiuGongDataSet/` 数据。
- Word 报告文档。
- `.joblib` / `.pkl` / `.bin` 模型二进制。

这些文件需要按课程或小组要求在线下交接。
