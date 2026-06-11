# 九宫大成歌词驱动旋律生成

本项目基于《九宫大成》数据集构建中文歌词驱动的传统曲牌旋律生成流程。系统从原始曲谱数据中提取音符级样本，训练音程与时值预测模型，生成一字一音旋律，并导出 MIDI、MusicXML 和 WAV 预听音频。项目同时提供曲牌风格相似度评价，用于比较生成旋律与原数据集统计风格的接近程度。

## 功能概览

- 处理《九宫大成》CSV 数据，构建音符级训练样本。
- 筛选 10 个高频曲牌：`煞尾`, `尾聲`, `醋葫蘆`, `慶餘`, `上小樓`, `收尾`, `一枝花`, `新水令`, `端正好`, `粉蝶兒`。
- 训练 `target_interval` 和 `target_duration` 两个监督学习任务。
- 对比 Dummy、Logistic Regression 和 LightGBM，最终使用 LightGBM 作为主模型。
- 根据中文歌词、曲牌、宫调、南北词条件生成旋律。
- 导出 CSV、MIDI、MusicXML 和 WAV。
- 计算音高、音程、时值分布相似度以及旋律平滑度指标。

## 目录结构

```text
src/
  data_prepare.py       # 数据读取、统计和样本生成
  features.py           # 特征工程
  modeling.py           # 泄漏安全的数据划分和建模工具
  train_baseline.py     # Dummy / Logistic Regression baseline
  train_lightgbm.py     # LightGBM 模型训练
  evaluate_models.py    # 训练指标汇总
  generate.py           # 歌词驱动旋律生成
  export_midi.py        # MIDI / MusicXML / WAV 导出
  evaluate.py           # 生成结果风格相似度评价

tests/
  test_features.py
  test_modeling.py
  test_training_scripts.py
  test_generation.py
  test_evaluate.py

outputs/
  processed/            # 处理后的样本和统计表
  figures/              # 数据图和评价图
  models/               # 模型指标与模型说明
  generated/            # 生成样例

report/
  final_report.md
  questionnaire.md
  slides_outline.md
```

## 数据说明

原始数据目录 `JiuGongDataSet/` 不包含在仓库中。若要从原始数据完整复现处理流程，请在项目根目录放置：

```text
JiuGongDataSet/
  FINAL_SONGS.csv
  FINAL_NOTES.csv
  FINAL_BEATS.csv
  musicxml/
```

仓库保留了处理后的训练样本：

```text
outputs/processed/note_samples.csv
```

因此，模型训练、生成与评价流程可以直接从该文件开始复现。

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

汇总训练指标：

```powershell
python -m src.evaluate_models --metrics outputs/models/baseline_metrics.json outputs/models/lightgbm_metrics.json
```

## 生成旋律

```powershell
python -m src.generate `
  --lyrics "春风又绿江南岸。" `
  --qupai "煞尾" `
  --mode "仙呂調套曲" `
  --region "北詞" `
  --strategy auto `
  --output outputs/generated/demo.mid `
  --csv-output outputs/generated/demo_melody.csv `
  --musicxml-output outputs/generated/demo.musicxml `
  --audio-output outputs/generated/demo.wav
```

`--strategy auto` 会优先使用本地 LightGBM 模型文件；如果模型文件不可用，则回退到条件统计生成。

## 评价生成结果

仓库中的 `outputs/generated/eval_samples/` 包含 10 组评价样例，每组包含条件统计版本和 LightGBM 版本。运行以下命令可重新生成客观评价表和对比图：

```powershell
python -m src.evaluate `
  --samples outputs/processed/note_samples.csv `
  --generated-dir outputs/generated/eval_samples `
  --output outputs/evaluation_metrics.csv `
  --figure-output outputs/figures/evaluation_comparison.png
```

评价指标包括：

- 音高 exact / ±1 / ±2 命中率
- 音高分布 JS divergence
- 音程分布 JS divergence
- 时值分布 JS divergence
- 综合 style similarity
- 平均绝对音程、大跳比例、音域跨度

## 模型结果

验证集以 `macro_f1` 作为主要选型指标，LightGBM 在两个预测目标上均优于 baseline。

| target | model | valid accuracy | valid macro_f1 | test accuracy | test macro_f1 |
| --- | --- | ---: | ---: | ---: | ---: |
| `target_interval` | LightGBM | 0.6023 | 0.3476 | 0.5783 | 0.3467 |
| `target_duration` | LightGBM | 0.8393 | 0.5685 | 0.8108 | 0.5082 |

10 组生成样例的客观风格评价均值如下：

| strategy | style similarity | pitch JS | interval JS | duration JS | large leap rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| conditional_stats | 0.7831 | 0.2715 | 0.3366 | 0.0427 | 0.0857 |
| model:lightgbm | 0.7113 | 0.3026 | 0.3208 | 0.2426 | 0.2571 |

详细说明见：

- `outputs/models/model_card.md`
- `report/final_report.md`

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

## 仓库不包含的文件

- 原始 `JiuGongDataSet/` 数据。
- Word 文档和课程说明文件。
- `.joblib` / `.pkl` / `.bin` 模型二进制文件。

模型二进制可通过训练脚本在本地重新生成。
