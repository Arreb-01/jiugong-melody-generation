# 成员 B 模型说明

## 数据与划分
- 数据版本：`outputs/processed/note_samples.csv`
- 样本规模：28,306 行音符样本，396 首曲目，10 个高频曲牌。
- 划分方法：按 `polyu_id` 分组划分 train/valid/test，随机种子 42，避免同一首曲子的音符同时出现在训练集和测试集。
- `target_interval`：去除每首第一音的空目标后，train 19,757 行 / valid 4,048 行 / test 4,105 行。
- `target_duration`：train 20,034 行 / valid 4,107 行 / test 4,165 行。

## 特征与泄漏控制
- 使用特征数：28。
- 使用特征：`line_id`, `lyric_id`, `gongche_id`, `lyric`, `lyric_modern_tone`, `lyric_is_entering`, `beat_id`, `qupai`, `volume_region`, `volume_mode`, `source`, `prev_pitch`, `prev_interval`, `prev_duration`, `position_in_line`, `position_ratio`, `line_length`, `is_line_start`, `is_line_end`, `beat_note_count`, `is_rubato`, `beat_tone_yiyang`, `beat_type`, `beat_label`, `lyric_guangyun_tone`, `multi_rhythm_num`, `multi_rhythm_id`, `rhythm`。
- 明确排除泄漏列：`gongche`, `gongche_pitch`, `duration`, `target_interval`, `target_duration`。
- 额外排除：`polyu_id`, `qupai_clean`, `line_min_lyric_id`, `line_max_lyric_id`。
- 目标标签按离散类别训练，模型输出为字符串形式的类别值，例如 `"-2.0"` 或 `"0.25"`。

## 模型与指标
验证集以 `macro_f1` 选型，LightGBM 在两个目标上均优于 dummy 和 Logistic Regression。

| target | model | valid accuracy | valid macro_f1 | test accuracy | test macro_f1 |
| --- | --- | ---: | ---: | ---: | ---: |
| `target_interval` | Dummy | 0.3004 | 0.0193 | 0.2714 | 0.0178 |
| `target_interval` | Logistic Regression | 0.1672 | 0.1189 | 0.1876 | 0.1197 |
| `target_interval` | LightGBM | 0.6023 | 0.3476 | 0.5783 | 0.3467 |
| `target_duration` | Dummy | 0.5235 | 0.0687 | 0.5150 | 0.0618 |
| `target_duration` | Logistic Regression | 0.7239 | 0.3741 | 0.6828 | 0.3199 |
| `target_duration` | LightGBM | 0.8393 | 0.5685 | 0.8108 | 0.5082 |

## 最终选择
- 音程模型：`outputs/models/target_interval_lightgbm.joblib`
- 时值模型：`outputs/models/target_duration_lightgbm.joblib`
- 指标文件：`outputs/models/lightgbm_metrics.json`

## 已知限制
- 当前只覆盖 10 个高频曲牌，不代表全量 2,053 个曲牌。
- 训练任务是监督预测，不包含 MIDI/MusicXML 生成或音频导出。
- `target_interval` 的首音为空，生成时需要单独首音策略。
- `beat_*` 和 `rhythm` 特征来自 A 阶段标注；如果下游只有纯歌词输入，需要先提供或预测这些节奏上下文。
