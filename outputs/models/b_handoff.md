# 组员 B 交接说明

## 已完成
- 初始化本地 git 仓库，并保留 A 阶段处理结果作为训练输入。
- 安装并记录 LightGBM 依赖。
- 新增泄漏安全的数据建模工具、baseline 训练、LightGBM 训练和指标汇总脚本。
- 按 `polyu_id` 分组划分 train/valid/test，避免同曲目泄漏。
- 训练音程模型和时值模型，并输出模型指标。

## 推荐模型
- 音程预测：`outputs/models/target_interval_lightgbm.joblib`
- 时值预测：`outputs/models/target_duration_lightgbm.joblib`
- 选择依据：LightGBM 在验证集 `macro_f1` 上最好。
- 指标摘要：
  - `target_interval` LightGBM：valid macro_f1 0.3476，test macro_f1 0.3467。
  - `target_duration` LightGBM：valid macro_f1 0.5685，test macro_f1 0.5082。

## 下游输入字段
下游调用模型时需要提供与训练一致的 28 个特征列：

`line_id`, `lyric_id`, `gongche_id`, `lyric`, `lyric_modern_tone`, `lyric_is_entering`, `beat_id`, `qupai`, `volume_region`, `volume_mode`, `source`, `prev_pitch`, `prev_interval`, `prev_duration`, `position_in_line`, `position_ratio`, `line_length`, `is_line_start`, `is_line_end`, `beat_note_count`, `is_rubato`, `beat_tone_yiyang`, `beat_type`, `beat_label`, `lyric_guangyun_tone`, `multi_rhythm_num`, `multi_rhythm_id`, `rhythm`

不要把这些列传入模型作为特征：`gongche`, `gongche_pitch`, `duration`, `target_interval`, `target_duration`, `polyu_id`, `qupai_clean`, `line_min_lyric_id`, `line_max_lyric_id`。

## 输出含义
- `target_interval`：当前音相对上一音的工尺 pitch 差值。模型输出是字符串类别，例如 `"-2.0"`，使用时转换为 `float`。
- `target_duration`：当前音时值。模型输出是字符串类别，例如 `"0.25"`，使用时转换为 `float`。

## 生成端还原方式
1. 为每个歌词音符准备上述 28 个输入特征。
2. 对非首音预测 `target_interval` 和 `target_duration`。
3. 用 `current_pitch = prev_pitch + float(predicted_interval)` 还原当前音高。
4. 用 `float(predicted_duration)` 作为当前音时值。
5. 将当前音高和时值写回下一步的 `prev_pitch`, `prev_interval`, `prev_duration`，逐音递推。

## 首音策略
`target_interval` 对每首曲子的第一音没有定义，因此生成端需要单独决定首音。建议按复杂度从低到高采用：

1. 曲牌内训练集首音 pitch 众数。
2. 曲牌内训练集首音 pitch 分布采样。
3. 后续若有时间，单独训练首音 pitch 分类模型。

## 复现实验命令
```powershell
python -m unittest discover -s tests -v
python -m src.train_baseline --input outputs/processed/note_samples.csv --output-dir outputs/models
python -m src.train_lightgbm --input outputs/processed/note_samples.csv --output-dir outputs/models
python -m src.evaluate_models --metrics outputs/models/baseline_metrics.json outputs/models/lightgbm_metrics.json
```
