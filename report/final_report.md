# 基于九宫大成数据集的中文歌词驱动旋律生成与曲牌风格相似度评价

## 1. 项目目标

本项目面向计算机音乐期末作业，目标是给定一段中文歌词和可选的曲牌、宫调、南北词条件，生成一字一音的传统风格旋律，并导出 MIDI、MusicXML 和可播放 WAV 预听音频。项目不仅关注“能否生成”，也关注生成结果是否接近《九宫大成》原数据集中的曲牌风格。

## 2. 数据与特征

数据处理阶段基于 `JiuGongDataSet/` 中的 CSV 和 MusicXML 元数据，构建音符级训练样本 `outputs/processed/note_samples.csv`。当前样本包含 28,306 条音符记录，覆盖 396 首曲目和 10 个高频曲牌。

训练样本保留曲牌、宫调、南北词、歌词声调、前序音高、前序音程、前序时值、句内位置、板拍和节奏标注等上下文特征。建模时明确排除 `gongche`、`gongche_pitch`、`duration`、`target_interval`、`target_duration` 等答案泄漏列，并按 `polyu_id` 分组划分训练、验证和测试集，避免同一首曲子的音符同时出现在不同 split 中。

## 3. 模型方法

模型阶段包含条件统计 baseline、Logistic Regression baseline 和 LightGBM 主模型。任务拆成两个监督学习目标：

| 目标 | 含义 |
| --- | --- |
| `target_interval` | 当前音相对前一音的工尺 pitch 差值 |
| `target_duration` | 当前音时值 |

根据 `outputs/models/model_card.md`，LightGBM 在两个目标上均优于 baseline：

| target | model | valid macro_f1 | test macro_f1 |
| --- | --- | ---: | ---: |
| `target_interval` | LightGBM | 0.3476 | 0.3467 |
| `target_duration` | LightGBM | 0.5685 | 0.5082 |

这说明模型能够从曲牌、歌词声调、句内位置和历史旋律上下文中学习到一定的音程与节奏规律，但音程任务仍明显难于时值任务。

## 4. 旋律生成与导出

生成阶段由 `src/generate.py` 完成。脚本接收歌词、曲牌、宫调和南北词条件，逐字生成旋律事件。`--strategy auto` 会优先调用 LightGBM 模型；若模型文件或依赖不可用，则回退到条件统计采样。生成后会执行基本后处理，包括音域限制、大跳限制、句末落音倾向和标点停顿。

导出阶段由 `src/export_midi.py` 完成，当前已支持：

| 输出 | 路径示例 |
| --- | --- |
| CSV | `outputs/generated/eval_samples/sample01_shawei_model.csv` |
| MIDI | `outputs/generated/eval_samples/sample01_shawei_model.mid` |
| MusicXML | `outputs/generated/eval_samples/sample01_shawei_model.musicxml` |
| WAV | `outputs/generated/eval_samples/sample01_shawei_model.wav` |

本次评价共生成 10 条歌词样例，每条包含条件统计 baseline 与 LightGBM 主模型两个版本。

## 5. 客观评价

客观评价由 `src/evaluate.py` 完成。脚本从真实样本中按曲牌抽取参考分布，并读取生成 CSV 的音高、音程和时值。客观评价输出为 `outputs/evaluation_metrics.csv`，对比图为 `outputs/figures/evaluation_comparison.png`。

评价指标包括：

| 指标 | 含义 |
| --- | --- |
| pitch exact / tolerance accuracy | 生成音高是否落在对应曲牌真实音高集合或其邻近范围内 |
| pitch JS divergence | 生成音高分布与真实曲牌音高分布的差异 |
| interval JS divergence | 生成音程分布与真实曲牌音程分布的差异 |
| duration JS divergence | 生成时值分布与真实曲牌时值分布的差异 |
| style similarity | `1 - mean(JS_pitch, JS_interval, JS_duration)` |
| large leap rate | 绝对音程大于 4 的比例 |
| pitch range | 生成旋律最高音与最低音跨度 |

10 条样例的策略均值如下：

| strategy | style similarity | pitch JS | interval JS | duration JS | large leap rate | pitch range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| conditional_stats | 0.7831 | 0.2715 | 0.3366 | 0.0427 | 0.0857 | 8.4000 |
| model:lightgbm | 0.7113 | 0.3026 | 0.3208 | 0.2426 | 0.2571 | 7.7000 |

结果显示，LightGBM 在测试集监督预测指标上优于 baseline，但在本批短句生成样例中，条件统计 baseline 的总体分布相似度更高，尤其是时值分布更接近原数据。LightGBM 的音程 JS 略低，但大跳比例较高，说明主模型在逐音预测上有效，却仍需要更强的生成端约束或序列级后处理，才能稳定提升听感与曲牌风格一致性。

## 6. 主观问卷设计

主观评价问卷见 `report/questionnaire.md`。问卷采用 1 到 5 分 MOS 评分，评价自然度、歌词贴合度、传统风格感、曲牌相似度和整体满意度。计划邀请 10 到 20 位同学评价 10 条样例的 A/B 两个版本。

当前仓库只提供 `outputs/subjective_scores.csv` 空模板，尚未录入真实问卷结果。因此本文不报告人工 MOS 均值，也不伪造主观结论。收集问卷后，可按策略统计各维度均值和标准差，并补充 MOS 柱状图。

## 7. 样例分析

以“春风又绿江南岸。”、曲牌“煞尾”为例，两个版本均能生成一字一音旋律，并在句末加入标点停顿。LightGBM 版本由模型预测音程与时值，体现了训练阶段学到的上下文依赖；条件统计版本更保守，分布上更接近当前曲牌的常见音高和时值。

这体现出传统小样本曲牌生成任务的一个特点：监督模型能提高局部预测性能，但最终生成效果还受首音选择、误差累积、音域约束、句末落音和节奏模板影响。因此，评价不能只看分类准确率，还需要结合分布相似度与听感问卷。

## 8. 限制与未来工作

当前系统仍有以下限制：

- 只覆盖 10 个高频曲牌，不能代表《九宫大成》全部曲牌。
- 生成端是逐音递推，前一步预测误差可能影响后续音高。
- LightGBM 没有显式学习长程旋律结构。
- WAV 为标准库合成预听音色，不能代表真实演奏效果。
- 主观 MOS 问卷尚待真实收集。

后续可以加入曲牌级节奏模板、首音分类模型、句末终止式约束和更稳定的序列解码策略，并在收集 MOS 后补充 subjective evaluation 结果。

## 9. 结论

本项目完成了从《九宫大成》数据处理、特征工程、模型训练、歌词驱动旋律生成、MIDI/MusicXML/WAV 导出到客观风格相似度评价的完整流程。结果表明，LightGBM 主模型在监督预测任务上明显优于 baseline；但在短句生成样例中，条件统计 baseline 的分布相似度更稳定。最终系统已具备可播放 demo 和可解释评价指标，能够支撑期末展示与进一步主观问卷实验。
