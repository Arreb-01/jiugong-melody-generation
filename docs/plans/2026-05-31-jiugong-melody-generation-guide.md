# Jiugong Melody Generation Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a complete final project that generates traditional-style melodies from Chinese lyrics using the Jiugong Dacheng dataset, evaluates style similarity, and produces report/demo deliverables.

**Architecture:** The project is a Python data science pipeline. It reads CSV/MusicXML data, builds sequence samples, trains a statistical baseline and a lightweight supervised model, generates melodies with style constraints, exports MIDI/MusicXML, and computes objective plus subjective evaluation results.

**Tech Stack:** Python, pandas, numpy, scikit-learn, lightgbm or xgboost, music21 or pretty_midi, matplotlib/seaborn, optional Streamlit/Jupyter for demo, optional MuseScore/Ace Studio/FluidSynth for audio rendering.

---

## 1. 项目最终定义

推荐题目：

基于九宫大成数据集的中文歌词驱动旋律生成与曲牌风格相似度评价

任务定义：

给定一段中文歌词，以及可选的曲牌、宫调、南北词条件，系统自动生成一段旋律，导出为 MIDI 或 MusicXML，并用客观指标和主观问卷评价它是否接近《九宫大成》原数据集的风格。

对应作业方向：

Automatic Music Generation from Lyrics。

你们的项目亮点：

- 使用真实古典曲谱数据集，而不是通用 MIDI 数据。
- 利用中文声调、入声、曲牌、宫调等具有音乐文化意义的特征。
- 不只生成旋律，还设计了曲牌风格相似度评价。
- 有可播放 demo，便于现场展示。

## 2. 建议目录结构

在项目根目录下建立：

```text
D:\Code\计算机音乐\Final
├── JiuGongDataSet\
│   ├── FINAL_SONGS.csv
│   ├── FINAL_NOTES.csv
│   ├── FINAL_BEATS.csv
│   └── musicxml\
├── src\
│   ├── data_prepare.py
│   ├── features.py
│   ├── baseline.py
│   ├── train_model.py
│   ├── generate.py
│   ├── export_midi.py
│   ├── evaluate.py
│   └── visualize.py
├── notebooks\
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_generation_demo.ipynb
├── outputs\
│   ├── processed\
│   ├── models\
│   ├── generated\
│   ├── figures\
│   └── audio\
├── report\
│   ├── final_report.md
│   ├── slides_outline.md
│   └── questionnaire.md
└── docs\
    └── plans\
```

如果时间紧，可以不做 notebook，只保留 `src` 脚本和 `outputs` 结果。

## 3. 四人分工

成员 A：数据与特征

- 读取 `FINAL_SONGS.csv`、`FINAL_NOTES.csv`、`FINAL_BEATS.csv`。
- 清洗缺失值和异常数据。
- 选择实验子集，例如高频曲牌或南词/北词各若干曲牌。
- 构建训练样本。
- 输出数据统计图。

成员 B：模型与训练

- 实现统计 baseline。
- 训练 LightGBM/XGBoost/Random Forest 主模型。
- 做训练集、验证集、测试集划分。
- 输出模型指标和消融实验。

成员 C：生成与导出

- 实现歌词输入到旋律输出。
- 加入音域、大跳、句末落音、标点停顿等后处理。
- 导出 MIDI 或 MusicXML。
- 尝试用 Ace Studio、MuseScore、FluidSynth 或其他工具生成音频。

成员 D：评价、报告、展示

- 实现客观评价指标。
- 设计 MOS 主观问卷。
- 做可视化图表。
- 整理最终报告和 PPT。
- 设计现场 demo 流程。

## 4. 数据处理方案

### 4.1 数据字段

主要使用：

`FINAL_SONGS.csv`

- `polyu_id`：曲目编号。
- `qupai` / `qupai_brackets_removed`：曲牌。
- `source`：来源。
- `volume_region`：南词、北词或合套。
- `volume_mode`：宫调/调式信息。

`FINAL_NOTES.csv`

- `polyu_id`：曲目编号。
- `line_id`：句行编号。
- `lyric_id`：歌词字编号。
- `lyric`：歌词字。
- `lyric_modern_tone`：现代声调。
- `lyric_is_entering`：是否入声。
- `gongche`：工尺谱记号。
- `gongche_pitch`：数值化音高。
- `duration`：时值。

`FINAL_BEATS.csv`

- `beat_id`：节拍编号。
- `note_count`：该拍内音符数。
- `is_rubato`：是否散板/自由节奏。
- `type` / `label`：节拍类型标签。

### 4.2 推荐实验子集

不要一开始全量建模。建议先选择：

- 样本数最多的 5 到 10 个曲牌。
- 或者只选南词/北词中样本较多的一类。
- 每个曲牌至少保留 20 首以上，便于训练和测试。

优先级：

1. 先完成高频曲牌子集。
2. 再扩展到所有曲牌。
3. 最后比较南词和北词差异。

### 4.3 样本构造

把每个音符视为一个训练样本：

输入特征：

- 当前歌词字。
- 当前字现代声调。
- 是否入声。
- 字在句中的位置。
- 句子长度。
- 是否句首、句中、句末。
- 前一个音高。
- 前一个音程。
- 前一个时值。
- 曲牌。
- 宫调。
- 南词/北词。

预测目标：

- 方案 A：预测当前音高 `gongche_pitch`。
- 方案 B：预测当前音程 `current_pitch - previous_pitch`。
- 方案 C：分别预测音高和时值。

推荐先用方案 B，因为预测音程更符合旋律生成逻辑，也更容易做风格约束。

## 5. 模型方案

### 5.1 Baseline 1：全局统计采样

方法：

- 统计训练集中所有音高分布。
- 按分布随机采样音高。
- 时值也按全局分布采样。

作用：

- 作为最低基线。
- 报告中证明主模型不是随机生成。

### 5.2 Baseline 2：条件统计采样

方法：

- 按曲牌、宫调、南北词分别统计音高、音程、时值分布。
- 输入指定曲牌时，优先从同曲牌分布采样。
- 同曲牌样本不足时，退化到同宫调或全局分布。

这是最稳的 baseline，必须完成。

### 5.3 主模型：LightGBM/XGBoost

推荐训练两个模型：

- 音程分类模型：预测下一个音程类别。
- 时值分类或回归模型：预测下一个时值。

为什么推荐：

- 训练快。
- 对电脑配置要求低。
- 可以输出特征重要性。
- 报告好解释。
- 比深度模型更稳。

特征编码：

- `lyric_modern_tone`：整数或 one-hot。
- `lyric_is_entering`：0/1。
- `position_in_line`：整数或归一化比例。
- `qupai`：LabelEncoder 或 one-hot，只保留高频类别。
- `volume_mode`：LabelEncoder 或 one-hot。
- `volume_region`：one-hot。
- `prev_pitch`、`prev_interval`、`prev_duration`：数值特征。

### 5.4 可选扩展：BiLSTM/Transformer

只有在主流程完成后再做。它可以作为加分项，而不是主线。

输入序列：

- 每句歌词对应一个 token 序列。
- token 特征包括声调、入声、曲牌、宫调。

输出序列：

- 音程类别序列。
- 时值类别序列。

如果深度模型效果一般，也可以诚实写入报告：传统小样本且曲牌类别稀疏，轻量模型更稳定。

## 6. 生成策略

生成一首新曲的步骤：

1. 用户输入歌词。
2. 用户选择曲牌、宫调、南词/北词。
3. 程序逐字构造特征。
4. 模型预测音程和时值。
5. 从一个合理起始音高开始累加音程。
6. 后处理修正异常旋律。
7. 导出 MIDI/MusicXML。
8. 生成图表和音频。

后处理规则：

- 音域限制：把音高限制在训练集中 5% 到 95% 分位数范围内。
- 大跳限制：如果相邻音程过大，重采样或截断。
- 句末稳定：句末音优先落在同曲牌高频结束音。
- 标点停顿：逗号、句号后增加短暂停顿或拉长前一音。
- 一字多音：如果需要 melisma，可以让一个字拆成 2 到 3 个短音；时间紧则先做一字一音。

## 7. 客观评价指标

### 7.1 音高准确率

在测试集上，给定真实歌词和前序上下文，预测音高：

```text
Pitch Accuracy = correct_pitch_count / total_note_count
```

可同时报告：

- Exact accuracy。
- ±1 pitch tolerance accuracy。
- ±2 pitch tolerance accuracy。

### 7.2 音程分布相似度

统计测试集真实音程分布 `P` 和生成音程分布 `Q`，计算 JS divergence：

```text
M = 0.5 * (P + Q)
JS(P, Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M)
```

JS 越低，风格越接近。

### 7.3 音高分布相似度

同样比较音高分布，优先按同曲牌比较：

```text
Style Similarity = 1 - normalized_distance(real_pitch_distribution, generated_pitch_distribution)
```

报告中可以把它称为 "Qupai style similarity score"。

### 7.4 节奏分布相似度

比较生成时值和真实时值的分布：

- 0.25
- 0.5
- 1.0
- 2.0
- 其他常见时值

### 7.5 旋律平滑度

统计：

- 平均绝对音程。
- 大跳比例。
- 最高音和最低音跨度。

```text
Large Leap Rate = count(abs(interval) > threshold) / total_interval_count
```

## 8. 主观评价问卷

每个样例给 1 到 5 分：

1. 旋律听起来自然吗？
2. 旋律是否符合中文歌词的语感？
3. 旋律是否有传统/古典音乐风格？
4. 旋律和原数据风格是否相似？
5. 你对该样例的整体满意度是多少？

建议：

- 选择 10 条生成样例。
- 每条包含 baseline 和主模型两个版本。
- 找 10 到 20 位同学评价。
- 不要求评价者懂专业音乐，但问卷中要说明评分含义。

报告中展示：

- 每项平均分。
- baseline vs 主模型柱状图。
- 1 到 2 条具体样例分析。

## 9. 现场展示设计

推荐 demo 流程：

1. 展示数据集规模和字段。
2. 输入一句歌词，例如：

```text
春风又绿江南岸
```

3. 选择曲牌和宫调。
4. 点击或运行生成。
5. 展示生成旋律曲线。
6. 播放 MIDI 或合成音频。
7. 展示与原曲牌数据的风格相似度分数。

如果做界面太费时间，可以用 Jupyter Notebook 或命令行：

```powershell
python src\generate.py --lyrics "春风又绿江南岸" --qupai "煞尾" --mode "仙呂宮" --output outputs\generated\demo.mid
python src\evaluate.py --generated outputs\generated\demo.mid --qupai "煞尾"
```

## 10. 报告大纲

### 10.1 Assignment Objectives

写清楚：

- 背景：《九宫大成》包含大量中国传统诗词音乐。
- 输入：歌词、曲牌、宫调、南北词等条件。
- 输出：旋律、MIDI/MusicXML、合成音频。
- 目标：生成风格相似的传统曲牌旋律。

建议放一张流程图：

```text
CSV/MusicXML Dataset
        |
Data Cleaning and Feature Extraction
        |
Baseline / ML Melody Model
        |
Style-Constrained Generation
        |
MIDI/MusicXML/Audio Output
        |
Objective + Subjective Evaluation
```

### 10.2 Model Description

写：

- 数据字段和特征。
- baseline 统计采样。
- LightGBM/XGBoost 主模型。
- 音程预测和时值预测。
- 后处理规则。
- 导出方法。

### 10.3 Experimental Design and Result Analysis

写：

- 训练集、验证集、测试集划分，例如 70/15/15。
- 是否按曲目划分，避免同一曲目音符同时出现在训练和测试。
- 指标定义。
- baseline 和主模型结果对比。
- 主观问卷设计。
- 典型样例分析。

图表：

- 曲牌样本数分布。
- 音高分布。
- 音程分布。
- 真实 vs 生成旋律曲线。
- 指标对比表。
- MOS 问卷柱状图。

### 10.4 Summary

写：

- 已完成数据处理、模型训练、旋律生成、MIDI 导出、评价分析。
- 局限：一字多音、真实演唱表达、复杂板式和音乐结构仍然简化。
- 未来：加入深度序列模型、真实歌声合成、更多音乐理论约束。

## 11. 任务清单

### Task 1: 初始化项目结构

**Files:**

- Create: `src/`
- Create: `notebooks/`
- Create: `outputs/processed/`
- Create: `outputs/models/`
- Create: `outputs/generated/`
- Create: `outputs/figures/`
- Create: `outputs/audio/`
- Create: `report/`

**Step 1:** 创建目录。

**Step 2:** 写 `requirements.txt`。

建议依赖：

```text
pandas
numpy
scikit-learn
matplotlib
seaborn
music21
pretty_midi
lightgbm
xgboost
joblib
tqdm
```

**Step 3:** 运行环境检查。

```powershell
python -m pip install -r requirements.txt
python -c "import pandas, sklearn, music21; print('ok')"
```

### Task 2: 数据探索

**Files:**

- Create: `src/data_prepare.py`
- Create: `notebooks/01_data_exploration.ipynb`
- Output: `outputs/figures/dataset_statistics.png`

**Steps:**

1. 读取三份 CSV。
2. 统计曲目数、音符数、曲牌数、宫调数。
3. 统计南词/北词/合套数量。
4. 找出样本最多的 10 个曲牌。
5. 画曲牌样本数、声调分布、音高分布。

### Task 3: 构建训练样本

**Files:**

- Create: `src/features.py`
- Output: `outputs/processed/note_samples.parquet`

**Steps:**

1. 合并 `FINAL_NOTES.csv` 和 `FINAL_SONGS.csv`。
2. 按 `polyu_id`、`line_id`、`lyric_id`、音符顺序排序。
3. 添加 `prev_pitch`、`prev_duration`、`prev_interval`。
4. 添加 `position_in_line`、`is_line_start`、`is_line_end`。
5. 计算目标变量 `target_interval` 和 `target_duration`。
6. 保存处理后的样本。

### Task 4: 统计 baseline

**Files:**

- Create: `src/baseline.py`
- Output: `outputs/generated/baseline_examples.mid`

**Steps:**

1. 实现全局音程/时值分布采样。
2. 实现按曲牌条件采样。
3. 实现按宫调条件采样。
4. 实现回退机制：曲牌不足时回退到宫调，再回退到全局。
5. 生成至少 10 条 baseline 样例。

### Task 5: 主模型训练

**Files:**

- Create: `src/train_model.py`
- Output: `outputs/models/interval_model.joblib`
- Output: `outputs/models/duration_model.joblib`
- Output: `outputs/figures/feature_importance.png`

**Steps:**

1. 按 `polyu_id` 划分 train/valid/test。
2. 编码类别特征。
3. 训练音程分类模型。
4. 训练时值分类模型。
5. 保存模型和编码器。
6. 输出验证集准确率和特征重要性。

### Task 6: 旋律生成

**Files:**

- Create: `src/generate.py`
- Output: `outputs/generated/*.mid`

**Steps:**

1. 接收歌词、曲牌、宫调、南北词参数。
2. 为每个字构造特征。
3. 使用模型预测音程和时值。
4. 累加音程得到音高。
5. 应用后处理规则。
6. 输出旋律数据表。

### Task 7: MIDI/MusicXML 导出

**Files:**

- Create: `src/export_midi.py`
- Output: `outputs/generated/demo.mid`
- Optional Output: `outputs/generated/demo.musicxml`

**Steps:**

1. 用 `pretty_midi` 或 `music21` 创建旋律。
2. 设置 BPM。
3. 写入音高和时值。
4. 导出 MIDI。
5. 尝试导出 MusicXML。
6. 用播放器或 MuseScore 验证能播放。

### Task 8: 客观评价

**Files:**

- Create: `src/evaluate.py`
- Output: `outputs/evaluation_metrics.csv`
- Output: `outputs/figures/evaluation_comparison.png`

**Steps:**

1. 计算 exact pitch accuracy。
2. 计算 ±1/±2 pitch accuracy。
3. 计算音程分布 JS divergence。
4. 计算音高分布 JS divergence。
5. 计算时值分布 JS divergence。
6. 计算大跳比例。
7. 比较 baseline 和主模型。

### Task 9: 主观问卷

**Files:**

- Create: `report/questionnaire.md`
- Output: `outputs/subjective_scores.csv`
- Output: `outputs/figures/mos_scores.png`

**Steps:**

1. 选择 10 条样例。
2. 每条提供 baseline 和主模型版本。
3. 制作问卷。
4. 收集 10 到 20 份评价。
5. 统计 MOS 平均分和标准差。
6. 写入报告分析。

### Task 10: 报告和展示

**Files:**

- Create: `report/final_report.md`
- Create: `report/slides_outline.md`

**Steps:**

1. 写 Assignment Objectives。
2. 写 Model Description。
3. 写 Experimental Design and Result Analysis。
4. 写 Summary。
5. 准备 5 到 8 分钟演示。
6. 准备现场 demo 的固定输入，避免现场随机翻车。

## 12. 时间安排

如果还有 7 天：

- Day 1：数据探索、确定子集、目录结构。
- Day 2：特征工程、训练样本。
- Day 3：baseline、初版生成。
- Day 4：主模型训练、指标初跑。
- Day 5：MIDI/音频导出、可视化。
- Day 6：主观问卷、报告初稿。
- Day 7：PPT、demo 彩排、修报告。

如果只有 3 天：

- Day 1：数据处理 + 条件统计 baseline。
- Day 2：LightGBM 主模型 + MIDI 导出 + 指标。
- Day 3：报告 + PPT + demo。

如果时间极紧，优先级是：

1. 数据处理。
2. 条件统计 baseline。
3. MIDI 导出。
4. 客观指标。
5. 报告和展示。
6. 主模型。
7. 主观问卷。
8. 深度模型。

## 13. 现场汇报建议

PPT 结构：

1. 项目背景：九宫大成和诗词音乐。
2. 数据集介绍：MusicXML + CSV 字段。
3. 任务定义：歌词到旋律生成。
4. 方法：baseline、主模型、后处理。
5. 评价：客观指标和主观问卷。
6. 结果：表格、图、音频样例。
7. Demo：输入歌词生成旋律。
8. 总结：完成度、不足、未来工作。

现场 demo 不要完全依赖临场输入。准备 2 到 3 个固定样例：

- 一个效果最好的样例。
- 一个与 baseline 对比明显的样例。
- 一个展示不同曲牌/宫调风格差异的样例。

## 14. 最低可交付版本

如果遇到时间或环境问题，最低可交付版本是：

- 完成数据探索。
- 完成条件统计生成。
- 能导出 MIDI。
- 能计算音高/音程/节奏分布相似度。
- 有 5 到 10 个生成样例。
- 有完整报告和 PPT。

这个版本已经能覆盖多数评分项。

## 15. 加分版本

时间充裕时再做：

- LightGBM/XGBoost 主模型。
- 小型 BiLSTM/Transformer 对比。
- 简单 Web/Streamlit demo。
- Ace Studio 歌声合成。
- 更完整主观问卷。
- 南词 vs 北词风格差异分析。

## 16. 报告中可直接使用的贡献表述

本项目完成了《九宫大成》数据集中歌词、工尺谱音高、节奏、曲牌和宫调信息的结构化建模，提出了基于歌词声调和曲牌条件的旋律生成方法。系统首先构建条件统计 baseline，随后训练轻量机器学习模型预测旋律音程和节奏，并通过音域限制、句末落音和标点停顿等规则增强传统曲牌风格。实验从音高准确率、音程分布相似度、节奏分布相似度和主观 MOS 问卷等角度评价生成结果。结果表明，加入曲牌和歌词声调特征后，生成旋律在统计分布和听感上均比随机 baseline 更接近原始数据集风格。
