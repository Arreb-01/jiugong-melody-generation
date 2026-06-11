# 答辩展示提纲：九宫大成歌词驱动旋律生成

## Slide 1. 项目目标

- 题目：基于九宫大成数据集的中文歌词驱动旋律生成与曲牌风格相似度评价
- 输入：中文歌词、曲牌、宫调、南北词
- 输出：旋律 CSV、MIDI、MusicXML、WAV
- 核心问题：生成旋律是否接近原曲牌风格

## Slide 2. 数据集与任务拆解

- 《九宫大成》包含歌词、工尺谱、曲牌、宫调、板拍等信息
- 当前处理 396 首曲目、28,306 条音符样本、10 个高频曲牌
- 任务拆成数据处理、模型训练、旋律生成、评价展示四部分

## Slide 3. 特征工程

- 保留繁体曲牌、宫调、南北词标签
- 构建前序音高、前序音程、前序时值、句内位置、声调和节奏上下文
- 目标列：`target_interval`、`target_duration`
- 按 `polyu_id` 分组划分，避免同曲目泄漏

## Slide 4. 模型设计

- baseline：Dummy、Logistic Regression、条件统计采样
- 主模型：LightGBM
- LightGBM 测试集结果：
  - interval macro_f1：0.3467
  - duration macro_f1：0.5082
- 结论：主模型局部预测能力优于 baseline

## Slide 5. 生成流程

- 输入歌词并按标点切分句内位置
- 首音使用曲牌统计分布
- 后续逐音预测音程和时值
- 后处理：音域限制、大跳限制、句末落音、标点停顿
- 导出 MIDI、MusicXML 和 WAV

## Slide 6. Demo 播放

- 示例歌词：春风又绿江南岸。
- 曲牌：煞尾
- 展示文件：
  - `outputs/generated/eval_samples/sample01_shawei_stats.wav`
  - `outputs/generated/eval_samples/sample01_shawei_model.wav`
- 对比 baseline 与 LightGBM 的旋律听感

## Slide 7. 客观评价指标

- 音高集合命中：exact、±1、±2
- 分布相似度：pitch / interval / duration JS divergence
- 综合分：style similarity
- 平滑度：平均绝对音程、大跳比例、音域跨度

## Slide 8. 客观评价结果

| strategy | style similarity | pitch JS | interval JS | duration JS | large leap rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| conditional_stats | 0.7831 | 0.2715 | 0.3366 | 0.0427 | 0.0857 |
| model:lightgbm | 0.7113 | 0.3026 | 0.3208 | 0.2426 | 0.2571 |

- LightGBM 监督预测更强
- 条件统计在短句 demo 中分布更稳
- 主模型需要进一步加强序列级约束

## Slide 9. 主观问卷设计

- 10 条样例，每条 baseline 和主模型两个版本
- A/B 匿名听评
- MOS 1 到 5 分
- 维度：自然度、歌词贴合度、传统风格感、曲牌相似度、整体满意度
- 当前仅提供问卷和录入模板，尚不伪造人工结果

## Slide 10. 结论与后续工作

- 已完成数据、模型、生成、导出、客观评价闭环
- 系统能生成可播放旋律并量化风格相似度
- 后续改进：
  - 曲牌级节奏模板
  - 首音分类模型
  - 更强的大跳和句末终止式约束
  - 收集 MOS 并补充主观统计图
