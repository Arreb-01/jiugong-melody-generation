# 九宫大成旋律生成主观评价问卷

## 说明

本问卷用于评价“中文歌词驱动旋律生成”样例的听感质量。每个样例包含同一句歌词、同一曲牌条件下生成的两个版本，记为 A 版和 B 版。A/B 的算法来源不会提前告知，以减少评价偏差。

请在播放每个音频后，按 1 到 5 分评分：

| 分数 | 含义 |
| --- | --- |
| 1 | 很差，明显不符合该项描述 |
| 2 | 较差，仅少量符合 |
| 3 | 一般，部分符合 |
| 4 | 较好，大体符合 |
| 5 | 很好，非常符合 |

## 评分题项

对每个音频样例分别填写以下 5 项：

| 题项 | 评分问题 |
| --- | --- |
| 自然度 | 旋律听起来是否自然、连贯？ |
| 歌词贴合度 | 旋律是否符合中文歌词的语感和停顿？ |
| 传统风格感 | 旋律是否具有传统/古典音乐风格？ |
| 曲牌相似度 | 旋律是否接近所给曲牌或原数据集风格？ |
| 整体满意度 | 你对该生成样例的整体满意度是多少？ |

## 样例清单

| 样例 | 歌词 | 曲牌 | A 版 | B 版 |
| --- | --- | --- | --- | --- |
| 1 | 春风又绿江南岸。 | 煞尾 | `sample01_shawei_stats.wav` | `sample01_shawei_model.wav` |
| 2 | 月落乌啼霜满天。 | 煞尾 | `sample02_shawei_stats.wav` | `sample02_shawei_model.wav` |
| 3 | 花影轻摇过小楼。 | 一枝花 | `sample03_yizhihua_stats.wav` | `sample03_yizhihua_model.wav` |
| 4 | 疏雨初晴燕子飞。 | 一枝花 | `sample04_yizhihua_stats.wav` | `sample04_yizhihua_model.wav` |
| 5 | 清江水远客思归。 | 新水令 | `sample05_xinshuiling_stats.wav` | `sample05_xinshuiling_model.wav` |
| 6 | 柳外斜阳照酒旗。 | 新水令 | `sample06_xinshuiling_stats.wav` | `sample06_xinshuiling_model.wav` |
| 7 | 玉阶人静夜沉沉。 | 端正好 | `sample07_duanzhenghao_stats.wav` | `sample07_duanzhenghao_model.wav` |
| 8 | 粉墙花落梦初醒。 | 粉蝶兒 | `sample08_fendieer_stats.wav` | `sample08_fendieer_model.wav` |
| 9 | 小楼一夜听春雨。 | 上小樓 | `sample09_shangxiaolou_stats.wav` | `sample09_shangxiaolou_model.wav` |
| 10 | 短歌声里故人来。 | 醋葫蘆 | `sample10_cuhulu_stats.wav` | `sample10_cuhulu_model.wav` |

音频文件位于 `outputs/generated/eval_samples/`。

## 数据记录格式

问卷结果录入 `outputs/subjective_scores.csv`，每一行记录一个评价者对一个样例版本的评分。收集到 10 到 20 份问卷后，再统计每个策略在 5 个维度上的平均分和标准差。
