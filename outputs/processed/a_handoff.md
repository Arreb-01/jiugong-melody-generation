# 组员 A 交接说明

## 已完成
- 读取 `FINAL_SONGS.csv`, `FINAL_NOTES.csv`, `FINAL_BEATS.csv`。
- 按高频曲牌筛选实验子集。
- 构建音符级训练样本，包含歌词、曲牌、宫调、南北词、前序旋律上下文、句内位置和目标变量。
- 输出数据统计表和基础可视化图。

## 给组员 B 的入口
- 训练样本：`C:/Users/14583/xwechat_files/wxid_k1watpfdsuta12_ad2b/msg/file/2026-05/JiuGongDataSet/outputs/processed/note_samples.csv`
- 目标列：`target_interval`, `target_duration`。
- 推荐先训练音程分类模型，再训练时值分类/回归模型。
- 划分训练/验证/测试集时应按 `polyu_id` 分组，避免同一曲目的音符同时出现在训练集和测试集。

## 当前实验子集曲牌
煞尾, 尾聲, 醋葫蘆, 慶餘, 上小樓, 收尾, 一枝花, 新水令, 端正好, 粉蝶兒

## 数据摘要
| metric | value |
| --- | --- |
| songs_rows | 6563 |
| notes_rows | 696215 |
| beats_rows | 296054 |
| unique_songs | 6563 |
| unique_qupai | 2053 |
| unique_volume_mode | 73 |
| selected_qupai_count | 10 |
| selected_songs_rows | 396 |
| selected_notes_rows | 28306 |
| missing_note_pitch | 0 |
| missing_note_duration | 0 |
| missing_note_lyric | 0 |
