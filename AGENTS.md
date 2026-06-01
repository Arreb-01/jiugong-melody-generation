# 九宫大成旋律生成项目代理规范

## 项目目标
本项目面向计算机音乐期末作业，完成“基于九宫大成数据集的中文歌词驱动旋律生成与曲牌风格相似度评价”。

当前阶段的组员 A 只负责数据与特征工程，为组员 B 的模型训练提供稳定输入。

## 目录约定
- `JiuGongDataSet/`: 原始数据目录，只读，不修改其中 CSV 或 MusicXML 文件。
- `src/`: 可复用 Python 脚本。
- `tests/`: 数据处理与特征工程的最小自动化测试。
- `outputs/processed/`: 清洗后数据、训练样本、数据摘要，供 B 接手。
- `outputs/figures/`: 数据统计图。
- `outputs/models/`: 由 B 保存模型，A 不写入模型文件。
- `outputs/generated/`: 由 C 保存生成结果，A 不写入生成旋律。
- `outputs/audio/`: 由 C/D 保存音频结果。
- `report/`: 问卷、报告、展示材料。
- `docs/plans/`: 计划与交接说明。

## 数据读取规范
- CSV 文件必须使用 UTF-8 读取。
- 原始字段中的繁体中文、曲牌、宫调、南北词标签必须保留，不做简化字转换。
- `polyu_id` 必须作为字符串处理，避免 `287.1` 一类编号被错误转换。
- 处理 MusicXML 时只读文件，不批量改名、不移动、不删除。

## 组员 A 交付边界
组员 A 可以创建：
- `src/data_prepare.py`
- `src/features.py`
- `tests/test_features.py`
- `outputs/processed/note_samples.csv` 或 `note_samples.parquet`
- `outputs/processed/dataset_summary.csv`
- `outputs/processed/top_qupai.csv`
- `outputs/processed/a_handoff.md`
- `outputs/figures/*.png`

组员 A 不负责：
- 训练 LightGBM/XGBoost/Random Forest 主模型。
- 实现 baseline 生成。
- 导出 MIDI/MusicXML。
- 设计最终问卷统计。
- 撰写完整最终报告。

## 工程纪律
- 修改代码后必须运行本地验证。
- 不通过注释掉报错、硬编码假结果、跳过异常来制造“跑通”。
- 生成给 B 的样本必须包含目标列 `target_interval` 与 `target_duration`。
- 训练样本必须按 `polyu_id`, `line_id`, `lyric_id`, `gongche_id` 排序后计算上下文特征。
- A 的脚本默认不安装依赖；如果依赖缺失，先报告再决定是否安装。

## 红线
- 不删除文件、目录或 Git 历史。
- 不修改 `.env`、密钥、Token、CI/CD 配置。
- 不执行 `git push`, `git rebase`, `git reset --hard`。
- 不安装全局依赖、不修改系统环境。
- 不公开发布、不部署生产环境。
