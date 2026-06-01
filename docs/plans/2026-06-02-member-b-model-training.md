# Member B Model Training Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build leakage-safe melody interval and duration prediction models from A's `outputs/processed/note_samples.csv`.

**Architecture:** Keep A's data pipeline read-only and add B-owned modeling code. Load the prepared note-level samples, create group-aware train/valid/test splits by `polyu_id`, train baseline classifiers for `target_interval` and `target_duration`, and save metrics plus model artifacts under `outputs/models/`.

**Tech Stack:** Python, pandas, scikit-learn, joblib, unittest.

---

## Current Data Audit

- Input: `outputs/processed/note_samples.csv`
- Shape checked on 2026-06-02: 28,306 rows, 37 columns, 396 songs.
- `target_interval` has 396 missing values, exactly one first note per `polyu_id`; drop these rows for interval training.
- `target_duration` has no missing values.
- Do not use `gongche`, `gongche_pitch`, or `duration` as model features, because they are current-note answers. `target_duration == duration`, and `target_interval == gongche_pitch - prev_pitch`.
- `polyu_id,line_id,lyric_id,gongche_id` is not unique: 637 rows are in duplicate-key groups. Use a stable order including `beat_id` when sequence order matters.
- Environment check: `scikit-learn 1.8.0` and `joblib` are available; `lightgbm` and `xgboost` are not installed.

## Recommended Feature Policy

Use these feature groups first:

- Text/lyrics: `lyric`, `lyric_modern_tone`, `lyric_is_entering`, `lyric_guangyun_tone`
- Style/context: `qupai`, `volume_region`, `volume_mode`, `source`
- Previous melody context: `prev_pitch`, `prev_interval`, `prev_duration`
- Position: `line_id`, `lyric_id`, `gongche_id`, `beat_id`, `position_in_line`, `position_ratio`, `line_length`, `is_line_start`, `is_line_end`
- Beat/rhythm annotations, if treated as known inputs: `beat_note_count`, `is_rubato`, `beat_tone_yiyang`, `beat_type`, `beat_label`, `multi_rhythm_num`, `multi_rhythm_id`, `rhythm`

Always exclude:

- Targets: `target_interval`, `target_duration`
- Current-note answers: `gongche`, `gongche_pitch`, `duration`
- Metadata that should not drive prediction unless explicitly tested: `qupai_clean`, `line_min_lyric_id`, `line_max_lyric_id`

---

### Task 1: Add Modeling Utilities

**Files:**
- Create: `src/modeling.py`
- Test: `tests/test_modeling.py`

**Step 1: Write tests for leakage-safe feature selection**

Create `tests/test_modeling.py` with tests that assert:

- `LEAKAGE_COLUMNS` contains `gongche`, `gongche_pitch`, `duration`, `target_interval`, `target_duration`.
- `get_feature_columns(df)` excludes leakage columns.
- `prepare_target_frame(df, "target_interval")` drops rows where `target_interval` is missing.
- Group splitting produces no overlapping `polyu_id` across train/valid/test.

**Step 2: Run test and verify failure**

Run:

```powershell
python -m unittest discover -s tests -v
```

Expected: new tests fail because `src/modeling.py` does not exist yet.

**Step 3: Implement `src/modeling.py`**

Add:

- `LEAKAGE_COLUMNS`
- `DEFAULT_DROP_COLUMNS`
- `load_note_samples(path="outputs/processed/note_samples.csv")`
- `get_feature_columns(df)`
- `prepare_target_frame(df, target_column)`
- `group_train_valid_test_split(df, group_column="polyu_id", train_size=0.70, valid_size=0.15, test_size=0.15, random_state=42)`

Use `GroupShuffleSplit` and verify group disjointness in code.

**Step 4: Run tests**

Run:

```powershell
python -m unittest discover -s tests -v
```

Expected: all tests pass.

---

### Task 2: Train Baseline Models

**Files:**
- Create: `src/train_baseline.py`
- Modify: `requirements.txt` only if a missing dependency is required. Do not add LightGBM/XGBoost yet.

**Step 1: Add a CLI training script**

`src/train_baseline.py` should:

- Load `outputs/processed/note_samples.csv`.
- Train two targets separately: `target_interval`, `target_duration`.
- Build a preprocessing pipeline with numeric and categorical handling.
- Train `DummyClassifier(strategy="most_frequent")` and `LogisticRegression(max_iter=2000, class_weight="balanced")`.
- Split by `polyu_id`, never by note rows.
- Save metrics to `outputs/models/baseline_metrics.json`.
- Save fitted sklearn pipelines with `joblib` under `outputs/models/`.

**Step 2: Use these minimum metrics**

For each target/model/split, report:

- `accuracy`
- `macro_f1`
- `weighted_f1`
- `top_classes`
- row count and song count per split

**Step 3: Run baseline training**

Run:

```powershell
python -m src.train_baseline --input outputs/processed/note_samples.csv --output-dir outputs/models
```

Expected:

- `outputs/models/baseline_metrics.json`
- `outputs/models/target_interval_logreg.joblib`
- `outputs/models/target_duration_logreg.joblib`
- dummy model metrics for comparison

---

### Task 3: Add Metric Review Script

**Files:**
- Create: `src/evaluate_models.py`

**Step 1: Implement readable metric output**

The script should read `outputs/models/baseline_metrics.json` and print a compact table comparing dummy vs trained models.

**Step 2: Run review**

Run:

```powershell
python -m src.evaluate_models --metrics outputs/models/baseline_metrics.json
```

Expected: console table showing validation and test scores.

---

### Task 4: Improve Model After Baseline

**Files:**
- Modify: `src/train_baseline.py` or create `src/train_sklearn_models.py`
- Create: `outputs/models/model_card.md`

**Step 1: Try stronger sklearn models first**

Add one of:

- `RandomForestClassifier`
- `HistGradientBoostingClassifier` with encoded categoricals
- `ExtraTreesClassifier`

Keep dummy and logistic regression as comparisons.

**Step 2: Compare leakage-safe metrics**

Select the best model by validation `macro_f1`, then report test metrics once.

**Step 3: Write `outputs/models/model_card.md`**

Include:

- Data version and row count.
- Split method and random seed.
- Feature columns used.
- Explicit leakage exclusions.
- Validation/test metrics.
- Known limitations: 10 qupai subset, no generation/export yet, rhythm features may be unavailable for pure lyric-only generation.

---

### Task 5: Hand Off to Generation Member

**Files:**
- Create: `outputs/models/b_handoff.md`

**Step 1: Document prediction contract**

Describe:

- Input columns required by the model.
- Output labels: interval classes and duration classes.
- How to reconstruct pitch from previous pitch plus predicted interval.
- How first note is handled, since `target_interval` is missing for first note of each song.

**Step 2: Verify artifacts**

Run:

```powershell
python -m unittest discover -s tests -v
python -m src.evaluate_models --metrics outputs/models/baseline_metrics.json
```

Expected: tests pass and metrics are readable.

