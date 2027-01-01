# E4: zh-TW training ceiling

Trains five values on fully translated data (`e4_zh100` in `transfer/runs.yaml`). It shares its data, seed and analysis with E6, so the scripts live there:

- translation: `sbatch transfer/common/translate.sbatch`
- training and evals: `RUNS="e4_zh100 e6_zh000" sbatch transfer/common/pool.sbatch`
- analysis: `python transfer/e6_language_mixing/analyze.py`
