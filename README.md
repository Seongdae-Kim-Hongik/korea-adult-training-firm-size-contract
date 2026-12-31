# Firm size, employment contract and job-related training among adults in Korea, 2014-2024

Analysis code for a study of the Korean Adult Lifelong Learning Survey (repeated cross-sections).

- `01_analysis.py` — harmonisation, annual rates, concentration indices, decompositions, doubly robust contrasts
- `02_figures.py` — figures from the result files
- `causal_bulletproof_utils.py` — estimator and sensitivity helpers

Microdata are not included. Request them from Statistics Korea MDIS (https://mdis.kostat.go.kr), merge the annual files to parquet, then:

    MDIS_PARQUET=/path/to/merged.parquet python 01_analysis.py
    python 02_figures.py figures

Requirements: Python 3, numpy, pandas, pyarrow, scipy, statsmodels, scikit-learn, matplotlib.
