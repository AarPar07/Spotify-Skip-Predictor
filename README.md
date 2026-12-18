# Spotify Skip Prediction

End-to-end data engineering and ML pipeline predicting whether a Spotify track will be skipped using 2+ years of Extended Streaming History.

![Model Results](reports/model_results.png)

## Data
- Source: Spotify Extended Streaming History (Streaming_History_Audio_2025.json, Streaming_History_Audio_2026.json)
- Cleaned dataset: 21,776 music streams across 1,869 sessions (60.43% skip rate)
- Raw JSON files and data/spotify.duckdb are gitignored. IP addresses, podcasts, and null/glitch rows are dropped during ingestion.

## Pipeline
1. Ingestion (sql/01_ingest.sql, src/02_build_db.py): loads raw JSONs into DuckDB and filters to clean music streams.
2. Feature engineering (sql/02_features.sql, src/03_build_features.py): computes leak-free session features using SQL window functions (ROWS BETWEEN ... AND 1 PRECEDING), including 30-minute sessionization, track_in_session_num, is_session_start, rolling_skip_rate_5, artist_prior_plays, and artist_prior_skip_rate.
3. Modeling (src/04_train_baseline.py, src/05_train_lgbm.py, src/06_plot_results.py): compares Logistic Regression and regularized LightGBM on a chronological 80/20 split (17,420 train / 4,356 test).

## Key Findings
- Target leakage: Spotify's ts field records track end time, not start time. Calculating gaps directly from played_at leaked ms_played and inflated LightGBM AUC to 0.9038. Switching to estimated start times (played_at - ms_played) brought it to 0.7459.
- Overfitting: raw and log-transformed gap durations caused LightGBM to split on sub-second logging noise (0.8529 train AUC vs 0.7521 test AUC). Dropping that feature and low-gain flags (is_offline, is_incognito, is_weekend) closed the train/test gap to under 0.01.

## Results (Chronological Test Set)
- Logistic Regression (final features): ROC AUC 0.7690
- LightGBM (final features): ROC AUC 0.7739 (train 0.7833), F1 0.7747

## How to Run
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# put Spotify JSON exports in data/raw/
python src/02_build_db.py
python src/03_build_features.py
python src/04_train_baseline.py
python src/05_train_lgbm.py
python src/06_plot_results.py
