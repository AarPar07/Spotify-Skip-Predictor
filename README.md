# Spotify Skip Prediction

This project uses over two years of my Spotify Extended Streaming History to predict whether a song will be skipped before it finishes.

![Model Results](reports/model_results.png)

## Data and Pipeline

The raw exports are Streaming_History_Audio_2025.json and Streaming_History_Audio_2026.json. After removing podcasts, glitch rows, and IP addresses in sql/01_ingest.sql and src/02_build_db.py, the DuckDB database holds 21,776 music streams across 1,869 listening sessions with a 60.43% skip rate. The raw files and database stay ignored in Git so no personal data is uploaded.

In sql/02_features.sql and src/03_build_features.py, SQL window functions build session and history features using only past rows. These include 30-minute session grouping, track position in the session, whether a track starts a session, rolling skip rate over the last 5 tracks, and prior play count and skip rate per artist.

The models in src/04_train_baseline.py, src/05_train_lgbm.py, and src/06_plot_results.py use a chronological 80/20 split with 17,420 training rows and 4,356 test rows so future listens never leak into training.

## Fixes Along the Way

Early on, LightGBM reached a 0.9038 ROC AUC because Spotify logs track end times instead of start times. Taking the difference between consecutive end times leaked track duration into the gap feature. Switching to estimated start times by subtracting ms_played dropped the test AUC to a realistic 0.7459.

Even after that fix, LightGBM still overfit the gap feature by splitting on sub-second logging noise, scoring 0.8529 on train and 0.7521 on test. Dropping the gap duration feature along with is_offline, is_incognito, and is_weekend closed the train/test gap to under 0.01.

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
