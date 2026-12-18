import duckdb
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load engineered features in chronological order
con = duckdb.connect("data/spotify.duckdb", read_only=True)
df = con.execute("SELECT * FROM model_features ORDER BY played_at").fetchdf()
con.close()

# 2. Define feature columns and target
numeric_features = [
    "is_shuffle",
    "is_offline",
    "is_incognito",
    "hour_of_day",
    "is_weekend",
    "time_since_last_track_sec",
    "track_in_session_num",
    "rolling_skip_rate_5",
    "artist_prior_plays",
    "artist_prior_skip_rate",
]
categorical_features = ["reason_start", "day_of_week"]

X = df[numeric_features + categorical_features]
y = df["is_skipped"]

# 3. Chronological 80/20 split (NO random shuffling to prevent future leakage)
split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

# 4. Preprocessing + Baseline Model Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ]
)

# 5. Train and evaluate on the holdout test set
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print(f"Train rows: {len(X_train):,} | Test rows: {len(X_test):,}")
print(f"Precision:  {precision_score(y_test, y_pred):.4f}")
print(f"Recall:     {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score:   {f1_score(y_test, y_pred):.4f}")
print(f"ROC AUC:    {roc_auc_score(y_test, y_proba):.4f}")
