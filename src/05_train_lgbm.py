import duckdb
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

# grab features from duckdb ordered by time
con = duckdb.connect("data/spotify.duckdb", read_only=True)
df = con.execute("SELECT * FROM model_features ORDER BY played_at").fetchdf()
con.close()

num_cols = [
    "is_shuffle", "is_offline", "is_incognito", "hour_of_day", "is_weekend",
    "time_since_last_track_sec", "track_in_session_num", "rolling_skip_rate_5",
    "artist_prior_plays", "artist_prior_skip_rate"
]
cat_cols = ["reason_start", "day_of_week"]

# light gbm handles category dtype natively so no one hot encoding needed
X = df[num_cols + cat_cols].copy()
for c in cat_cols:
    X[c] = X[c].astype("category")
y = df["is_skipped"]

# split chronologically so no future leakage
cut = int(len(df) * 0.8)
X_train, X_test = X.iloc[:cut], X.iloc[cut:]
y_train, y_test = y.iloc[:cut], y.iloc[cut:]

# basic untuned lgbm first to compare against logreg
clf = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
clf.fit(X_train, y_train)

preds = clf.predict(X_test)
probs = clf.predict_proba(X_test)[:, 1]

print(f"train: {len(X_train):,}  test: {len(X_test):,}")
print(f"precision: {precision_score(y_test, preds):.4f}")
print(f"recall: {recall_score(y_test, preds):.4f}")
print(f"f1: {f1_score(y_test, preds):.4f}")
print(f"roc auc: {roc_auc_score(y_test, probs):.4f}")

# check which features it actually used most
imp = pd.Series(clf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print("\nfeature importances")
print(imp.to_string())
