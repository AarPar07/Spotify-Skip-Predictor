import duckdb
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

# grab features from duckdb ordered by time
con = duckdb.connect("data/spotify.duckdb", read_only=True)
df = con.execute("SELECT * FROM model_features ORDER BY played_at").fetchdf()
con.close()

num_cols = ["is_shuffle", "is_offline", "is_incognito", "hour_of_day", "is_weekend",
            "time_since_last_track_sec", "track_in_session_num", "rolling_skip_rate_5",
            "artist_prior_plays", "artist_prior_skip_rate"
           ]
cat_cols = ["reason_start", "day_of_week"]

X = df[num_cols + cat_cols].copy()
for c in cat_cols:
    X[c] = X[c].astype("category")
y = df["is_skipped"]

cut = int(len(df) * 0.8)
X_train, X_test = X.iloc[:cut], X.iloc[cut:]
y_train, y_test = y.iloc[:cut], y.iloc[cut:]

# toned down trees + regularization so it stops overfitting
clf = LGBMClassifier(
    n_estimators=200,
    learning_rate=0.03,
    max_depth=4,
    num_leaves=15,
    min_child_samples=50,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=1.0,
    reg_lambda=5.0,
    random_state=42,
    verbose=-1
)
clf.fit(X_train, y_train)

train_probs = clf.predict_proba(X_train)[:, 1]
preds = clf.predict(X_test)
probs = clf.predict_proba(X_test)[:, 1]

print(f"train roc auc: {roc_auc_score(y_train, train_probs):.4f}")
print(f"test  roc auc: {roc_auc_score(y_test, probs):.4f}")
print(f"precision: {precision_score(y_test, preds):.4f}")
print(f"recall: {recall_score(y_test, preds):.4f}")
print(f"f1: {f1_score(y_test, preds):.4f}")

# gain shows which features actually move the needle (not just split count)
imp = pd.Series(
    clf.booster_.feature_importance(importance_type="gain"),
    index=X_train.columns
).sort_values(ascending=False)
print("\nfeature importances (gain)")
print(imp.round(1).to_string())