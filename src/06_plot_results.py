from pathlib import Path
import duckdb
import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# load features ordered by time
con = duckdb.connect("data/spotify.duckdb", read_only=True)
df = con.execute("SELECT * FROM model_features ORDER BY played_at").fetchdf()
con.close()

num_cols = [
    "is_shuffle", "hour_of_day", "is_session_start",
    "track_in_session_num", "rolling_skip_rate_5",
    "artist_prior_plays", "artist_prior_skip_rate"
]
cat_cols = ["reason_start", "day_of_week"]

X = df[num_cols + cat_cols].copy()
y = df["is_skipped"]

# same 80/20 time split
cut = int(len(df) * 0.8)
X_train, X_test = X.iloc[:cut].copy(), X.iloc[cut:].copy()
y_train, y_test = y.iloc[:cut], y.iloc[cut:]

# fit logreg baseline on same final features for a fair chart
prep = ColumnTransformer([
    ("num", StandardScaler(), num_cols), ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])
lr = Pipeline([
    ("prep", prep), ("clf", LogisticRegression(max_iter=1000, random_state=42))
])
lr.fit(X_train, y_train)
lr_probs = lr.predict_proba(X_test)[:, 1]
lr_auc = roc_auc_score(y_test, lr_probs)
lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_probs)

# fit final lgbm (needs category dtype)
X_tr_lgb, X_te_lgb = X_train.copy(), X_test.copy()
for c in cat_cols:
    X_tr_lgb[c] = X_tr_lgb[c].astype("category")
    X_te_lgb[c] = X_te_lgb[c].astype("category")

lgb = LGBMClassifier(
    n_estimators=200, learning_rate=0.03, max_depth=4, num_leaves=15,
    min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
    reg_alpha=1.0, reg_lambda=5.0, random_state=42, verbose=-1
)
lgb.fit(X_tr_lgb, y_train)
lgb_probs = lgb.predict_proba(X_te_lgb)[:, 1]
lgb_auc = roc_auc_score(y_test, lgb_probs)
lgb_fpr, lgb_tpr, _ = roc_curve(y_test, lgb_probs)

# make sure reports folder exists
Path("reports").mkdir(exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# roc curve
axes[0].plot(lr_fpr, lr_tpr, label=f"LogReg (AUC = {lr_auc:.4f})")
axes[0].plot(lgb_fpr, lgb_tpr, label=f"LightGBM (AUC = {lgb_auc:.4f})")
axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
axes[0].set_title("ROC Curve (Chronological Test Set)")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend(loc="lower right")
axes[0].grid(alpha=0.3)

# feature importance (gain)
imp = pd.Series(
    lgb.booster_.feature_importance(importance_type="gain"),
    index=X_tr_lgb.columns
).sort_values()
imp.plot(kind="barh", ax=axes[1], color="#4C78A8")
axes[1].set_title("LightGBM Feature Importance (Gain)")
axes[1].set_xlabel("Total Gain")
axes[1].grid(axis="x", alpha=0.3)

plt.tight_layout()
out_path = Path("reports/model_results.png")
plt.savefig(out_path, dpi=150)
print(f"saved chart to {out_path}  (logreg auc: {lr_auc:.4f}, lgbm auc: {lgb_auc:.4f})")