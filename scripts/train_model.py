from pathlib import Path
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"

train_df = pd.read_csv(PROC_DIR / "train_snapshots.csv")
pred_2027_df = pd.read_csv(PROC_DIR / "predict_2027_features.csv")

feature_cols = [
    "category",
    "num_techs",
    "num_topics",
    "has_python",
    "has_js_ts",
    "has_c_cpp",
    "has_ml_ai",
    "total_past_appearances",
    "appearance_rate",
    "participated_prev_yr",
    "years_since_last",
    "streak_at_last_active",
    "active_streak",
    "count_last_2_yrs",
    "count_last_3_yrs",
]


def prep_X(df: pd.DataFrame) -> pd.DataFrame:
    out = df[feature_cols].copy()
    out["category"] = out["category"].astype("category")
    return out


# 1. Holdout validation on target_year == 2026
val_mask = train_df["target_year"] == 2026
X_tr, y_tr = prep_X(train_df[~val_mask]), train_df.loc[~val_mask, "label"]
X_va, y_va = prep_X(train_df[val_mask]), train_df.loc[val_mask, "label"]

val_model = HistGradientBoostingClassifier(
    max_iter=200,
    learning_rate=0.05,
    max_leaf_nodes=15,
    min_samples_leaf=20,
    random_state=42,
)
val_model.fit(X_tr, y_tr)

val_probs = val_model.predict_proba(X_va)[:, 1]
auc = roc_auc_score(y_va, val_probs)

top_k = min(150, len(y_va))
top_idx = val_probs.argsort()[::-1][:top_k]
prec_at_k = precision_score(y_va.iloc[top_idx], (val_probs[top_idx] >= 0.5).astype(int), zero_division=0)
actual_top_k_rate = y_va.iloc[top_idx].mean()

print(f"2026 Holdout ROC AUC: {auc:.4f}")
print(f"Actual 2026 participation rate among Top {top_k} scored orgs: {actual_top_k_rate:.3f} (pred>=0.5 precision: {prec_at_k:.3f})")

# 2. Refit on all historical snapshots (2020..2026) and score 2027
full_model = HistGradientBoostingClassifier(
    max_iter=200,
    learning_rate=0.05,
    max_leaf_nodes=15,
    min_samples_leaf=20,
    random_state=42,
)
full_model.fit(prep_X(train_df), train_df["label"])

pred_2027_df = pred_2027_df.copy()
pred_2027_df["prob_2027"] = full_model.predict_proba(prep_X(pred_2027_df))[:, 1]
pred_2027_df = pred_2027_df.sort_values("prob_2027", ascending=False).reset_index(drop=True)

out_csv = PROC_DIR / "predictions_2027.csv"
pred_2027_df.to_csv(out_csv, index=False)
print(f"\nSaved 2027 predictions to {out_csv}")
print("\nTop 15 predicted orgs for GSoC 2027:")
print(pred_2027_df[["name", "category", "active_streak", "years_since_last", "prob_2027"]].head(15).to_string(index=False))