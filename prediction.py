import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import  root_mean_squared_log_error
from sklearn.model_selection import StratifiedKFold

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
test_ids = test["project_id"].copy()

# how i know this check HourDetective.ipynb
CAT_COLS = [
    "commit_cadence",
    "primary_language",
    "framework",
    "hosting_type",
    "project_category",
    "author_prior_projects",
    "author_account_age_years",
]

TARGET_COLS = ["hours_spent", "log_hours", "hours_bucket"]
DROP_COLS = ["project_id"] + TARGET_COLS

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["missing_git"] = df["num_commits"].isna().astype(float)
    df["missing_live_site"] = df["page_weight_kb"].isna().astype(float)
    df["missing_readme"] = (df["readme_word_count"].fillna(0) == 0).astype(float)

    df["incremental_loc"] = df["lines_of_code"] * (1.0 - df["pct_code_in_first_commit"].fillna(0))
    df["meaningful_commits"] = df["num_commits"] * (1.0 - df["pct_generic_commit_msgs"].fillna(0))
    df["loc_per_active_day"] = df["lines_of_code"] / (df["active_commit_days"] + 1e-5)
    df["commits_per_active_day"] = df["num_commits"] / (df["active_commit_days"] + 1e-5)
    df["active_day_ratio"] = df["active_commit_days"] / (df["project_span_days"] + 1.0)
    df["code_retention_ratio"] = df["lines_of_code"] / (df["lines_added_total"] + 1.0)
    df["total_churn"] = df["lines_added_total"] + df["lines_deleted_total"]

    media_cols = ["num_image_files", "num_audio_files", "num_3d_model_files", "num_font_files"]
    df["total_media_files"] = df[media_cols].fillna(0).sum(axis=1)

    polish_cols = [
        "has_tests",
        "has_ci_config",
        "has_dockerfile",
        "has_backend",
        "has_database",
        "has_custom_domain",
        "is_mobile_responsive",
        "has_license",
        "has_docs_folder",
    ]
    for col in polish_cols + ["uses_game_engine", "has_custom_art", "url_is_live", "is_multiplayer", "mentions_ai_api", "is_clone_or_tutorial", "is_forked_from_template"]:
        if col in df.columns:
            df[col] = df[col].astype(float)

    df["polish_score"] = df[polish_cols].fillna(0).sum(axis=1)
    df["readme_richness"] = (
        df["readme_word_count"].fillna(0)
        + 50.0 * df["readme_num_images"].fillna(0)
        + 30.0 * df["readme_num_code_blocks"].fillna(0)
    )
    df["social_activity"] = (
        df["stars"].fillna(0)
        + df["forks"].fillna(0)
        + df["num_issues"].fillna(0)
        + df["num_pull_requests"].fillna(0)
        + df["num_releases"].fillna(0)
    )

    return df


train_feat = add_features(train)
test_feat = add_features(test)

feature_cols = [c for c in train_feat.columns if c not in DROP_COLS]

for col in CAT_COLS:
    if col in feature_cols:
        train_feat[col] = train_feat[col].fillna("MISSING").astype(str)
        test_feat[col] = test_feat[col].fillna("MISSING").astype(str)
        all_cats = sorted(list(set(train_feat[col]).union(set(test_feat[col]))))
        train_feat[col] = pd.Categorical(train_feat[col], categories=all_cats) # i hope that i found this soon so i don't need to write processing function
        test_feat[col] = pd.Categorical(test_feat[col], categories=all_cats)


X = train_feat[feature_cols]
X_test = test_feat[feature_cols]

# This will help me treat because small error will not fined as much as big error
y_actual = train["hours_spent"].values
y_log = np.log1p(y_actual)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_pred_log = np.zeros(len(train))
test_pred_log = np.zeros(len(test))

# i copy this from random place
xgb_params = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "learning_rate": 0.03,
    "max_depth": 5,
    "min_child_weight": 15,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "n_estimators": 2000,
    "early_stopping_rounds": 80,
    "enable_categorical": True,
    "tree_method": "hist",
    "n_jobs": -1,
    "random_state": 42,
}

for fold, (train_idx, val_idx) in enumerate(skf.split(X, train["hours_bucket"].astype(str))):
    X_tr, y_tr = X.iloc[train_idx], y_log[train_idx]
    X_va, y_va = X.iloc[val_idx], y_log[val_idx]

    model = xgb.XGBRegressor(**xgb_params)
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        verbose=False,
    )

    oof_pred_log[val_idx] = model.predict(X_va)
    test_pred_log += model.predict(X_test) / skf.n_splits

oof_pred_hours = np.clip(np.expm1(oof_pred_log), 0.1, 140.7)
test_pred_hours = np.clip(np.expm1(test_pred_log), 0.1, 140.7)

cv_rmsle = root_mean_squared_log_error(y_actual, oof_pred_hours)
print(f"5-Fold Cross-Validation RMSLE: {cv_rmsle:.5f}")

# J4f to know what model think
importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("\nTop 10 Most Important Features:")
print(importances.head(10).to_string())

submission = pd.DataFrame({
    "project_id": test_ids,
    "hours_spent": np.round(test_pred_hours, 2),
})
submission.to_csv("predictions.csv", index=False)
print(f"\nSaved predictions.csv with {len(submission)} rows.")