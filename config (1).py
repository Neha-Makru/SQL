import os

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR              = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR         = os.path.join(BASE_DIR, "artifacts")
VERSIONS_DIR          = os.path.join(ARTIFACTS_DIR, "versions")
TRAINING_DATA_PATH    = os.path.join(BASE_DIR, "ml_training_data_final.xlsx")

# "Current" = the live, promoted model that inference.py / production code
# should use. These two paths always point at whichever version was last
# promoted — they are copies of the versioned files below, not symlinks,
# for portability across OSes (including Windows).
MODEL_PIPELINE_PATH   = os.path.join(ARTIFACTS_DIR, "xgb_model.pkl")
PREPROCESSOR_PATH     = os.path.join(ARTIFACTS_DIR, "preprocessor.pkl")
CURRENT_VERSION_PATH  = os.path.join(ARTIFACTS_DIR, "current_version.json")

OUTPUT_NEW_PATH       = os.path.join(BASE_DIR, "gm_predictions_output.xlsx")

os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(VERSIONS_DIR, exist_ok=True)

# ── Model promotion policy ────────────────────────────────────────────────────
# A newly trained model is only promoted to "current" (i.e. replaces the live
# model that inference uses) if its Test R² is not worse than the currently
# deployed model's Test R² by more than this tolerance. This stops a single
# bad retrain (e.g. caused by a data quality slip) from silently degrading
# the production model. Every trained version is still saved to
# artifacts/versions/ regardless of promotion, so nothing is ever lost.
PROMOTION_R2_TOLERANCE = 0.02   # allow up to a 2-point R² drop before blocking

# ── Data Schema ───────────────────────────────────────────────────────────────
TARGET   = "Predicted Gross Margin PCT"

FEATURES = [
    "Avg Discount Rate",
    "List Price Adherence",
    "High-Margin Mix Share",
    "Volume Growth",
]

# ── Driver/Impact columns ──────────────────────────────────────────────────────
# Number of "Driver_N" / "Impact_N" columns to generate in Q3_Predictions and
# inference output. Automatically scales with FEATURES — never exceeds the
# number of features available, and is capped so a large feature set doesn't
# explode column count.
N_DRIVERS = min(len(FEATURES), 5)

# ── XGBoost Hyperparameters ───────────────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators":     300,
    "max_depth":        4,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "reg_alpha":        0.1,
    "reg_lambda":       1.0,
    "random_state":     42,
    "n_jobs":           -1,
}
