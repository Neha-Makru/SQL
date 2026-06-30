"""
GM Percentage Prediction Pipeline
──────────────────────────────────
Trains an XGBoost model on historical dealer data, versions the resulting
artifacts, and writes a 3-sheet Excel report.

Artifact outputs (artifacts/):
  xgb_model.pkl         – the currently LIVE model (used by inference.py)
  preprocessor.pkl      – the currently LIVE scaler
  current_version.json  – metadata for whichever version is live
  versions/<version_id>/xgb_model.pkl, preprocessor.pkl
                         – an immutable, timestamped copy of every model
                           ever trained, whether or not it was promoted

Versioning & promotion:
  Every run gets a unique version_id (vYYYYMMDD_HHMMSS) and is always saved
  under artifacts/versions/ — no trained model is ever discarded. The new
  model is only PROMOTED to the live xgb_model.pkl / preprocessor.pkl slot
  if its Test R2 is not worse than the currently live model's Test R2 by
  more than config.PROMOTION_R2_TOLERANCE. If a retrain underperforms, the
  previous live model keeps serving inference, and the underperforming
  version is kept on disk for inspection rather than silently deployed.

Excel outputs:
  Sheet 1 – Full_Predictions
  Sheet 2 – Model_Audit       (includes version ID + promotion decision)
  Sheet 3 – Next_Quarter_Forecast

Forecast logic:
  The forecast sheet always targets the quarter immediately AFTER the most
  recent (Year, Quarter) present in the input data — not a fixed quarter.
  As new quarters of actuals are appended to the training file over time,
  re-running this script automatically rolls the forecast forward
  (e.g. data through Q2 → forecasts Q3; data through Q3 → forecasts Q4;
  Q4 rolls over into Q1 of the following year).
"""

import os
import json
import shutil
import warnings
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from openpyxl import load_workbook
from openpyxl.styles import (
    Font, PatternFill, Alignment, Border, Side, numbers
)
from openpyxl.utils import get_column_letter

import config

warnings.filterwarnings("ignore", category=UserWarning)

# ── Styling constants ─────────────────────────────────────────────────────────
NAVY   = "1F3864"
WHITE  = "FFFFFF"
GREY   = "D9D9D9"
LIGHT  = "EEF2F7"
GREEN  = "E2EFDA"
RED    = "FFDDC1"
ACCENT = "2E75B6"

def _thin_border():
    s = Side(style="thin", color="BFBFBF")
    return Border(left=s, right=s, top=s, bottom=s)

def _style_header_row(ws, row_idx: int, col_count: int):
    """Navy background, white bold text, centred."""
    for col in range(1, col_count + 1):
        cell = ws.cell(row=row_idx, column=col)
        cell.font      = Font(bold=True, color=WHITE, name="Calibri", size=10)
        cell.fill      = PatternFill("solid", fgColor=NAVY)
        cell.alignment = Alignment(horizontal="center", vertical="center",
                                   wrap_text=True)
        cell.border    = _thin_border()

def _style_data_rows(ws, start_row: int, end_row: int, col_count: int):
    """Alternating row shading + border on all data cells."""
    for r in range(start_row, end_row + 1):
        fill_color = LIGHT if r % 2 == 0 else WHITE
        for c in range(1, col_count + 1):
            cell = ws.cell(row=r, column=c)
            cell.fill      = PatternFill("solid", fgColor=fill_color)
            cell.border    = _thin_border()
            cell.font      = Font(name="Calibri", size=9)
            cell.alignment = Alignment(vertical="center")

def _autofit_columns(ws, min_w: int = 8, max_w: int = 30):
    for col in ws.columns:
        width = max(
            (len(str(cell.value)) for cell in col if cell.value is not None),
            default=min_w,
        )
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(
            max(width + 2, min_w), max_w
        )

def _freeze_header(ws):
    ws.freeze_panes = "A2"

def _format_pct_columns(ws, col_indices, start_row, end_row):
    """Apply percentage number format to specific columns."""
    for c in col_indices:
        for r in range(start_row, end_row + 1):
            ws.cell(row=r, column=c).number_format = "0.00%"

def _format_currency_columns(ws, col_indices, start_row, end_row):
    for c in col_indices:
        for r in range(start_row, end_row + 1):
            ws.cell(row=r, column=c).number_format = '#,##0.00'

def _apply_delta_coloring(ws, col_idx, start_row, end_row):
    """Green if delta > 0, red if < 0. NaN / blank cells are left unstyled."""
    for r in range(start_row, end_row + 1):
        cell = ws.cell(row=r, column=col_idx)
        try:
            val = float(cell.value)
            if val != val:   # NaN check (NaN != NaN is True)
                continue
            cell.fill = PatternFill("solid", fgColor=GREEN if val >= 0 else RED)
        except (TypeError, ValueError):
            pass

# ── Metrics helper ────────────────────────────────────────────────────────────
def _metrics(model, X, y):
    preds = model.predict(X)
    return round(r2_score(y, preds), 4), round(mean_absolute_error(y, preds), 4)

# ── Data quality validation ───────────────────────────────────────────────────
def _validate_data_quality(df_hist: pd.DataFrame, features: list,
                            min_rows: int = 50) -> list:
    """
    Run pre-training sanity checks on the historical (actuals-only) slice of
    the data. Returns a list of warning strings (non-fatal issues). Raises
    ValueError immediately for fatal issues that would corrupt training.

    This does NOT touch the modelling logic, the feature set, the forecast
    logic, or the output sheets — it only gates what reaches model.fit().
    """
    warnings_found = []

    # ── Fatal: not enough rows to train/test split meaningfully ──────────────
    if len(df_hist) < min_rows:
        raise ValueError(
            f"Only {len(df_hist)} historical row(s) with actuals found — "
            f"need at least {min_rows} to train a reliable model. "
            f"Check that 'Actual Gross Margin %' is populated correctly."
        )

    # ── Fatal: missing values in feature columns ──────────────────────────────
    feature_na = df_hist[features].isna().sum()
    bad_features = feature_na[feature_na > 0]
    if not bad_features.empty:
        detail = ", ".join(f"{col} ({n} missing)" for col, n in bad_features.items())
        raise ValueError(
            f"Missing values found in feature column(s): {detail}. "
            f"Fill, impute, or drop these rows before training — "
            f"StandardScaler/XGBoost cannot train on NaN feature values."
        )

    # ── Fatal: a feature column is entirely constant (dead/broken feed) ───────
    for col in features:
        if df_hist[col].nunique(dropna=True) <= 1:
            raise ValueError(
                f"Feature column '{col}' has only one unique value across all "
                f"{len(df_hist)} historical rows. This usually means a broken "
                f"data feed or a column that was filled with a placeholder. "
                f"A constant feature carries no predictive signal and likely "
                f"indicates a data quality problem upstream."
            )

    # ── Fatal: missing identity columns needed downstream (Dealer ID etc.) ────
    identity_cols = ["Dealer ID", "Dealer Name", "Year", "Quarter"]
    id_na = df_hist[identity_cols].isna().sum()
    bad_ids = id_na[id_na > 0]
    if not bad_ids.empty:
        detail = ", ".join(f"{col} ({n} missing)" for col, n in bad_ids.items())
        raise ValueError(
            f"Missing values found in identity column(s): {detail}. "
            f"These are required to build the Dealer summary and forecast sheets."
        )

    # ── Warning (non-fatal): target value out of plausible margin range ───────
    target = df_hist["Actual Gross Margin %"]
    out_of_range = ((target < -0.5) | (target > 1.0)).sum()
    if out_of_range > 0:
        warnings_found.append(
            f"{out_of_range} row(s) have 'Actual Gross Margin %' outside the "
            f"plausible [-50%, 100%] range — these will still be used for "
            f"training but may be data-entry errors worth checking."
        )

    # ── Warning (non-fatal): extreme outliers in feature columns (z-score) ────
    for col in features:
        col_data = df_hist[col]
        std = col_data.std()
        if std > 0:
            z = ((col_data - col_data.mean()) / std).abs()
            n_outliers = (z > 5).sum()
            if n_outliers > 0:
                warnings_found.append(
                    f"{n_outliers} row(s) in '{col}' are extreme outliers "
                    f"(more than 5 standard deviations from the mean) — "
                    f"verify these aren't unit errors (e.g. % stored as a "
                    f"whole number instead of a fraction)."
                )

    # ── Warning (non-fatal): class imbalance in row volume per dealer ─────────
    dealer_counts = df_hist["Dealer ID"].value_counts()
    if len(dealer_counts) > 1 and dealer_counts.min() == 1 and dealer_counts.max() / dealer_counts.min() > 20:
        warnings_found.append(
            f"Dealer row counts are highly imbalanced (min={dealer_counts.min()}, "
            f"max={dealer_counts.max()}) — the model may underweight dealers "
            f"with very few historical rows."
        )

    return warnings_found

# ── Model versioning ──────────────────────────────────────────────────────────
def _load_current_version_metadata():
    """Read the metadata of the currently-promoted (live) model, if any."""
    if not os.path.exists(config.CURRENT_VERSION_PATH):
        return None
    try:
        with open(config.CURRENT_VERSION_PATH, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def _save_version_artifacts(model, scaler, version_id: str) -> str:
    """
    Save model + scaler into their own immutable versioned folder under
    artifacts/versions/<version_id>/. This copy is never overwritten —
    it's a permanent record of every trained model, promoted or not.
    Returns the path to the version folder.
    """
    version_dir = os.path.join(config.VERSIONS_DIR, version_id)
    os.makedirs(version_dir, exist_ok=True)
    joblib.dump(model,  os.path.join(version_dir, "xgb_model.pkl"))
    joblib.dump(scaler, os.path.join(version_dir, "preprocessor.pkl"))
    return version_dir


def _promote_version(version_dir: str, metadata: dict):
    """
    Copy a version's artifacts into the 'current' (live) slot that
    inference.py and other production code reads from, and write its
    metadata to current_version.json so every future run knows what
    it's comparing against.
    """
    shutil.copyfile(os.path.join(version_dir, "xgb_model.pkl"),  config.MODEL_PIPELINE_PATH)
    shutil.copyfile(os.path.join(version_dir, "preprocessor.pkl"), config.PREPROCESSOR_PATH)
    with open(config.CURRENT_VERSION_PATH, "w") as f:
        json.dump(metadata, f, indent=2)


def _decide_promotion(new_r2_test: float, previous_meta: dict | None,
                       tolerance: float) -> tuple:
    """
    Decide whether the newly trained model should be promoted to 'current'.
    Returns (should_promote: bool, reason: str).

    Promotion rules:
      - No previous model exists yet → always promote (first run / cold start).
      - Previous model exists → promote only if new R2_Test is within
        `tolerance` of (or better than) the previous model's recorded R2_Test.
    """
    if previous_meta is None or "r2_test" not in previous_meta:
        return True, "No previously promoted model found — promoting as the first live version."

    prev_r2 = previous_meta["r2_test"]
    delta   = new_r2_test - prev_r2

    if delta >= -tolerance:
        return True, (
            f"New R2_Test ({new_r2_test:.4f}) vs. previous live model "
            f"({prev_r2:.4f}) — delta {delta:+.4f}, within tolerance "
            f"(\u00b1{tolerance}). Promoted."
        )
    else:
        return False, (
            f"New R2_Test ({new_r2_test:.4f}) is worse than the previous live "
            f"model ({prev_r2:.4f}) by {abs(delta):.4f}, exceeding the allowed "
            f"tolerance (\u00b1{tolerance}). NOT promoted — the previous model "
            f"remains live. This version was still saved to artifacts/versions/ "
            f"for inspection."
        )

# ── Main pipeline ─────────────────────────────────────────────────────────────
def run_production_pipeline():
    execution_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{execution_time}] Pipeline started.")

    # 1. Load ─────────────────────────────────────────────────────────────────
    df = pd.read_excel(config.TRAINING_DATA_PATH, sheet_name="Sheet1")
    print(f"  Loaded {len(df):,} rows × {len(df.columns)} columns.")

    # 2. Validate ─────────────────────────────────────────────────────────────
    if not config.FEATURES:
        raise ValueError(
            "config.FEATURES is empty. At least one feature column is required "
            "to train a model."
        )

    required_cols = {
        "Year", "Quarter", "Dealer Name", "Dealer ID",
        "Product Line", "Total List Value", "Actual Gross Margin %",
    } | set(config.FEATURES)

    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise KeyError(f"Missing required columns: {', '.join(missing)}")
    print(f"  Training on {len(config.FEATURES)} feature(s): {', '.join(config.FEATURES)}")

    # 3. Temporal split ───────────────────────────────────────────────────────
    # "Historical" rows are simply rows that HAVE a ground-truth actual margin
    # to learn from — there is no hardcoded year cutoff. This means the
    # pipeline automatically uses every quarter of real actuals as they are
    # appended to the training file over time, and treats any row with a
    # missing "Actual Gross Margin %" as not-yet-realised (future/forecast).
    df_hist = df[df["Actual Gross Margin %"].notna()].copy()
    if df_hist.empty:
        raise ValueError(
            "No rows with a populated 'Actual Gross Margin %' were found. "
            "At least one row of historical actuals is required to train."
        )

    latest_hist_year    = int(df_hist["Year"].max())
    latest_hist_quarter = int(df_hist.loc[df_hist["Year"] == latest_hist_year, "Quarter"].max())
    print(f"  Historical rows (with actuals): {len(df_hist):,} "
          f"(through Year={latest_hist_year}, Quarter={latest_hist_quarter})")

    # 3b. Data quality validation ──────────────────────────────────────────────
    # Hard-fails on issues that would corrupt training (NaN features, constant
    # columns, missing identity fields, too few rows). Soft-warns on issues
    # that are still trainable but worth a human looking at (outliers,
    # out-of-range targets, dealer row-count imbalance).
    quality_warnings = _validate_data_quality(df_hist, config.FEATURES)
    if quality_warnings:
        print(f"  Data quality warnings ({len(quality_warnings)}):")
        for w in quality_warnings:
            print(f"    \u26a0  {w}")
    else:
        print("  Data quality checks passed with no warnings.")

    X_all  = df_hist[config.FEATURES]
    y_all  = df_hist["Actual Gross Margin %"]          # train on actuals
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_all, y_all, test_size=0.20, random_state=42
    )

    # 4. Preprocessing ────────────────────────────────────────────────────────
    scaler       = StandardScaler()
    X_tr_sc      = scaler.fit_transform(X_tr)
    X_te_sc      = scaler.transform(X_te)

    # 5. Train ────────────────────────────────────────────────────────────────
    print("  Training LinearRegression baseline…")
    baseline = LinearRegression().fit(X_tr_sc, y_tr)

    print("  Training XGBRegressor primary model…")
    primary = XGBRegressor(**config.XGB_PARAMS).fit(X_tr_sc, y_tr)

    # 6. Version, evaluate, and conditionally promote artifacts ───────────────
    # Every training run gets a unique, immutable version ID derived from the
    # run timestamp. The model + scaler are always saved under
    # artifacts/versions/<version_id>/ regardless of what happens next — no
    # trained model is ever discarded. Whether this version becomes the
    # "live" model that inference reads from depends on whether its test
    # performance holds up against whatever is currently live.
    version_id = "v" + datetime.now().strftime("%Y%m%d_%H%M%S")
    new_r2_test, new_mae_test = _metrics(primary, X_te_sc, y_te)

    version_dir = _save_version_artifacts(primary, scaler, version_id)
    print(f"  Trained model saved as version: {version_id}")
    print(f"    → {version_dir}/")

    previous_meta = _load_current_version_metadata()
    should_promote, promotion_reason = _decide_promotion(
        new_r2_test, previous_meta, config.PROMOTION_R2_TOLERANCE
    )

    version_metadata = {
        "version_id":   version_id,
        "trained_at":   execution_time,
        "r2_test":      new_r2_test,
        "mae_test":     new_mae_test,
        "n_features":   len(config.FEATURES),
        "features":     config.FEATURES,
        "n_train_rows": len(df_hist),
    }

    if should_promote:
        _promote_version(version_dir, version_metadata)
        print(f"  PROMOTED to live model.  {promotion_reason}")
    else:
        print(f"  NOT promoted — previous live model retained.  {promotion_reason}")

    print(f"  Artifacts directory → {config.ARTIFACTS_DIR}/")

    # 7. Inference on full dataset ────────────────────────────────────────────
    X_full_sc = scaler.transform(df[config.FEATURES])
    df[config.TARGET]                  = primary.predict(X_full_sc).round(4)
    df["Predicted Invoice Price"]      = (
        df["Total List Value"] * (1.0 - df[config.TARGET])
    ).round(2)
    df["Predicted COGS"]               = (
        df["Predicted Invoice Price"] * (1.0 - df[config.TARGET])
    ).round(2)
    df["Delta Margin"]                 = (
        df[config.TARGET] - df["Actual Gross Margin %"]
    ).round(4)

    # 8. Sheet 2 – Model Audit ────────────────────────────────────────────────
    promoted_label = "Yes (live)" if should_promote else "No (previous version still live)"

    meta_df = pd.DataFrame({
        "Section":         ["Metadata"] * 6,
        "Metric":          ["Last Trained Time", "Model Version",
                            "Promoted to Live", "Promotion Decision",
                            "Historical Rows Used", "Historical Data Through"],
        "Linear_Baseline": [execution_time, version_id, promoted_label,
                            promotion_reason, len(df_hist),
                            f"Year={latest_hist_year}, Quarter={latest_hist_quarter}"],
        "XGBoost_Primary": [execution_time, version_id, promoted_label,
                            promotion_reason, len(df_hist),
                            f"Year={latest_hist_year}, Quarter={latest_hist_quarter}"],
    })

    perf_df = pd.DataFrame({
        "Section": ["Model Performance"] * 4,
        "Metric":  ["R2_Train", "MAE_Train", "R2_Test", "MAE_Test"],
        "Linear_Baseline": [
            *_metrics(baseline, X_tr_sc, y_tr),
            *_metrics(baseline, X_te_sc, y_te),
        ],
        "XGBoost_Primary": [
            *_metrics(primary, X_tr_sc, y_tr),
            new_r2_test, new_mae_test,
        ],
    })

    imp_df = pd.DataFrame({
        "Section":         ["Feature Importance"] * len(config.FEATURES),
        "Metric":          config.FEATURES,
        "XGBoost_Primary": primary.feature_importances_.round(4),
    })

    # Feature impact via XGBoost gain importance (no SHAP version conflicts)
    gain_scores = primary.get_booster().get_score(importance_type="gain")
    gain_vals   = np.array([gain_scores.get(f"f{i}", 0.0) for i in range(len(config.FEATURES))])
    total_gain  = gain_vals.sum() or 1.0
    shap_df = pd.DataFrame({
        "Section":         ["Feature Impact (Gain)"] * len(config.FEATURES),
        "Metric":          config.FEATURES,
        "XGBoost_Primary": (gain_vals / total_gain).round(4),
    })

    audit_blocks = [meta_df, perf_df, imp_df, shap_df]

    if quality_warnings:
        warn_df = pd.DataFrame({
            "Section": ["Data Quality Warnings"] * len(quality_warnings),
            "Metric":  [f"Warning {i+1}" for i in range(len(quality_warnings))],
            "XGBoost_Primary": quality_warnings,
        })
        audit_blocks.append(warn_df)

    audit_df = pd.concat(audit_blocks, ignore_index=True)

    # 10. Sheet 3 – Next-Quarter Forecast ─────────────────────────────────────
    # Determine the most recent (Year, Quarter) with actual ground-truth data,
    # then target the quarter immediately following it. This makes the
    # forecast roll forward automatically as new quarters of actuals are
    # appended to the training file — no hardcoded year/quarter. We use
    # df_hist (not df) so any pre-existing placeholder/future rows in the
    # input file don't distort the rollover target.
    latest_year    = latest_hist_year
    latest_quarter = latest_hist_quarter

    if latest_quarter == 4:
        forecast_year, forecast_quarter = latest_year + 1, 1
    else:
        forecast_year, forecast_quarter = latest_year, latest_quarter + 1

    print(f"  Latest data found: Year={latest_year}, Quarter={latest_quarter}")
    print(f"  Forecasting:       Year={forecast_year}, Quarter={forecast_quarter}")

    latest = (
        df.sort_values(["Year", "Quarter"])
          .groupby("Dealer Name", as_index=False)
          .last()
          .copy()
    )
    latest[["Year", "Quarter"]] = [forecast_year, forecast_quarter]

    latest_sc      = scaler.transform(latest[config.FEATURES])
    next_q_preds   = primary.predict(latest_sc).round(4)

    next_q_forecast = latest[
        ["Dealer ID", "Dealer Name", "Product Line", "Year", "Quarter"]
    ].copy()
    next_q_forecast[config.TARGET] = next_q_preds

    # Driver columns: rank features by normalised gain importance per row
    # (gain weight * feature value deviation from mean — no SHAP needed)
    feat_weights = np.array([gain_scores.get(f"f{i}", 0.0) for i in range(len(config.FEATURES))])
    X_latest_raw = latest[config.FEATURES].values
    X_mean       = df_hist[config.FEATURES].mean().values
    impact_matrix = feat_weights * (X_latest_raw - X_mean)   # shape (n_dealers, n_features)

    for rank in range(1, config.N_DRIVERS + 1):
        order = np.argsort(np.abs(impact_matrix), axis=1)
        next_q_forecast[f"Driver_{rank}"] = [
            config.FEATURES[order[i, -rank]] for i in range(len(latest))
        ]
        next_q_forecast[f"Impact_{rank}"] = [
            round(impact_matrix[i, order[i, -rank]], 4)
            for i in range(len(latest))
        ]

    # 11. Write Excel (structure unchanged, formatting improved) ──────────────
    with pd.ExcelWriter(config.OUTPUT_NEW_PATH, engine="openpyxl") as writer:
        df.to_excel(writer,              sheet_name="Full_Predictions",        index=False)
        audit_df.to_excel(writer,        sheet_name="Model_Audit",             index=False)
        next_q_forecast.to_excel(writer, sheet_name="Next_Quarter_Forecast",   index=False)

    # 12. Post-process formatting ──────────────────────────────────────────────
    wb = load_workbook(config.OUTPUT_NEW_PATH)

    for sheet_name in wb.sheetnames:
        ws         = wb[sheet_name]
        n_cols     = ws.max_column
        n_rows     = ws.max_row

        _style_header_row(ws, 1, n_cols)
        _style_data_rows(ws,  2, n_rows, n_cols)
        _autofit_columns(ws)
        _freeze_header(ws)
        ws.sheet_view.showGridLines = False

        # Per-sheet specific formatting
        headers = [ws.cell(1, c).value for c in range(1, n_cols + 1)]

        def col_of(name):
            try: return headers.index(name) + 1
            except ValueError: return None

        if sheet_name == "Full_Predictions":
            pct_cols = [config.TARGET, "Actual Gross Margin %", "Delta Margin"] + config.FEATURES
            for col_name in pct_cols:
                c = col_of(col_name)
                if c: _format_pct_columns(ws, [c], 2, n_rows)
            for col_name in ["Total List Value", "Predicted Invoice Price",
                             "Predicted COGS"]:
                c = col_of(col_name)
                if c: _format_currency_columns(ws, [c], 2, n_rows)
            dc = col_of("Delta Margin")
            if dc: _apply_delta_coloring(ws, dc, 2, n_rows)

        elif sheet_name == "Model_Audit":
            # Shade section dividers in a mid-blue
            section_col = col_of("Section")
            prev_section = None
            shade = False
            for r in range(2, n_rows + 1):
                sec = ws.cell(r, section_col).value if section_col else None
                if sec != prev_section:
                    shade = not shade
                    prev_section = sec
                if shade:
                    for c in range(1, n_cols + 1):
                        ws.cell(r, c).fill = PatternFill("solid", fgColor="DCE6F1")

        elif sheet_name == "Next_Quarter_Forecast":
            c = col_of(config.TARGET)
            if c: _format_pct_columns(ws, [c], 2, n_rows)
            # Colour impact columns: positive = green, negative = red
            for rank in range(1, config.N_DRIVERS + 1):
                ic = col_of(f"Impact_{rank}")
                if ic: _apply_delta_coloring(ws, ic, 2, n_rows)

    wb.save(config.OUTPUT_NEW_PATH)
    print(f"  Report saved → {config.OUTPUT_NEW_PATH}")
    print("Pipeline complete.")



# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_production_pipeline()
