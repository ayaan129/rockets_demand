"""
train.py - forecast Rockets home-game fill rate and flag at-risk games.

Reads the model_features view from data/rockets.db and:
  1. Trains on past seasons, tests on the most recent COMPLETE season
     (a season-based split, so the model never sees the future)
  2. Compares three approaches: a simple baseline, Ridge regression, XGBoost
  3. Retrains the best model on every completed season and forecasts the
     current season's upcoming home games

Outputs:
  reports/model_results.csv          accuracy of each model on the test season
  reports/feature_importance.csv     what drives demand (Ridge coefficients + XGBoost importance)
  data/processed/predictions.csv     test-season + upcoming games with predictions (for Tableau)

Run from the project root with the venv active:
    python src/train.py
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "rockets.db"
REPORTS = ROOT / "reports"
PRED_FILE = ROOT / "dataprocessed" / "predictions.csv"

CAPACITY = 18_055
AT_RISK = 0.95          # a game under 95% full is "at risk"

NUMERIC = ["opp_prev_win_pct", "win_pct_before", "last10_win_pct", "games_before",
           "start_hour", "days_rest", "is_back_to_back", "is_weekend",
           "rockets_prev_win_pct", "prev_season_fill"]
CATEGORICAL = ["weekday", "month", "opp_tier"]
TARGET = "fill_rate"


def load_data():
    with sqlite3.connect(DB_PATH) as con:
        df = pd.read_sql("SELECT * FROM model_features", con, parse_dates=["date"])
        # Rockets' own record LAST season (known before the season starts)
        hou = pd.read_sql("""
            SELECT ts.season + 1 AS season, ts.win_pct AS rockets_prev_win_pct
            FROM team_seasons ts JOIN teams t ON t.team_id = ts.team_id
            WHERE t.name = 'Houston Rockets'
        """, con)
    df = df.merge(hou, on="season", how="left")

    # Last season's average fill rate (fan-base momentum). Uses the previous
    # season that has data, e.g. 2021-22 looks back to 2019-20.
    season_fill = df[df["is_future"] == 0].groupby("season")["fill_rate"].mean()
    seasons = sorted(season_fill.index)
    prev_fill = {s: season_fill[seasons[i - 1]] for i, s in enumerate(seasons) if i > 0}
    # the current season looks back to the last completed one
    for s in df["season"].unique():
        if s not in prev_fill:
            earlier = [x for x in seasons if x < s]
            prev_fill[s] = season_fill[earlier[-1]] if earlier else np.nan
    df["prev_season_fill"] = df["season"].map(prev_fill)

    df["month"] = df["month"].astype(str)
    df["days_rest"] = df["days_rest"].fillna(3).clip(upper=7)   # first game of season / long breaks
    df["start_hour"] = df["start_hour"].fillna(df["start_hour"].median())
    return df


def preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def make_models():
    return {
        "Ridge regression": Pipeline([("prep", preprocessor()), ("model", Ridge(alpha=1.0))]),
        "XGBoost": Pipeline([("prep", preprocessor()), ("model", XGBRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42))]),
    }


def evaluate(name, y_true, y_pred):
    at_risk_true = y_true < AT_RISK
    at_risk_pred = y_pred < AT_RISK
    return {
        "model": name,
        "MAE_fans": round(mean_absolute_error(y_true, y_pred) * CAPACITY),
        "MAE_fill_pct": round(mean_absolute_error(y_true, y_pred) * 100, 2),
        "at_risk_games_actual": int(at_risk_true.sum()),
        "at_risk_flagged": int(at_risk_pred.sum()),
        "at_risk_precision": round(precision_score(at_risk_true, at_risk_pred, zero_division=0), 2),
        "at_risk_recall": round(recall_score(at_risk_true, at_risk_pred, zero_division=0), 2),
    }


def main():
    df = load_data()
    played = df[(df["is_future"] == 0) & df["prev_season_fill"].notna()]
    upcoming = df[df["is_future"] == 1]

    # Most recent season where every home game has been played = test season
    complete = played.groupby("season").size()
    complete = complete[~complete.index.isin(upcoming["season"].unique())]
    test_season = complete.index.max()
    train = played[played["season"] < test_season]
    test = played[played["season"] == test_season]
    print(f"Train: {train['season'].min()}-{train['season'].max()} ({len(train)} games)   "
          f"Test: {test_season} ({len(test)} games)   Upcoming: {len(upcoming)} games\n")

    X_cols = NUMERIC + CATEGORICAL
    results, test_preds = [], test[["game_id", "season", "date", "weekday", "opponent",
                                     "opp_tier", "attendance", "fill_rate"]].copy()

    # 1. Baseline: average fill rate for that opponent tier in the training seasons
    tier_avg = train.groupby("opp_tier")[TARGET].mean()
    base_pred = test["opp_tier"].map(tier_avg).fillna(train[TARGET].mean())
    results.append(evaluate("Baseline (tier average)", test[TARGET], base_pred))
    test_preds["pred_baseline"] = base_pred.values

    # 2 + 3. Ridge and XGBoost
    fitted = {}
    for name, model in make_models().items():
        model.fit(train[X_cols], train[TARGET])
        pred = model.predict(test[X_cols])
        results.append(evaluate(name, test[TARGET], pred))
        test_preds[f"pred_{name.split()[0].lower()}"] = pred
        fitted[name] = model

    results = pd.DataFrame(results)
    print("Test-season accuracy (lower MAE is better):")
    print(results.to_string(index=False))

    best_name = results.iloc[1:].sort_values("MAE_fans").iloc[0]["model"]
    beat = results.loc[results["model"] == best_name, "MAE_fans"].iloc[0] < results.iloc[0]["MAE_fans"]
    print(f"\nBest model: {best_name} "
          f"({'beats' if beat else 'does NOT beat'} the baseline)")

    # ---- What drives demand? ----
    ridge = fitted["Ridge regression"]
    names = ridge.named_steps["prep"].get_feature_names_out()
    importance = pd.DataFrame({
        "feature": [n.split("__", 1)[1] for n in names],
        "ridge_coef_fill_pct": ridge.named_steps["model"].coef_ * 100,
        "xgb_importance": fitted["XGBoost"].named_steps["model"].feature_importances_,
    }).sort_values("xgb_importance", ascending=False).round(3)
    print("\nTop drivers (XGBoost importance; Ridge = fill-% change per 1 std / category):")
    print(importance.head(10).to_string(index=False))

    # ---- Forecast upcoming games: retrain best model on ALL completed games ----
    final = make_models()[best_name]
    final.fit(played[X_cols], played[TARGET])
    future = upcoming[["game_id", "season", "date", "weekday", "opponent", "opp_tier"]].copy()
    future["pred_fill_rate"] = final.predict(upcoming[X_cols]) if len(upcoming) else []

    # ---- Save outputs for Tableau + the write-up ----
    best_col = f"pred_{best_name.split()[0].lower()}"
    test_preds["pred_fill_rate"] = test_preds[best_col]
    test_preds["set"] = "Test season (actual vs predicted)"
    future["set"] = "Upcoming (forecast)"
    out = pd.concat([test_preds, future], ignore_index=True)
    out["pred_attendance"] = (out["pred_fill_rate"] * CAPACITY).round()
    out["predicted_at_risk"] = (out["pred_fill_rate"] < AT_RISK).astype(int)

    REPORTS.mkdir(exist_ok=True)
    PRED_FILE.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORTS / "model_results.csv", index=False)
    importance.to_csv(REPORTS / "feature_importance.csv", index=False)
    out.to_csv(PRED_FILE, index=False)

    if len(future):
        risky = out[(out["set"] == "Upcoming (forecast)") & (out["predicted_at_risk"] == 1)]
        print(f"\nUpcoming home games flagged at risk (<{AT_RISK:.0%} full): {len(risky)}")
        if len(risky):
            print(risky[["date", "weekday", "opponent", "pred_attendance"]]
                  .assign(date=lambda d: d["date"].dt.date).to_string(index=False))

    print(f"\nSaved: reports/model_results.csv, reports/feature_importance.csv, {PRED_FILE.name}")


if __name__ == "__main__":
    main()