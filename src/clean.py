"""
clean.py - turn raw Basketball-Reference schedule CSVs into one tidy table
of Houston Rockets HOME games, with game-context features.

Input:  data/raw/hou_YYYY.csv   (YYYY = year the season ENDS, e.g. 2025 = 2024-25)
Output: data/processed/home_games.csv

Run from the project root with the venv active:
    python src/clean.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "dataraw"
OUT_FILE = ROOT / "dataprocessed" / "home_games.csv"

CAPACITY = 18_055                          # Toyota Center basketball capacity
EXCLUDE_SEASONS = {2021}                   # 2020-21: little or no fans allowed
COVID_CUTOFF = pd.Timestamp("2020-03-11")  # NBA suspended play in 2019-20


def find_col(df, allowed):
    """Return the first column whose non-empty values are all in `allowed`.
    Used to find Basketball-Reference's unlabeled '@' and 'W/L' columns."""
    for col in df.columns:
        vals = df[col].dropna().astype(str).str.strip()
        vals = vals[vals != ""]
        if len(vals) > 0 and vals.isin(allowed).all():
            return col
    return None


def start_hour(text):
    """'8:00p' -> 20, '1:30p' -> 13.5, missing -> None"""
    if not isinstance(text, str) or ":" not in text:
        return None
    text = text.strip().lower()
    pm = text.endswith("p")
    hh, mm = text.rstrip("ap").split(":")
    hour = int(hh) % 12 + (12 if pm else 0)
    return hour + int(mm) / 60


def load_season(path):
    season = int(path.stem.split("_")[1])
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]

    # Drop the header rows Basketball-Reference repeats inside the table
    df = df[pd.to_numeric(df["G"], errors="coerce").notna()].copy()

    loc_col = find_col(df, {"@"})        # '@' = away game, blank = home
    res_col = find_col(df, {"W", "L"})   # result of the game

    # Parse dates: Basketball-Reference format first, then any other common format
    raw_dates = df["Date"].astype(str).str.strip()
    dates = pd.to_datetime(raw_dates, format="%a, %b %d, %Y", errors="coerce")
    retry = dates.isna()
    dates[retry] = pd.to_datetime(raw_dates[retry], format="mixed", errors="coerce")
    if dates.isna().any():
        bad = df.loc[dates.isna(), ["G", "Date", "Opponent"]]
        raise SystemExit(
            f"\nCould not read {len(bad)} date(s) in {path.name}. "
            f"Fix these rows in the raw file, then run again:\n{bad.to_string(index=False)}"
        )

    out = pd.DataFrame({
        "season": season,
        "game_num": df["G"].astype(int),
        "date": dates,
        "start_hour": df.get("Start (ET)", pd.Series(index=df.index)).map(start_hour),
        "is_home": df[loc_col].isna() if loc_col else True,
        "opponent": df["Opponent"].str.strip(),
        "result": df[res_col] if res_col else None,
        "rockets_pts": pd.to_numeric(df["Tm"], errors="coerce"),
        "opp_pts": pd.to_numeric(df["Opp"], errors="coerce"),
        "attendance": pd.to_numeric(
            df["Attend."].astype(str).str.replace(",", ""), errors="coerce"
        ),
    }).sort_values("date").reset_index(drop=True)

    # --- Context features: computed on ALL games, using only info known BEFORE tipoff
    won = (out["result"] == "W").astype(int)
    played = out["result"].isin(["W", "L"]).astype(int)
    out["wins_before"] = won.cumsum() - won
    out["games_before"] = played.cumsum() - played
    out["win_pct_before"] = (out["wins_before"] / out["games_before"]).fillna(0.5)
    out["last10_win_pct"] = won.shift(1).rolling(10, min_periods=1).mean().fillna(0.5)
    out["days_rest"] = out["date"].diff().dt.days
    out["is_back_to_back"] = (out["days_rest"] == 1).astype(int)

    return out


def main():
    files = sorted(RAW_DIR.glob("hou_*.csv"))
    if not files:
        raise SystemExit(f"No files found in {RAW_DIR}. Expected names like hou_2025.csv")

    games = pd.concat([load_season(f) for f in files], ignore_index=True)

    # Keep home games only, and remove COVID-affected games
    home = games[games["is_home"]].copy()
    home = home[~home["season"].isin(EXCLUDE_SEASONS)]
    home = home[~((home["season"] == 2020) & (home["date"] >= COVID_CUTOFF))]

    # Calendar features
    home["weekday"] = home["date"].dt.day_name()
    home["is_weekend"] = home["date"].dt.dayofweek.isin([4, 5, 6]).astype(int)  # Fri-Sun
    home["month"] = home["date"].dt.month
    home["fill_rate"] = home["attendance"] / CAPACITY
    home["is_future"] = home["attendance"].isna().astype(int)  # not played yet

    home = home.drop(columns=["is_home"])
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    home.to_csv(OUT_FILE, index=False)

    # Sanity check summary
    print(f"Saved {len(home)} home games to {OUT_FILE}\n")
    summary = home.groupby("season").agg(
        home_games=("date", "count"),
        avg_attendance=("attendance", "mean"),
        avg_fill_rate=("fill_rate", "mean"),
        missing_attendance=("attendance", lambda s: s.isna().sum()),
    ).round(2)
    print(summary.to_string())


if __name__ == "__main__":
    main()