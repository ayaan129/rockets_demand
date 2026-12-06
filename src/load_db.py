"""
load_db.py - build the SQLite database from the cleaned games + standings CSVs.

Inputs:
    data/processed/home_games.csv      (from src/clean.py)
    data/raw/standings_YYYY.csv        (Basketball-Reference "Team Ratings" tables)
    sql/schema.sql
Output:
    data/rockets.db

Run from the project root with the venv active:
    python src/load_db.py
"""
import io
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "dataraw"
GAMES_CSV = ROOT / "dataprocessed" / "home_games.csv"
SCHEMA = ROOT / "sql" / "schema.sql"
DB_PATH = ROOT / "data" / "rockets.db"

# Franchises that changed names during the period covered
NAME_FIXES = {"Charlotte Bobcats": "Charlotte Hornets"}


def read_standings(path):
    """Read one season's Team Ratings CSV, skipping any extra header line on top."""
    season = int(path.stem.split("_")[1])
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("Rk,"))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    df = df[pd.to_numeric(df["Rk"], errors="coerce").notna()]  # drop repeated headers

    team = df["Team"].str.replace("*", "", regex=False).str.strip().replace(NAME_FIXES)
    wins = df["W"].astype(int)
    losses = df["L"].astype(int)
    return pd.DataFrame({
        "season": season,
        "team": team,
        "wins": wins,
        "losses": losses,
        "win_pct": (wins / (wins + losses)).round(3),
    })


def main():
    files = sorted(RAW_DIR.glob("standings_*.csv"))
    if not files:
        raise SystemExit(f"No standings files in {RAW_DIR}. Expected names like standings_2024.csv")

    standings = pd.concat([read_standings(f) for f in files], ignore_index=True)
    games = pd.read_csv(GAMES_CSV)
    games["opponent"] = games["opponent"].replace(NAME_FIXES)

    # Build the teams table from every name we've seen
    names = sorted(set(standings["team"]) | set(games["opponent"]))
    teams = pd.DataFrame({"team_id": range(1, len(names) + 1), "name": names})
    team_id = dict(zip(teams["name"], teams["team_id"]))

    standings["team_id"] = standings["team"].map(team_id)
    games["opponent_id"] = games["opponent"].map(team_id)

    with sqlite3.connect(DB_PATH) as con:
        con.executescript(SCHEMA.read_text())
        teams.to_sql("teams", con, if_exists="append", index=False)
        standings[["team_id", "season", "wins", "losses", "win_pct"]].to_sql(
            "team_seasons", con, if_exists="append", index=False)
        games.drop(columns=["opponent"]).to_sql("games", con, if_exists="append", index=False)

        # ---- Sanity checks ----
        print(f"Database saved to {DB_PATH}\n")
        for table in ["teams", "team_seasons", "games"]:
            n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"{table:<13} {n:>5} rows")

        missing = pd.read_sql(
            "SELECT season, opponent FROM model_features WHERE opp_prev_win_pct IS NULL", con)
        if missing.empty:
            print("\nEvery game matched to its opponent's prior-season record.")
        else:
            print("\nGames with no prior-season record for the opponent "
                  "(missing standings file, or a team-name mismatch):")
            print(missing.drop_duplicates().to_string(index=False))

        print("\nAverage attendance by opponent tier (played games only):")
        print(pd.read_sql("""
            SELECT opp_tier,
                   COUNT(*)                     AS games,
                   ROUND(AVG(attendance))       AS avg_attendance,
                   ROUND(AVG(fill_rate) * 100, 1) AS avg_fill_pct
            FROM model_features
            WHERE is_future = 0
            GROUP BY opp_tier
            ORDER BY avg_attendance DESC
        """, con).to_string(index=False))


if __name__ == "__main__":
    main()