"""
download_bbref.py - download every Basketball-Reference table this project needs,
automatically, instead of copying and pasting.

Saves (same files and format you made by hand, so clean.py and load_db.py work unchanged):
    data/raw/hou_YYYY.csv         Rockets regular-season schedule + attendance
    data/raw/standings_YYYY.csv   League "Team Ratings" table (every team's W/L)

YYYY = the year the season ENDS (2025 = 2024-25).

Run from the project root with the venv active:
    pip install requests lxml
    python src/download_bbref.py

Takes about 2 minutes: Basketball-Reference allows ~20 requests per minute,
so the script waits between pages. Files that already exist are skipped
(the current season is always refreshed). Use --force to re-download everything.
"""
import sys
import time
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "dataraw"

BASE = "https://www.basketball-reference.com"
GAME_SEASONS = [2015, 2016, 2017, 2018, 2019, 2020, 2022, 2023, 2024, 2025, 2026, 2027]
STANDINGS_SEASONS = list(range(2014, 2027))
CURRENT_SEASON = max(GAME_SEASONS)

PAUSE = 4  # seconds between requests - stay well under the site's rate limit
HEADERS = {"User-Agent": "Mozilla/5.0 (personal sports analytics project)"}


def fetch_table(url, table_id, must_contain):
    """Download a page and return one HTML table as a DataFrame."""
    resp = requests.get(url, headers=HEADERS, timeout=30)
    if resp.status_code == 429:
        raise SystemExit("Basketball-Reference says 'too many requests'. Wait an hour, then re-run.")
    resp.raise_for_status()

    # Some tables are hidden inside HTML comments; un-hide them so pandas can see them
    html = resp.text.replace("<!--", "").replace("-->", "")

    try:
        df = pd.read_html(StringIO(html), attrs={"id": table_id})[0]
    except ValueError:
        # Fallback: first table that contains a column we know should be there
        df = pd.read_html(StringIO(html), match=must_contain)[0]

    # Flatten two-row headers (e.g. "Adjusted" over "NRtg") down to the bottom row
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(-1)
    return df


def download(url, table_id, must_contain, out_path, refresh=False):
    if out_path.exists() and not refresh:
        print(f"  {out_path.name} already exists, skipping")
        return
    df = fetch_table(url, table_id, must_contain)
    df.to_csv(out_path, index=False)
    print(f"  saved {out_path.name} ({len(df)} rows)")
    time.sleep(PAUSE)


def main():
    force = "--force" in sys.argv
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("Rockets schedules:")
    for year in GAME_SEASONS:
        download(
            url=f"{BASE}/teams/HOU/{year}_games.html",
            table_id="games",                 # regular season table (playoffs is separate)
            must_contain="Attend",
            out_path=RAW_DIR / f"hou_{year}.csv",
            refresh=force or year == CURRENT_SEASON,
        )

    print("\nLeague team ratings (for opponent strength):")
    for year in STANDINGS_SEASONS:
        download(
            url=f"{BASE}/leagues/NBA_{year}_ratings.html",
            table_id="ratings",
            must_contain="NRtg",
            out_path=RAW_DIR / f"standings_{year}.csv",
            refresh=force,
        )

    print("\nDone. Next:  python src/clean.py   then   python src/load_db.py")


if __name__ == "__main__":
    main()