-- schema.sql - relational schema for the Rockets attendance project
-- Rebuilt from scratch every time src/load_db.py runs.

DROP VIEW  IF EXISTS model_features;
DROP TABLE IF EXISTS games;
DROP TABLE IF EXISTS team_seasons;
DROP TABLE IF EXISTS teams;

-- One row per NBA franchise
CREATE TABLE teams (
    team_id  INTEGER PRIMARY KEY,
    name     TEXT NOT NULL UNIQUE
);

-- One row per team per season (season = year it ENDS, e.g. 2025 = 2024-25)
CREATE TABLE team_seasons (
    team_id  INTEGER NOT NULL REFERENCES teams(team_id),
    season   INTEGER NOT NULL,
    wins     INTEGER NOT NULL,
    losses   INTEGER NOT NULL,
    win_pct  REAL    NOT NULL,
    PRIMARY KEY (team_id, season)
);

-- One row per Rockets HOME game
CREATE TABLE games (
    game_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    season           INTEGER NOT NULL,
    game_num         INTEGER NOT NULL,
    date             TEXT    NOT NULL,
    start_hour       REAL,
    opponent_id      INTEGER NOT NULL REFERENCES teams(team_id),
    result           TEXT,
    rockets_pts      INTEGER,
    opp_pts          INTEGER,
    attendance       INTEGER,          -- NULL for games not played yet
    fill_rate        REAL,
    wins_before      INTEGER,
    games_before     INTEGER,
    win_pct_before   REAL,
    last10_win_pct   REAL,
    days_rest        REAL,
    is_back_to_back  INTEGER,
    weekday          TEXT,
    is_weekend       INTEGER,
    month            INTEGER,
    is_future        INTEGER,
    UNIQUE (season, game_num)
);

-- Model-ready view: each game joined to the opponent's PRIOR-season strength.
-- Opponents are split into thirds (Top / Middle / Bottom) by last season's win %,
-- so the model only uses information available before the season started.
CREATE VIEW model_features AS
WITH prev AS (
    SELECT
        ts.team_id,
        ts.season + 1 AS next_season,
        ts.win_pct    AS opp_prev_win_pct,
        NTILE(3) OVER (PARTITION BY ts.season ORDER BY ts.win_pct DESC) AS tier_num
    FROM team_seasons ts
)
SELECT
    g.*,
    t.name AS opponent,
    p.opp_prev_win_pct,
    CASE p.tier_num WHEN 1 THEN 'Top' WHEN 2 THEN 'Middle' WHEN 3 THEN 'Bottom' END AS opp_tier
FROM games g
JOIN teams t      ON t.team_id = g.opponent_id
LEFT JOIN prev p  ON p.team_id = g.opponent_id AND p.next_season = g.season;