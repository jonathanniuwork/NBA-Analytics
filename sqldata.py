import pandas as pd
import sqlite3
import time
from nba_api.stats.endpoints import (
    LeagueDashTeamStats,
    leaguedashplayerstats,
    playergamelog,
    commonallplayers)
from nba_api.stats.static import players
import inspect

DB_PATH = "nba_analytics.db"
def create_database():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Create Teams table
    # cursor.execute('''
    #     CREATE TABLE IF NOT EXISTS Teams (
    #         team_id INTEGER PRIMARY KEY,
    #         team_name TEXT
    #     )
    # ''')
    
    # Create Players table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS players (
            player_id INTEGER PRIMARY KEY,
            full_name TEXT NOT NULL,
            is_active INTEGER
        )
    ''')
    #team_id INTEGER,
    #FOREIGN KEY (team_id) REFERENCES Teams(team_id)
    
    # Create PlayerStats table
    # cursor.execute('''
    #     CREATE TABLE IF NOT EXISTS PlayerStats (
    #         stat_id INTEGER PRIMARY KEY AUTOINCREMENT,
    #         player_id INTEGER,
    #         season TEXT,
    #         points REAL,
    #         rebounds REAL,
    #         assists REAL,
    #         FOREIGN KEY (player_id) REFERENCES Players(player_id)
    #     )
    # ''')

    #Season Stats Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS season_stats(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            player_id INTEGER,
            season TEXT,
            team TEXT,
            position TEXT,
            games_played INTEGER,
            minutes REAL,
            points REAL,
            rebounds REAL,
            assists REAL,
            steals REAL,
            blocks REAL,
            fg_pct REAL,
            fg3_pct REAL,
            ft_pct REAL,
            turnovers REAL,
            plus_minus REAL,
            FOREIGN KEY (player_id) REFERENCES players(player_id) )
    """)
    
    #Game Logs Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS game_logs(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            player_id INTEGER,
            season TEXT,
            game_date TEXT,
            matchup TEXT,
            outcome TEXT,
            minutes REAL,
            points INTEGER,
            rebounds INTEGER,
            assists INTEGER,
            steals INTEGER,
            blocks INTEGER,
            fg_pct REAL,
            plus_minus INTEGER,
            FOREIGN KEY (player_id) REFERENCES players(player_id) )
            """)
    conn.commit()
    conn.close()

def load_players():
    """Load all active NBA players into the data table"""
    conn= sqlite3.connect(DB_PATH)

    all_players = players.get_active_players()
    df = pd.DataFrame(all_players)[["id", "full_name", "is_active"]]
    df.columns = ["player_id", "full_name", "is_active"]
    df["is_active"] = df["is_active"].astype(int)
    df.to_sql("players", conn, if_exists="replace", index=False)
    conn.close()
    return df

SEASONS = ["2021-22", "2022-23", "2023-24"]
def load_season_stats():
    """Fetches season stats for all seasons and stores them in the database."""
    conn = sqlite3.connect(DB_PATH)
    all_data = []
    for season in SEASONS:
        print(f"Fetching season stats: {season}...")
        try:
            stats=leaguedashplayerstats.LeagueDashPlayerStats(
                season=season,
                per_mode_detailed="PerGame")
            timeout=30
            df = stats.get_data_frames()[0]

            df_clean = pd.DataFrame({
                "player_id": df["PLAYER_ID"],
                "season": season,
                "team": df["TEAM_ABBREVIATION"],
                "position": None,
                "games_played": df["GP"],
                "minutes": df["MIN"],
                "points": df["PTS"],
                "rebounds": df["REB"],
                "assists": df["AST"],
                "steals": df["STL"],
                "blocks": df["BLK"],
                "fg_pct": df["FG_PCT"],
                "fg3_pct": df["FG3_PCT"],
                "ft_pct": df["FT_PCT"],
                "turnovers": df["TOV"],
                "plus_minus": df["PLUS_MINUS"]
            })
            all_data.append(df_clean)
            time.sleep(1)  # To respect API rate limits
        except Exception as e:
            print(f"Error fetching season stats for {season}: {e}")
    if all_data:
        final_df = pd.concat(all_data, ignore_index=True)
        final_df.to_sql("season_stats", conn, if_exists="replace", index=False)
    conn.close()
            
TOP_PLAYER_IDS = [
    2544, 
    203999,
    1629029,
    201935,
    203507,
    203954,]

def load_game_logs(season="2023-24"):
    """Pull game-by-game logs for a selection of star players"""
    conn = sqlite3.connect(DB_PATH)
    all_logs = []
    for pid in TOP_PLAYER_IDS:
        print(f"Fetching game logs for player ID {pid} in season {season}...")
        try:
            logs = playergamelog.PlayerGameLog(
                player_id=pid, 
                season=season)
            df = logs.get_data_frames()[0]
            df_clean = pd.DataFrame({
                "player_id": pid,
                "season": season,
                "game_date": df["GAME_DATE"],
                "matchup": df["MATCHUP"],
                "outcome": df["WL"],
                "minutes": pd.to_numeric(df["MIN"], errors="coerce"),
                "points": df["PTS"],
                "rebounds": df["REB"],
                "assists": df["AST"],
                "steals": df["STL"],
                "blocks": df["BLK"],
                "fg_pct": df["FG_PCT"],
                "plus_minus": df["PLUS_MINUS"]
            })
            all_logs.append(df_clean)
            time.sleep(1)  # To respect API rate limits
        except Exception as e:
            print(f"Error fetching game logs for player ID {pid}: {e}")
    if all_logs:
        final_logs_df = pd.concat(all_logs, ignore_index=True)
        final_logs_df.to_sql("game_logs", conn, if_exists="replace", index=False)
    conn.close()

def run_sample_queries():
    """Run a few example queries to confirm everything is working"""
    conn = sqlite3.connect(DB_PATH)
    print("\n--- Top 10 Scorers in 2023-24 ---")
    q1 = """
        SELECT p.full_name, s.team, s.points, s.assists, s.rebounds
        FROM season_stats s
        JOIN players p ON s.player_id = p.player_id
        WHERE s.season = '2023-24'
        ORDER BY s.points DESC
        LIMIT 10
    """
    print(pd.read_sql(q1, conn).to_string(index=False))

    print("\n --- Most Improved Scorers (2021-22 to 2023-24) ---")
    q2 = """
        SELECT p.full_name,
               a.points AS pts_2122,
               b.points AS pts_2324,
               ROUND(b.points - a.points, 2) AS improvement
        FROM season_stats a
        JOIN season_stats b ON a.player_id = b.player_id
        JOIN players p ON a.player_id = p.player_id
        WHERE a.season = '2021-22' AND b.season = '2023-24' 
        AND a.games_played >=20 AND b.games_played >=20
        ORDER BY improvement DESC
        LIMIT 10"""
    print(pd.read_sql(q2, conn).to_string(index=False))
    print("\n --- Rolling 10-Game Scoring Average (LeBron James) ---")
    q3 = """
        SELECT game_date, matchup, outcome, points,
               AVG(points) OVER (
               ORDER BY game_date 
               ROWS BETWEEN 9 PRECEDING AND CURRENT ROW
               ) AS rolling_10_avg
               FROM game_logs
               WHERE player_id = 2544
               ORDER BY game_date DESC
               LIMIT 15"""
    print(pd.read_sql(q3, conn).to_string(index=False))
    conn.close()

if __name__ == "__main__":
    print("Setting up NBA analytics database...")
    create_database()
    print("\nLoading player data...")
    load_players()
    print("\nLoading season stats...")
    load_season_stats()
    print("\nLoading game logs for top players...")
    load_game_logs()
    print("\nRunning sample queries...")
    run_sample_queries()

#sig = inspect.signature(leaguedashplayerstats.LeagueDashPlayerStats.__init__)
#print(list(sig.parameters.keys()))