import sqlite3
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings("ignore")

DB_PATH = "nba_analytics.db"

def load_data():
    conn = sqlite3.connect(DB_PATH)
    season_stats = pd.read_sql("""
        SELECT s.*, p.full_name
        FROM season_stats s
        JOIN players p ON s.player_id = p.player_id
        WHERE s.games_played >= 20 AND s.minutes >= 15
    """, conn)
    game_logs = pd.read_sql("""
        SELECT g.*, p.full_name
        FROM game_logs g
        JOIN players p ON g.player_id = p.player_id
    """, conn)
    conn.close()
    game_logs["is_home"] = ~game_logs["matchup"].str.contains("@")
    game_logs["win"] = (game_logs["outcome"] == "W").astype(int)
    return season_stats, game_logs


# CSV 1 — Full season stats (League Overview)

def export_season_stats(season_stats):
    df = season_stats[[
        "full_name", "season", "team", "games_played", "minutes",
        "points", "rebounds", "assists", "steals", "blocks",
        "fg_pct", "fg3_pct", "ft_pct", "turnovers", "plus_minus"
    ]].copy()

    # Add efficiency rating (simple PER-like score)
    df["efficiency"] = (
        df["points"] + df["rebounds"] + df["assists"] +
        df["steals"] + df["blocks"] - df["turnovers"]
    ).round(2)

    df.to_csv("powerbi_season_stats.csv", index=False)
    print(f"✅ powerbi_season_stats.csv  ({len(df)} rows)")


# CSV 2 — Top scorers per season

def export_top_scorers(season_stats):
    top = (season_stats
           .sort_values("points", ascending=False)
           .groupby("season")
           .head(20)
           [["full_name", "season", "team", "points", "assists",
             "rebounds", "fg_pct", "fg3_pct", "plus_minus"]]
           .copy())
    top.to_csv("powerbi_top_scorers.csv", index=False)
    print(f"✅ powerbi_top_scorers.csv   ({len(top)} rows)")


# CSV 3 — Player clusters / archetypes

CLUSTER_FEATURES = ["points", "rebounds", "assists", "steals", "blocks", "fg_pct", "fg3_pct", "turnovers"]

def label_archetype(row):
    p, r, a, s, b = row["points"], row["rebounds"], row["assists"], row["steals"], row["blocks"]
    if a > 5 and p > 15:
        return "Elite Playmaker"
    elif p > 18 and a < 4:
        return "Volume Scorer"
    elif r > 7 and b > 1:
        return "Rim Protector"
    elif s > 1.2 and p < 12:
        return "Defensive Specialist"
    elif p < 10 and r < 5:
        return "Role Player"
    else:
        return "Two-Way Contributor"

def export_clusters(season_stats):
    df = season_stats.copy()
    X = df[CLUSTER_FEATURES].dropna()
    valid_idx = X.index
    df = df.loc[valid_idx]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=6, random_state=42, n_init=10)
    df = df.copy()
    df["cluster"] = kmeans.fit_predict(X_scaled)

    centers_df = pd.DataFrame(
        scaler.inverse_transform(kmeans.cluster_centers_),
        columns=CLUSTER_FEATURES
    )
    cluster_labels = {i: label_archetype(centers_df.iloc[i]) for i in range(6)}
    df["archetype"] = df["cluster"].map(cluster_labels)

    # PCA for 2D coordinates (Power BI scatter plot)
    pca = PCA(n_components=2)
    coords = pca.fit_transform(X_scaled)
    df["pca_x"] = coords[:, 0].round(4)
    df["pca_y"] = coords[:, 1].round(4)

    export_cols = ["full_name", "season", "team", "archetype",
                   "pca_x", "pca_y"] + CLUSTER_FEATURES
    df[export_cols].to_csv("powerbi_clusters.csv", index=False)
    print(f"✅ powerbi_clusters.csv      ({len(df)} rows)")


# CSV 4 — MVP predictions

MVP_FEATURES = ["points", "rebounds", "assists", "steals", "blocks",
                "fg_pct", "fg3_pct", "ft_pct", "plus_minus", "games_played", "minutes"]

MVP_WINNERS = {
    "2021-22": [203999, 203507, 2544],
    "2022-23": [203999, 1629029, 203507],
    "2023-24": [203954, 203999, 1629029],
}

def export_mvp(season_stats):
    df = season_stats.copy()
    df["is_mvp"] = 0
    for season, ids in MVP_WINNERS.items():
        mask = (df["season"] == season) & (df["player_id"].isin(ids))
        df.loc[mask, "is_mvp"] = 1

    model_df = df[MVP_FEATURES + ["is_mvp", "full_name", "season", "player_id"]].dropna()
    train_df = model_df[model_df["season"] != "2023-24"]
    X_train = train_df[MVP_FEATURES]
    y_train = train_df["is_mvp"]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=(len(y_train) - y_train.sum()) / y_train.sum(),
        random_state=42, eval_metric="logloss", verbosity=0
    )
    model.fit(X_train_scaled, y_train)

    season_2324 = df[df["season"] == "2023-24"][MVP_FEATURES + ["full_name", "player_id", "team"]].dropna()
    X_2324 = scaler.transform(season_2324[MVP_FEATURES])
    season_2324 = season_2324.copy()
    season_2324["mvp_probability"] = model.predict_proba(X_2324)[:, 1].round(4)
    season_2324["mvp_probability_pct"] = (season_2324["mvp_probability"] * 100).round(2)
    season_2324["actual_mvp"] = season_2324["player_id"].isin(MVP_WINNERS["2023-24"]).map({True: "Yes", False: "No"})
    season_2324["rank"] = season_2324["mvp_probability"].rank(ascending=False).astype(int)

    season_2324.sort_values("mvp_probability", ascending=False).to_csv(
        "powerbi_mvp_predictions.csv", index=False)
    print(f"✅ powerbi_mvp_predictions.csv ({len(season_2324)} rows)")


# CSV 5 — Home vs Away game logs

def export_home_away(game_logs):
    df = game_logs[[
        "full_name", "season", "game_date", "matchup",
        "is_home", "outcome", "win", "minutes",
        "points", "rebounds", "assists", "steals", "blocks",
        "fg_pct", "plus_minus"
    ]].copy()
    df["location"] = df["is_home"].map({True: "Home", False: "Away"})
    df.to_csv("powerbi_home_away.csv", index=False)
    print(f"✅ powerbi_home_away.csv     ({len(df)} rows)")


# CSV 6 — League trends by season

def export_trends(season_stats):
    trends = season_stats.groupby("season").agg(
        avg_points=("points", "mean"),
        avg_rebounds=("rebounds", "mean"),
        avg_assists=("assists", "mean"),
        avg_fg_pct=("fg_pct", "mean"),
        avg_fg3_pct=("fg3_pct", "mean"),
        avg_ft_pct=("ft_pct", "mean"),
        avg_plus_minus=("plus_minus", "mean"),
        avg_turnovers=("turnovers", "mean"),
        total_players=("full_name", "count")
    ).round(3).reset_index()
    trends.to_csv("powerbi_league_trends.csv", index=False)
    print(f"✅ powerbi_league_trends.csv ({len(trends)} rows)")



if __name__ == "__main__":
    print("🏀 NBA Analytics — Phase 4: Exporting Data for Power BI\n")

    season_stats, game_logs = load_data()
    print(f"  Loaded {len(season_stats)} season rows, {len(game_logs)} game log rows\n")

    export_season_stats(season_stats)
    export_top_scorers(season_stats)
    export_clusters(season_stats)
    export_mvp(season_stats)
    export_home_away(game_logs)
    export_trends(season_stats)

    print("\n✅ All 6 CSV files exported!")