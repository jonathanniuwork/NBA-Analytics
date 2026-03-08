"""
NBA Analytics Project - Phase 3
================================
Machine Learning Modeling

Covers:
  1. K-Means Clustering    - group players by play style archetype
  2. MVP Prediction        - XGBoost model to predict MVP candidates
  3. Feature Importance    - which stats matter most for MVP?
  4. Visualizations        - PCA cluster plot, MVP probability bar chart

Install dependencies:
    pip install scikit-learn xgboost matplotlib seaborn pandas
"""

import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings("ignore")

DB_PATH = "nba_analytics.db"
plt.style.use("seaborn-v0_8-darkgrid")
COLORS = ["#1d428a", "#c8102e", "#007a33", "#f58426", "#5d2d8c", "#00538C"]

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────

def load_data():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("""
        SELECT s.*, p.full_name
        FROM season_stats s
        JOIN players p ON s.player_id = p.player_id
        WHERE s.games_played >= 20
          AND s.minutes >= 15
    """, conn)
    conn.close()
    return df


# ─────────────────────────────────────────────
# 1. K-MEANS CLUSTERING — Player Archetypes
# ─────────────────────────────────────────────

CLUSTER_FEATURES = ["points", "rebounds", "assists", "steals", "blocks", "fg_pct", "fg3_pct", "turnovers"]

ARCHETYPE_NAMES = {
    # These will be assigned after inspecting cluster centers
    # We'll auto-label based on dominant stats
}

def label_archetype(row):
    """Auto-label a cluster centroid based on its dominant stats."""
    p, r, a, s, b = row["points"], row["rebounds"], row["assists"], row["steals"], row["blocks"]
    if a > 5 and p > 15:
        return "🎯 Elite Playmaker"
    elif p > 18 and a < 4:
        return "💥 Volume Scorer"
    elif r > 7 and b > 1:
        return "🏰 Rim Protector"
    elif s > 1.2 and p < 12:
        return "🛡️ Defensive Specialist"
    elif p < 10 and r < 5:
        return "🔧 Role Player"
    else:
        return "⚖️ Two-Way Contributor"

def kmeans_clustering(df):
    print("\n" + "="*60)
    print("1. K-MEANS CLUSTERING — Player Archetypes")
    print("="*60)

    # Use all seasons for clustering (more data = better defined clusters)
    season_df = df.copy()
    X = season_df[CLUSTER_FEATURES].dropna()
    valid_idx = X.index
    season_df = season_df.loc[valid_idx]

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Find optimal K using elbow method
    inertias = []
    K_range = range(2, 10)
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)

    # Fit final model with K=6
    K = 6
    kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
    season_df = season_df.copy()
    season_df["cluster"] = kmeans.fit_predict(X_scaled)

    # Label archetypes from cluster centers
    centers_df = pd.DataFrame(
        scaler.inverse_transform(kmeans.cluster_centers_),
        columns=CLUSTER_FEATURES
    )
    cluster_labels = {i: label_archetype(centers_df.iloc[i]) for i in range(K)}
    season_df["archetype"] = season_df["cluster"].map(cluster_labels)

    # Print cluster summary
    print("\n  Player archetypes identified:")
    summary = season_df.groupby("archetype")[CLUSTER_FEATURES].mean().round(2)
    print(summary.to_string())

    print("\n  Sample players per archetype:")
    for archetype, group in season_df.groupby("archetype"):
        top = group.nlargest(4, "points")["full_name"].tolist()
        print(f"    {archetype}: {', '.join(top)}")

    # --- Plot 1: Elbow curve ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("K-Means Clustering Analysis", fontsize=14, fontweight="bold")

    axes[0].plot(K_range, inertias, marker="o", linewidth=2.5, color=COLORS[0], markersize=8)
    axes[0].axvline(x=K, color="red", linestyle="--", alpha=0.7, label=f"Chosen K={K}")
    axes[0].set_title("Elbow Method — Optimal Number of Clusters")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Inertia")
    axes[0].legend()

    # --- Plot 2: PCA scatter plot of clusters ---
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    season_df["pca1"] = X_pca[:, 0]
    season_df["pca2"] = X_pca[:, 1]

    archetypes = season_df["archetype"].unique()
    for i, arch in enumerate(archetypes):
        mask = season_df["archetype"] == arch
        axes[1].scatter(
            season_df.loc[mask, "pca1"],
            season_df.loc[mask, "pca2"],
            label=arch, alpha=0.7, s=60, color=COLORS[i % len(COLORS)]
        )

    # Annotate a few star players
    stars = ["LeBron James", "Nikola Jokić", "Luka Dončić", "Giannis Antetokounmpo", "Stephen Curry"]
    for _, row in season_df[season_df["full_name"].isin(stars)].iterrows():
        axes[1].annotate(row["full_name"].split()[-1],
                         (row["pca1"], row["pca2"]),
                         fontsize=7.5, fontweight="bold",
                         xytext=(4, 4), textcoords="offset points")

    axes[1].set_title(f"Player Archetypes — PCA Visualization (2023-24)")
    axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
    axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
    axes[1].legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.savefig("plot6_clustering.png", dpi=150)
    plt.show()
    print("\n  → Saved: plot6_clustering.png")

    return season_df


# ─────────────────────────────────────────────
# 2. MVP PREDICTION — XGBoost Classifier
# ─────────────────────────────────────────────

# Historical MVP winners + top-3 finishers (player_id)
# Broader labels = more balanced model
MVP_WINNERS = {
    "2021-22": [203999, 203507, 2544],    # Jokic (MVP), Giannis, LeBron
    "2022-23": [203999, 1629029, 203507], # Jokic (MVP), Luka, Giannis
    "2023-24": [203954, 203999, 1629029], # Embiid (MVP), Jokic, Luka
}

MVP_FEATURES = ["points", "rebounds", "assists", "steals", "blocks",
                "fg_pct", "fg3_pct", "ft_pct", "plus_minus", "games_played", "minutes"]

def build_mvp_labels(df):
    """Add MVP label column to dataframe."""
    df = df.copy()
    df["is_mvp"] = 0
    for season, ids in MVP_WINNERS.items():
        mask = (df["season"] == season) & (df["player_id"].isin(ids))
        df.loc[mask, "is_mvp"] = 1
    return df

def mvp_prediction(df):
    print("\n" + "="*60)
    print("2. MVP PREDICTION — XGBoost Model")
    print("="*60)

    df = build_mvp_labels(df)
    model_df = df[MVP_FEATURES + ["is_mvp", "full_name", "season", "player_id"]].dropna()

    # Train on past seasons only, predict on 2023-24 (proper time-based split)
    train_df = model_df[model_df["season"] != "2023-24"]
    X_train = train_df[MVP_FEATURES]
    y_train = train_df["is_mvp"]

    print(f"\n  Training set: {len(X_train)} player-seasons, {int(y_train.sum())} MVP labels")

    # Scale using training data only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # XGBoost with class balancing
    model = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=(len(y_train) - y_train.sum()) / y_train.sum(),
        random_state=42,
        eval_metric="logloss",
        verbosity=0
    )
    model.fit(X_train_scaled, y_train)

    # Training AUC (CV not reliable with only 2 MVP labels in training set)
    from sklearn.metrics import roc_auc_score
    train_preds = model.predict_proba(X_train_scaled)[:, 1]
    train_auc = roc_auc_score(y_train, train_preds)
    print(f"\n  Training AUC: {train_auc:.3f}  (trained on 2021-22 & 2022-23, predicting 2023-24)")

    # Predict probabilities on all 2023-24 players (unseen data)
    season_2324 = df[df["season"] == "2023-24"][MVP_FEATURES + ["full_name", "player_id"]].dropna()
    X_2324 = scaler.transform(season_2324[MVP_FEATURES])  # scaler fit on training data only
    season_2324 = season_2324.copy()
    season_2324["mvp_probability"] = model.predict_proba(X_2324)[:, 1]

    top_candidates = season_2324.nlargest(10, "mvp_probability")[["full_name", "mvp_probability"]]
    print("\n  Top 10 MVP Candidates (2023-24) by model probability:")
    for _, row in top_candidates.iterrows():
        bar = "█" * int(row["mvp_probability"] * 40)
        print(f"    {row['full_name']:<28} {bar}  {row['mvp_probability']:.3f}")

    # Feature importance
    importances = pd.Series(model.feature_importances_, index=MVP_FEATURES).sort_values(ascending=False)
    print("\n  Feature Importance (what the model values most):")
    for feat, imp in importances.items():
        bar = "█" * int(imp * 60)
        print(f"    {feat:<15} {bar}  {imp:.3f}")

    # --- Plot 3: MVP Probability Bar Chart ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("MVP Prediction Model — XGBoost", fontsize=14, fontweight="bold")

    top15 = season_2324.nlargest(15, "mvp_probability")
    bar_colors = [COLORS[1] if row["player_id"] in MVP_WINNERS.get("2023-24", [])
                  else COLORS[0] for _, row in top15.iterrows()]

    bars = axes[0].barh(top15["full_name"], top15["mvp_probability"],
                        color=bar_colors, alpha=0.85)
    axes[0].set_title("MVP Probability — 2023-24 Season")
    axes[0].set_xlabel("Predicted MVP Probability")
    axes[0].invert_yaxis()
    for bar, val in zip(bars, top15["mvp_probability"]):
        axes[0].text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                     f"{val:.3f}", va="center", fontsize=8)

    actual_patch = mpatches.Patch(color=COLORS[1], label="Actual MVP Winner")
    predicted_patch = mpatches.Patch(color=COLORS[0], label="Predicted Candidate")
    axes[0].legend(handles=[actual_patch, predicted_patch], fontsize=9)

    # --- Plot 4: Feature Importance ---
    axes[1].barh(importances.index, importances.values, color=COLORS[2], alpha=0.85)
    axes[1].set_title("Feature Importance — What Drives MVP Prediction?")
    axes[1].set_xlabel("Importance Score")
    axes[1].invert_yaxis()
    for i, val in enumerate(importances.values):
        axes[1].text(val + 0.002, i, f"{val:.3f}", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig("plot7_mvp_prediction.png", dpi=150)
    plt.show()
    print("\n  → Saved: plot7_mvp_prediction.png")

    return model, season_2324


# ─────────────────────────────────────────────
# 3. BONUS — Player Similarity Finder
# ─────────────────────────────────────────────

def find_similar_players(df, player_name, n=5):
    """Find the N most statistically similar players to a given player."""
    season_df = df[df["season"] == "2023-24"][CLUSTER_FEATURES + ["full_name"]].dropna()

    if player_name not in season_df["full_name"].values:
        print(f"\n  ⚠️  '{player_name}' not found in 2023-24 data.")
        return

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(season_df[CLUSTER_FEATURES])
    scaled_df = pd.DataFrame(X_scaled, columns=CLUSTER_FEATURES, index=season_df.index)
    scaled_df["full_name"] = season_df["full_name"].values

    target = scaled_df[scaled_df["full_name"] == player_name][CLUSTER_FEATURES].values[0]
    scaled_df["distance"] = scaled_df[CLUSTER_FEATURES].apply(
        lambda row: np.linalg.norm(row.values - target), axis=1
    )

    similar = scaled_df[scaled_df["full_name"] != player_name].nsmallest(n, "distance")
    print(f"\n  Players most similar to {player_name} (2023-24):")
    for _, row in similar.iterrows():
        print(f"    {row['full_name']:<25} (distance: {row['distance']:.3f})")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("🏀 NBA Analytics — Phase 3: Machine Learning Models")

    df = load_data()
    print(f"  Loaded {len(df)} player-season rows.")

    # 1. Clustering
    clustered_df = kmeans_clustering(df)

    # 2. MVP Prediction
    model, predictions = mvp_prediction(df)

    # 3. Bonus: Player Similarity
    find_similar_players(df, "LeBron James")
    find_similar_players(df, "Nikola Jokić")

    print("\n✅ Phase 3 Complete!")
    print("   2 model outputs and 2 charts saved.")
    print("   Next up: Phase 4 — Power BI Dashboard!")