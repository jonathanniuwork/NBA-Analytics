import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
import warnings
warnings.filterwarnings("ignore")

DB_PATH = "nba_analytics.db"
plt.style.use("seaborn-v0_8-darkgrid")
COLORS = ["#1d428a", "#c8102e", "#007a33", "#f58426", '#5d2d8c']

def load_data():
    conn = sqlite3.connect(DB_PATH)
    season_stats = pd.read_sql("""
        SELECT s.*, p.full_name
        FROM season_stats s
        JOIN players p ON s.player_id = p.player_id
        WHERE s.games_played >=20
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

def descriptive_stats(season_stats):
    print("\n" + "="*60)
    print("1. DESCRIPTIVE STATISTICS")
    print("="*60)
    
    season_2324 = season_stats[season_stats["season"] == "2023-24"]

    #summary stats for key metrics
    metrics = ["points", "rebounds", "assists", "fg_pct", "plus_minus"]
    print("\nLeague-wide per-game averages (2023-24):")
    print(season_2324[metrics].describe().round(2).to_string())

    #--- Plot 1: Scoring Distribution ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Scoring and Efficiency Distributions (2023-24)", fontsize=14, fontweight="bold")

    axes[0].hist(season_2324["points"], bins=30, color=COLORS[0], edgecolor="white", alpha=0.85)
    axes[0].set_title("Points Per Game Distribution")
    axes[0].set_xlabel("PPG")
    axes[0].set_ylabel("Number of Players")
    axes[0].axvline(season_2324["points"].mean(), color="red", linestyle="--", label=f'Mean: {season_2324["points"].mean():.1f}')
    axes[0].legend()

    axes[1].hist(season_2324["fg_pct"].dropna(), bins=30, color=COLORS[1], edgecolor="white", alpha=0.85)
    axes[1].set_title("Field Goal % Distribution")
    axes[1].set_xlabel("FG%")
    axes[1].axvline(season_2324["fg_pct"].mean(), color="navy", linestyle="--", label=f'Mean: {season_2324["fg_pct"].mean():.3f}')
    axes[1].legend()

    axes[2].hist(season_2324["plus_minus"].dropna(), bins=30, color=COLORS[2], edgecolor="white", alpha=0.85)
    axes[2].set_title("+/- Distribution")
    axes[2].set_xlabel("+/- Per Game")
    axes[2].axvline(0, color="black", linestyle="--", linewidth=1)

    plt.tight_layout()
    plt.savefig("plot1_distributions.png", dpi=150)
    plt.show()
    print("Plot 1 saved as 'plot1_distributions.png'")

    # --- Plot 2: Top 15 Scorers Bar Chart ---
    top15 = season_2324.nlargest(15, "points")[["full_name", "points", "team"]]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(top15["full_name"], top15["points"], color=COLORS[0], alpha=0.85)
    ax.set_xlabel("Points Per Game")
    ax.set_title("Top 15 Scorers - 2023-24 Season", fontsize=13, fontweight="bold")
    ax.invert_yaxis()
    for bar, val in zip(bars, top15["points"]):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2, f"{val:.1f}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig("plot2_top_scorers.png", dpi=150)
    plt.show()
    print("Plot 2 saved as 'plot2_top_scorers.png'")

def hypothesis_testing(game_logs):
    print("\n" + "="*60)
    print("2. HYPOTHESIS TESTING - HOME VS AWAY PERFORMANCE")
    print("="*60)
    home = game_logs[game_logs["is_home"] == True]["points"].dropna()
    away = game_logs[game_logs["is_home"] == False]["points"].dropna()

    print(f"\n Home Games - Mean: {home.mean():.2f}, Std: {home.std():.2f}, N: {len(home)}")
    print(f" Away Games - Mean: {away.mean():.2f}, Std: {away.std():.2f}, N: {len(away)}")

    t_stat, p_value = stats.ttest_ind(home, away)
    print(f"\nT-test for Home vs Away Scoring:")
    print(f"T-statistic: {t_stat:.4f}, P-value: {p_value:.4f}")
    if p_value < 0.05:
        print("Result: Statistically significant difference in scoring between home and away games.")
    else:
        print("Result: No statistically significant difference in scoring between home and away games.")

    #Effect size (Cohen's d)
    pooled_std = np.sqrt((home.std()**2 + away.std()**2) / 2)
    cohens_d = (home.mean() - away.mean()) / pooled_std
    print(f"Cohen's d: {cohens_d:.4f} ({'small' if abs(cohens_d) < 0.5 else 'medium' if abs(cohens_d) < 0.8 else 'large'} effect)")

    #Also test: win rate home vs away
    home_wins = game_logs[game_logs["is_home"] == True]["win"].mean()
    away_wins = game_logs[game_logs["is_home"] == False]["win"].mean()
    print(f"\nHome Win Rate: {home_wins:.1%}")
    print(f"Away Win Rate: {away_wins:.1%}")

    # --- Plot 3: Home vs Away Violin Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Home vs Away Performance", fontsize=13, fontweight="bold")

    plot_df = game_logs[["points", "is_home"]].copy()
    plot_df["Location"] = plot_df["is_home"].map({True: "Home", False: "Away"})

    sns.violinplot(data=plot_df, x="Location", y="points", palette={"Home": COLORS[0], "Away": COLORS[1]}, ax=axes[0])
    axes[0].set_title("Scoring Distribution: Home vs Away")
    axes[0].set_ylabel("Points Per Game")

    win_df = pd.DataFrame({"Location": ["Home", "Away"], "Win Rate": [home_wins, away_wins]})
    axes[1].bar(win_df["Location"], win_df["Win Rate"], color=[COLORS[0], COLORS[1]], alpha=0.85)
    axes[1].set_title("Win Rate: Home vs Away")
    axes[1].set_ylabel("Win Rate")
    axes[1].set_ylim(0, 1)
    for i, val in enumerate(win_df["Win Rate"]):
        axes[1].text(i, val + 0.01, f"{val:.1%}", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig("plot3_home_vs_away.png", dpi=150)
    plt.show()
    print("Plot 3 saved as 'plot3_home_vs_away.png'")

def correlation_analysis(game_logs):
    print("\n" + "="*60)
    print("3. CORRELATION ANALYSIS - Which Stats Predict Wins?")
    print("="*60)

    metrics = ["points", "rebounds", "assists", "steals", "blocks", "fg_pct", "plus_minus"]
    corr_df = game_logs[metrics + ["win"]].dropna()

    correlations = corr_df[metrics].corrwith(corr_df["win"]).sort_values(ascending=False)
    print("\nCorrelation of Metrics with Winning (Pearson r):")
    for stat, r in correlations.items():
        bar = "█" * int(abs(r) * 30)
        direction = "+" if r > 0 else "-"
        print(f"{stat:<12}{direction}{bar} r = {r:.3f}")

    #Full correlation matrix
    corr_matrix = corr_df[metrics + ["win"]].corr()

    #--- Plot 4: Correlation Heatmap ---
    fig, axes = plt.subplots(1,2,figsize = (15,6))
    fig.suptitle("Correlation Analysis", fontsize=13, fontweight="bold")

    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0], linewidths=0.5)
    axes[0].set_title(" Full Correlation Matrix")

    colors = [COLORS[0] if r > 0 else COLORS[1] for r in correlations]
    axes[1].barh(correlations.index, correlations.values, color=colors, alpha=0.85)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title("Correlation with Winning")
    axes[1].set_xlabel("Pearson r")

    plt.tight_layout()
    plt.savefig("plot4_correlation_analysis.png", dpi=150)
    plt.show()
    print("Plot 4 saved as 'plot4_correlation_analysis.png'")

    # --- Logistic Regression: Predicting Wins From Stats---
    print("\nLogistic Regression: Predicting Game Outcome")
    X = corr_df[["points", "rebounds", "assists", "fg_pct", "plus_minus"]]
    X = sm.add_constant(X)
    y = corr_df["win"]

    model = sm.Logit(y, X).fit(disp=0)
    print(model.summary2().tables[1].round(4))

def trend_analysis(season_stats):
    print("\n" + "="*60)
    print("4. SEASON TREND ANALYSIS - How Has the League Changed?"),
    print("="*60)

    league_avg = season_stats.groupby("season")[["points", "fg3_pct", "assists", "plus_minus"]].mean().round(3)
    print("\nLeague-wide Averages by Season:")
    print(league_avg.to_string())

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("NBA League Trends Across Seasons", fontsize=13, fontweight="bold")

    seasons = league_avg.index.tolist()
    metrics = [("points", "Avg Points Per Game"), ("fg3_pct", "Avg 3PT%"), ("assists", "Avg Assists Per Game"), ("plus_minus", "Avg +/-")]

    for ax, (col, label) in zip(axes.flat, metrics):
        ax.plot(seasons, league_avg[col], marker="o", linewidth=2.5, color=COLORS[0], markersize=8)
        ax.set_title(label)
        ax.set_ylabel(label)
        for x, y in zip(seasons, league_avg[col]):
            ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    
    plt.tight_layout()
    plt.savefig("plot5_trends.png", dpi=150)
    plt.show()
    print("Plot 5 saved as 'plot5_trends.png'")

if __name__ == "__main__":
    print("NBA Analytics - Data Analysis and Visualization")
    season_stats, game_logs = load_data()
    print(f"Loaded {len(season_stats)} season stats rows and {len(game_logs)} game log rows.")
    descriptive_stats(season_stats)
    hypothesis_testing(game_logs)
    correlation_analysis(game_logs)
    trend_analysis(season_stats)

    print("5 charts saved as PNG files in the current directory.")
