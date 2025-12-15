import os
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW = BASE_DIR / "data" / "raw" / "tournament.parquet"
OUTDIR = BASE_DIR / "data" / "processed"

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["coop_a"] = (df["action_a"] == "C").astype(int)
    df["coop_b"] = (df["action_b"] == "C").astype(int)

    df["prevprev_a"] = df.groupby("match_id")["action_a"].shift(2)
    df["prevprev_b"] = df.groupby("match_id")["action_b"].shift(2)

    df["opp_def_last_a"] = (df.groupby("match_id")["action_b"].shift(1) == "D").astype(float)
    df["me_coop_a"] = (df["action_a"] == "C").astype(float)
    df["opp_def_last_b"] = (df.groupby("match_id")["action_a"].shift(1) == "D").astype(float)
    df["me_coop_b"] = (df["action_b"] == "C").astype(float)

    df["roll_coop_a"] = (
        df.groupby(["match_id"])["coop_a"]
        .rolling(20, min_periods=1).mean()
        .reset_index(level=0, drop=True)
    )
    df["roll_coop_b"] = (
        df.groupby(["match_id"])["coop_b"]
        .rolling(20, min_periods=1).mean()
        .reset_index(level=0, drop=True)
    )
    return df

def aggregate_metrics(df: pd.DataFrame) -> pd.DataFrame:
    agg_a = (
        df.groupby("player_a")
        .agg(rounds=("round", "count"),
             coop_rate=("coop_a", "mean"),
             mean_payoff=("payoff_a", "mean"),
             final_score=("cum_a", "max"))
        .reset_index().rename(columns={"player_a": "player"})
    )
    agg_b = (
        df.groupby("player_b")
        .agg(rounds=("round", "count"),
             coop_rate=("coop_b", "mean"),
             mean_payoff=("payoff_b", "mean"),
             final_score=("cum_b", "max"))
        .reset_index().rename(columns={"player_b": "player"})
    )
    agg = pd.concat([agg_a, agg_b], ignore_index=True)
    agg = (agg.groupby("player")
           .agg(rounds=("rounds", "sum"),
                coop_rate=("coop_rate", "mean"),
                mean_payoff=("mean_payoff", "mean"),
                final_score=("final_score", "sum"))
           .reset_index()
           .sort_values("final_score", ascending=False))
    return agg

def main():
    if not RAW.exists():
        raise FileNotFoundError(
            f"Fichier brut introuvable : {RAW}\n"
            "Exécute d'abord : python src/01_generate.py --config config.yaml --outdir data/raw"
        )
    df = pd.read_parquet(RAW)
    df = add_features(df)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    enriched = OUTDIR / "tournament_enriched.parquet"
    df.to_parquet(enriched, index=False)

    leaderboard = aggregate_metrics(df)
    leaderboard_path = OUTDIR / "leaderboard.parquet"
    leaderboard.to_parquet(leaderboard_path, index=False)

    print(f"✅ Enrichi → {enriched}  ({len(df)} lignes)")
    print(f"✅ Leaderboard → {leaderboard_path}")

if __name__ == "__main__":
    main()
