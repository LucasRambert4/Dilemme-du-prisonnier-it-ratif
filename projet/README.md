# Dilemme du prisonnier itératif — ETL + Ollama

## Objectif
Simulation multi-agents (stratégies codées + IA via Ollama) pour générer un dataset original et analyser la coopération/défection.

## Installation (Windows/PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

## Génération
python src/01_generate.py --config config.yaml --outdir data/raw
# ou avec agents IA (Ollama doit tourner et le modèle être dispo)
# python src/01_generate.py --config config.yaml --outdir data/raw --include-llm

## Transformation
python src/02_transform.py

## Analyse
streamlit run src/03_streamlit_app.py

## Détails
- Payoffs: T=5, R=3, P=1, S=0 | rounds=200
- Stratégies: AlwaysC, AlwaysD, Tit-for-Tat, Grim, Random, Pavlov
- IA (si activé): profils `empathique`, `calculateur`, `rancunier` (Ollama: mistral)
- Sorties clés:
  - data/raw/tournament.parquet
  - data/processed/tournament_enriched.parquet
  - data/processed/leaderboard.parquet

## Résultats (résumé)
- [Exemple] Tit-for-Tat et Pavlov dominent contre profils rancuniers…
- [Exemple] L’IA empathique coopère davantage mais se fait exploiter par AlwaysD…
