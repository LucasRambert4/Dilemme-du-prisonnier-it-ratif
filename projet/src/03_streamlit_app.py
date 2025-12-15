import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

st.set_page_config(page_title="Dilemme itératif — Analyse", layout="wide")
st.title("Analyse du comportement de coopération / défection")

BASE_DIR = Path(__file__).resolve().parent.parent
ENRICHED_PATH = BASE_DIR / "data" / "processed" / "tournament_enriched.parquet"
LEADERBOARD_PATH = BASE_DIR / "data" / "processed" / "leaderboard.parquet"

# ---------------- Sidebar (partie 1 : outils & lexique) ----------------
with st.sidebar:
    if st.button("🔄 Recharger les données"):
        st.cache_data.clear()
        st.experimental_rerun()
    st.markdown("### Légende / Lexique")
    st.markdown(
        "- **C** = PARTAGER (coopérer)\n"
        "- **D** = GARDER (défection)\n"
        "- **Payoff** = points gagnés par interaction\n"
        "- **Taux de coopération roulant** = moyenne des C sur une fenêtre (20)\n"
        "- **Pardon** = P(coopérer | l'adversaire a gardé au coup précédent)"
    )
    annot_on = st.checkbox("Afficher les valeurs sur les heatmaps", value=True)

@st.cache_data
def load_parquet(path_str: str, stamp: float):
    return pd.read_parquet(path_str)

missing = [p for p in (ENRICHED_PATH, LEADERBOARD_PATH) if not p.exists()]
if missing:
    st.error(
        "Fichiers manquants :\n- " + "\n- ".join(str(m) for m in missing) +
        "\n\nExécute d'abord :\n"
        "  python src/01_generate.py --config config.yaml --outdir data/raw\n"
        "  python src/02_transform.py"
    )
    st.stop()

df = load_parquet(str(ENRICHED_PATH), ENRICHED_PATH.stat().st_mtime)
leader = load_parquet(str(LEADERBOARD_PATH), LEADERBOARD_PATH.stat().st_mtime)

# --------- Helpers: descriptions courtes par joueur/stratégie ----------
BASE_DESC = {
    "always_cooperate": "Coopère toujours (C). Très exploitable.",
    "always_defect": "Défèque toujours (D). Exploite les coopératifs.",
    "tit_for_tat": "Commence C, puis copie le dernier coup adverse.",
    "grim_trigger": "C jusqu’à la 1ère trahison, puis D pour toujours.",
    "random": "Joue C ou D au hasard (~50/50).",
    "pavlov": "Win-Stay/Lose-Shift : répète après CC/DD, sinon D.",
}
LLM_DESC_FALLBACK = "Agent LLM (profil) : décide en LN selon son caractère."

def player_type(name: str) -> str:
    return "LLM" if str(name).startswith("llm_") else "Codé"

def brief_for_player(name: str) -> str:
    s = str(name)
    if s in BASE_DESC:
        return BASE_DESC[s]
    if s.startswith("llm_"):
        # Déduire un profil simple du suffixe
        prof = s.replace("llm_", "")
        if prof == "empathique":
            return "LLM empathique : favorise la confiance, pardonne parfois."
        if prof == "calculateur":
            return "LLM calculateur : optimise le gain, coopère si rentable."
        if prof == "rancunier":
            return "LLM rancunier : punit durablement après défection."
        return LLM_DESC_FALLBACK
    # Autre stratégie codée non répertoriée
    return "Stratégie codée."

def render_strategy_cards(players_list):
    # Construit une petite liste à puces lisible
    lines = []
    for p in sorted(map(str, players_list)):
        lines.append(f"- **{p}** (*{player_type(p)}*) — {brief_for_player(p)}")
    return "\n".join(lines) if lines else "_Aucun joueur détecté._"

# ---------------- Sidebar (partie 2 : fiches joueurs détectés) ----------------
players_all = sorted(set(df["player_a"]).union(set(df["player_b"])))
with st.sidebar:
    st.markdown("### Fiches stratégie (résumé)")
    st.caption("Résumé automatique des joueurs présents dans ce dataset.")
    st.markdown(render_strategy_cards(players_all))

# ================= Leaderboard FR =================
st.subheader("Tableau de classement (scores cumulés)")
with st.expander("Que signifient ces colonnes ?", expanded=True):
    st.markdown(
        """
- **Stratégie / Agent** : nom du joueur (ex. `tit_for_tat`, `llm_empathique`).
- **Type** : *Codé* (stratégie programmée) ou *LLM* (agent IA via Ollama).
- **Tours** : nombre total d’interactions jouées (toutes oppositions confondues).
- **Taux de coopération (%)** : part des coups **C** (PARTAGER) sur l’ensemble des interactions.
- **Gain moyen / interaction** : payoff moyen obtenu par interaction.
- **Score cumulé final** : somme des payoffs sur toutes les interactions.
- **Rang** : position après tri (par défaut sur le score cumulé).
        """
    )

leader_fr = leader.copy()
leader_fr["Stratégie / Agent"] = leader_fr["player"].astype(str)
leader_fr["Type"] = np.where(leader_fr["player"].str.startswith("llm_"), "LLM", "Codé")
leader_fr["Tours"] = leader_fr["rounds"].astype(int)
leader_fr["Taux de coopération (%)"] = (leader_fr["coop_rate"] * 100).round(1)
leader_fr["Gain moyen / interaction"] = leader_fr["mean_payoff"].round(3)
leader_fr["Score cumulé final"] = leader_fr["final_score"].round(0).astype(int)

filtre_type = st.radio("Filtrer par type", ["Tous", "Codé", "LLM"], horizontal=True)
if filtre_type != "Tous":
    leader_fr = leader_fr[leader_fr["Type"] == filtre_type]

crit_map = {
    "Score cumulé final (desc.)": ("final_score", False),
    "Gain moyen / interaction (desc.)": ("mean_payoff", False),
    "Taux de coopération (%) (desc.)": ("coop_rate", False),
    "Tours (desc.)": ("rounds", False),
    "Alphabétique (A→Z)": ("player", True),
}
crit_label = st.selectbox("Trier par…", list(crit_map.keys()), index=0)
col_sort, asc = crit_map[crit_label]
leader_fr = leader_fr.sort_values(col_sort, ascending=asc).reset_index(drop=True)
leader_fr["Rang"] = np.arange(1, len(leader_fr) + 1)

cols_aff = [
    "Rang",
    "Stratégie / Agent",
    "Type",
    "Tours",
    "Taux de coopération (%)",
    "Gain moyen / interaction",
    "Score cumulé final",
]
st.dataframe(leader_fr[cols_aff], width="stretch")

if not leader_fr.empty:
    top = leader_fr.iloc[0]
    st.metric("Vainqueur actuel", f"{top['Stratégie / Agent']} ({top['Type']})", f"Score {top['Score cumulé final']}")

llm_players = [p for p in players_all if p.startswith("llm_")]
st.caption(f"Agents LLM détectés dans ce dataset : {len(llm_players)}")
if llm_players:
    st.success("LLM détectés : " + ", ".join(llm_players))
else:
    st.warning("Aucun LLM détecté. Regénère avec --include-llm et vérifie llm_profiles dans config.yaml.")

csv_bytes = leader_fr[cols_aff].to_csv(index=False).encode("utf-8")
st.download_button("📥 Télécharger le leaderboard (CSV)", data=csv_bytes,
                   file_name="leaderboard_fr.csv", mime="text/csv")

# ============ Petits graphiques par joueur ============
st.subheader("Évolution du taux de coopération (moyenne par round, par rôle)")

players = sorted(set(df["player_a"]).union(set(df["player_b"])))
default_candidates = [p for p in ["tit_for_tat", "pavlov", "grim_trigger", "always_defect"] if p in players]
default_choice = default_candidates if default_candidates else players[:4]
choice = st.multiselect("Joueurs à comparer", players, default=default_choice)
max_cards = st.slider("Nombre max de graphiques", 1, 8, min(4, max(1, len(choice))))
show_band = st.checkbox("Afficher une bande (10–90e percentiles)", value=False)

if choice:
    with st.expander("Comment lire ?", expanded=False):
        st.markdown(
            "- Un mini-graphique **par joueur**.\n"
            "- **Ligne pleine** = joueur en **A** ; **pointillés** = joueur en **B**.\n"
            "- Valeurs = moyenne du taux de coopération roulant au round *t* sur tous ses matchs."
        )
    sel = choice[:max_cards]
    if len(choice) > max_cards:
        st.caption(f"Affichage limité aux {max_cards} premiers sélectionnés.")

    def agg_by_round(sub_df: pd.DataFrame, value_col: str):
        g = sub_df.groupby("round")[value_col]
        mean = g.mean()
        if show_band:
            q = g.quantile([0.10, 0.90]).unstack()
            return mean, q[0.10], q[0.90]
        return mean, None, None

    cols = st.columns(2)
    for idx, p in enumerate(sel):
        with cols[idx % 2]:
            fig, ax = plt.subplots(figsize=(5, 3))

            # Titre = nom du joueur + type (Codé/LLM)
            name_label = f"{p} — {'LLM' if str(p).startswith('llm_') else 'Codé'}"
            ax.set_title(name_label, fontsize=11, loc="left")

            # Rôle A
            subA = df[df["player_a"] == p]
            if not subA.empty:
                meanA, lowA, highA = agg_by_round(subA, "roll_coop_a")
                ax.plot(meanA.index, meanA.values, label="(A)", linewidth=2, marker="o", markersize=3)
                if show_band and lowA is not None:
                    ax.fill_between(lowA.index, lowA.values, highA.values, alpha=0.15)

            # Rôle B
            subB = df[df["player_b"] == p]
            if not subB.empty:
                meanB, lowB, highB = agg_by_round(subB, "roll_coop_b")
                ax.plot(meanB.index, meanB.values, linestyle="--", label="(B)", linewidth=2, marker="o", markersize=3)
                if show_band and lowB is not None:
                    ax.fill_between(lowB.index, lowB.values, highB.values, alpha=0.15)

            ax.set_ylim(-0.05, 1.05)
            ax.margins(y=0.05)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_xlabel("Round")
            ax.set_ylabel("Taux de coopération (moyen)")
            ax.grid(alpha=0.2)
            ax.legend(title="Rôle", fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)

# ============ Heatmap globale des actions ============
st.subheader("Matrice d'actions observées (fréquences)")
with st.expander("Comment lire cette heatmap ?", expanded=True):
    st.markdown(
        "- Chaque case = proportion d'interactions sur tout le dataset.\n"
        "- **C/C** coopération mutuelle ; **D/D** défection mutuelle ; **C/D** A coopère B défèque ; **D/C** inverse."
    )
crosstab = pd.crosstab(df["action_a"], df["action_b"], normalize=True).reindex(index=["C","D"], columns=["C","D"])
fig2, ax2 = plt.subplots()
sns.heatmap(crosstab, annot=annot_on, fmt=".2f", ax=ax2, vmin=0, vmax=1,
            cbar_kws={"label": "Proportion des interactions (0–1)"})
ax2.set_xlabel("Action B"); ax2.set_ylabel("Action A")
st.pyplot(fig2)

# ============ Qui bat qui ? ============
st.subheader("Qui bat qui ? (pairwise)")
pair_means = (df.groupby(["player_a","player_b"])
              .agg(payoff_a_mean=("payoff_a","mean"), payoff_b_mean=("payoff_b","mean"))
              .reset_index())
mat_payoff = pair_means.pivot(index="player_a", columns="player_b", values="payoff_a_mean")
pair_means["advantage"] = pair_means["payoff_a_mean"] - pair_means["payoff_b_mean"]
mat_adv = pair_means.pivot(index="player_a", columns="player_b", values="advantage")

tab1, tab2 = st.tabs(["Payoff moyen (ligne → colonne)", "Avantage net (ligne - colonne)"])
with tab1:
    with st.expander("Comment lire ?", expanded=True):
        st.markdown("- Valeur = payoff moyen **ligne** contre **colonne**. Diagonale vide.")
    fig_p, ax_p = plt.subplots()
    sns.heatmap(mat_payoff, annot=annot_on, fmt=".2f", ax=ax_p,
                cbar_kws={"label": "Payoff moyen par interaction (ligne vs colonne)"})
    ax_p.set_xlabel("Adversaire (colonne)"); ax_p.set_ylabel("Joueur (ligne)")
    st.pyplot(fig_p)

with tab2:
    with st.expander("Comment lire ?", expanded=True):
        st.markdown("- Valeur = (**ligne − colonne**) ; >0 la ligne domine, <0 la colonne domine.")
    fig_a, ax_a = plt.subplots()
    sns.heatmap(mat_adv, annot=annot_on, fmt=".2f", ax=ax_a, center=0,
                cbar_kws={"label": "Avantage net par interaction (ligne - colonne)"})
    ax_a.set_xlabel("Adversaire (colonne)"); ax_a.set_ylabel("Joueur (ligne)")
    st.pyplot(fig_a)
