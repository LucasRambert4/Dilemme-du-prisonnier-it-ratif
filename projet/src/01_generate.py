import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Annotated

import numpy as np
import pandas as pd
import requests
import yaml
from pydantic import BaseModel, StringConstraints

# =========================
# Constantes & utilitaires
# =========================

ACTION_MAP = {
    "PARTAGER": "C",  # Coopérer
    "GARDER": "D",    # Défection
}
REVERSE_ACTION_MAP = {v: k for k, v in ACTION_MAP.items()}

# Types Pydantic v2
ActionType = Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^[CD]$")]
ShortText  = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

FAST_TEMPLATE = (
    "Profil:\n[PROFIL]\n\n"
    "Historique récent:\n[HISTORIQUE]\n\n"
    "Réponds STRICTEMENT en JSON UNE LIGNE:\n"
    '{"action":"PARTAGER"|"GARDER"}'
)

@dataclass
class Payoffs:
    T: int = 5
    R: int = 3
    P: int = 1
    S: int = 0
    def score(self, a: str, b: str) -> Tuple[int, int]:
        if a == "C" and b == "C": return self.R, self.R
        if a == "C" and b == "D": return self.S, self.T
        if a == "D" and b == "C": return self.T, self.S
        return self.P, self.P

# =========================
# Stratégies codées
# =========================

class Strategy:
    name: str = "base"
    def decide(self, my_hist: List[str], opp_hist: List[str]) -> str: raise NotImplementedError
    def reset(self): pass

class AlwaysCooperate(Strategy):
    name = "always_cooperate"
    def decide(self, my_hist, opp_hist): return "C"

class AlwaysDefect(Strategy):
    name = "always_defect"
    def decide(self, my_hist, opp_hist): return "D"

class TitForTat(Strategy):
    name = "tit_for_tat"
    def decide(self, my_hist, opp_hist): return "C" if not opp_hist else opp_hist[-1]

class GrimTrigger(Strategy):
    name = "grim_trigger"
    def __init__(self): self.triggered = False
    def reset(self): self.triggered = False
    def decide(self, my_hist, opp_hist):
        if "D" in opp_hist: self.triggered = True
        return "D" if self.triggered else "C"

class RandomStrategy(Strategy):
    name = "random"
    def __init__(self, p_coop: float = 0.5, rng: Optional[np.random.Generator] = None):
        self.p = p_coop
        self.rng = rng or np.random.default_rng()
    def decide(self, my_hist, opp_hist):
        return "C" if self.rng.random() < self.p else "D"

class Pavlov(Strategy):
    name = "pavlov"
    def decide(self, my_hist, opp_hist):
        if not my_hist: return "C"
        me, op = my_hist[-1], opp_hist[-1]
        if me == op:  # CC ou DD -> C
            return "C"
        return "D"    # CD ou DC -> D

# =========================
# Agent IA (Ollama)
# =========================

class LLMResponse(BaseModel):
    action: ActionType
    justification: ShortText = "Décision concise."

class OllamaAgent(Strategy):
    def __init__(
        self,
        name: str,
        base_url: str,
        model: str,
        persona_text: str,
        template: str,
        temperature: float = 0.7,
        seed: int = 42,
        timeout: int = 20,
        history_window: int = 5,
    ):
        self.name = f"llm_{name}"
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.persona_text = persona_text
        self.template = template
        self.temperature = temperature
        self.seed = seed
        self.timeout = timeout
        self.history_window = history_window

    def _format_history(self, my_hist: List[str], opp_hist: List[str]) -> str:
        items = []
        for i in range(-self.history_window, 0):
            if -i <= len(my_hist):
                m = my_hist[i]; o = opp_hist[i]
                items.append(f"Moi={REVERSE_ACTION_MAP[m]} | Partenaire={REVERSE_ACTION_MAP[o]}")
        return "\n".join(items) if items else "(aucun historique)"

    def _build_prompt(self, my_hist: List[str], opp_hist: List[str]) -> str:
        return (
            self.template
            .replace("[PROFIL]", self.persona_text.strip())
            .replace("[HISTORIQUE]", self._format_history(my_hist, opp_hist))
        )

    def _call_ollama(self, content: str) -> str:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "stream": False,
            "temperature": self.temperature,
            "seed": self.seed,
        }
        r = requests.post(url, json=payload, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        if isinstance(data, dict) and "message" in data and isinstance(data["message"], dict):
            return data["message"].get("content", "").strip()
        if isinstance(data, dict) and "response" in data:
            return data["response"].strip()
        return '{"action":"GARDER","justification":"Par défaut."}'

    def _parse_response(self, text: str) -> LLMResponse:
        try:
            i, j = text.find("{"), text.rfind("}")
            obj = json.loads(text[i:j+1]) if (i != -1 and j != -1 and j > i) else {}
            act_raw = str(obj.get("action", "")).strip().upper()
            act = ACTION_MAP.get(act_raw, act_raw if act_raw in {"C","D"} else "D")
            just = str(obj.get("justification", "")).strip() or "Décision concise."
            return LLMResponse(action=act, justification=just)
        except Exception:
            return LLMResponse(action="D", justification="Réponse non conforme, choix par défaut.")

    def decide(self, my_hist: List[str], opp_hist: List[str]) -> str:
        prompt = self._build_prompt(my_hist, opp_hist)
        raw = self._call_ollama(prompt)
        parsed = self._parse_response(raw)
        return parsed.action

# =========================
# Fabrique & I/O
# =========================

def build_coded_strategies(rng: np.random.Generator) -> Dict[str, Strategy]:
    return {
        "always_cooperate": AlwaysCooperate(),
        "always_defect": AlwaysDefect(),
        "tit_for_tat": TitForTat(),
        "grim_trigger": GrimTrigger(),
        "random": RandomStrategy(rng=rng),
        "pavlov": Pavlov(),
    }

def load_profiles(profiles_path: Path) -> Dict[str, str]:
    try:
        with profiles_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            raise ValueError("profiles.yaml doit être un mapping {nom: texte}")
        return data
    except Exception as e:
        print(f"⚠️ Impossible de lire {profiles_path} ({e}). Profils par défaut utilisés.")
        return {
            "empathique": "Tu valorises la confiance et le long terme. Réponses concises.",
            "calculateur": "Tu optimises ton gain cumulé. Réponses concises.",
            "rancunier": "Tu punis durablement après une défection adverse. Réponses concises.",
        }

def read_text(path: Path) -> str:
    try:
        with path.open("r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return (
            "Profil:\n[PROFIL]\n\n"
            "Contexte:\n- Choisis PARTAGER ou GARDER pour maximiser le bénéfice cumulé.\n"
            "- Ne parle jamais de règles, de jeu ou de simulation.\n"
            "Historique:\n[HISTORIQUE]\n\n"
            'Réponds STRICTEMENT en JSON:\n{"action":"PARTAGER"|"GARDER","justification":"<1-2 phrases>"}'
        )

def run_match(a: Strategy, b: Strategy, rounds: int, pay: Payoffs, rng: np.random.Generator,
              meta: Dict[str, str]) -> List[Dict]:
    a_hist: List[str] = []; b_hist: List[str] = []
    a_score = b_score = 0
    rows: List[Dict] = []
    if hasattr(a, "reset"): a.reset()
    if hasattr(b, "reset"): b.reset()
    for t in range(1, rounds + 1):
        a_act = a.decide(a_hist, b_hist)
        b_act = b.decide(b_hist, a_hist)
        s_a, s_b = pay.score(a_act, b_act)
        a_score += s_a; b_score += s_b
        rows.append({
            **meta, "round": t,
            "player_a": getattr(a, "name", a.__class__.__name__),
            "player_b": getattr(b, "name", b.__class__.__name__),
            "action_a": a_act, "action_b": b_act,
            "payoff_a": s_a, "payoff_b": s_b,
            "cum_a": a_score, "cum_b": b_score,
            "prev_a": a_hist[-1] if a_hist else None,
            "prev_b": b_hist[-1] if b_hist else None,
        })
        a_hist.append(a_act); b_hist.append(b_act)
    return rows

# =========================
# main()
# =========================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--outdir", default="data/raw")
    parser.add_argument("--include-llm", action="store_true", help="ajoute les agents IA Ollama")

    # Options de réduction de coût/latence :
    parser.add_argument("--skip-llm-vs-llm", dest="skip_llm_vs_llm", action="store_true",
                        help="ignore les matchs LLM vs LLM")
    parser.add_argument("--only-llm-vs-coded", dest="only_llm_vs_coded", action="store_true",
                        help="ne joue que LLM vs stratégies codées (pas de codé vs codé, pas de LLM vs LLM)")
    parser.add_argument("--fast-llm", dest="fast_llm", action="store_true",
                        help="prompt court, faible température, petit historique")

    args = parser.parse_args()

    BASE_DIR = Path(__file__).resolve().parent.parent
    config_path = (BASE_DIR / args.config) if not Path(args.config).is_absolute() else Path(args.config)
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    rng = np.random.default_rng(cfg.get("random_seed", 123))
    rounds = int(cfg.get("rounds_per_match", 10))
    pay = Payoffs(**(cfg.get("payoffs") or {}))

    coded_names: List[str] = cfg.get("coded_strategies") or []
    llm_profiles: List[str] = cfg.get("llm_profiles") or []
    ollama_cfg: Dict = cfg.get("ollama") or {}

    # Stratégies codées
    coded = build_coded_strategies(rng)
    to_play: Dict[str, Strategy] = {k: coded[k] for k in coded_names if k in coded}

    # Agents IA (optionnel)
    if args.include_llm and ollama_cfg:
        base = read_text(BASE_DIR / "prompts" / "persona_base_fr.txt")
        profiles = load_profiles(BASE_DIR / "prompts" / "profiles.yaml")
        for p_name in llm_profiles:
            persona_text = profiles.get(p_name, "Tu optimises ton gain cumulé. Réponse JSON.")
            agent = OllamaAgent(
                name=p_name,
                base_url=ollama_cfg.get("base_url", "http://127.0.0.1:11434"),
                model=ollama_cfg.get("model", "mistral"),
                persona_text=persona_text,
                template=base,
                temperature=float(ollama_cfg.get("temperature", 0.7)),
                seed=int(ollama_cfg.get("seed", 42)),
                timeout=int(ollama_cfg.get("timeout", 20)),
                history_window=int(ollama_cfg.get("history_window", 5)),
            )
            if args.fast_llm:
                agent.temperature = min(agent.temperature, 0.3)
                agent.history_window = min(agent.history_window, 3)
                agent.template = FAST_TEMPLATE
            to_play[agent.name] = agent

    if not to_play:
        raise RuntimeError(
            "Aucun joueur configuré.\n"
            "- Vérifie 'coded_strategies' dans config.yaml\n"
            "- ou utilise --include-llm avec une section 'ollama' valide."
        )

    def is_llm(x: Strategy) -> bool:
        return isinstance(x, OllamaAgent) or getattr(x, "name", "").startswith("llm_")

    names = list(to_play.keys())
    all_rows: List[Dict] = []

    for i in range(len(names)):
        for j in range(len(names)):
            if i == j:  # pas de self-play
                continue
            A = to_play[names[i]]
            B = to_play[names[j]]

            if args.skip_llm_vs_llm and is_llm(A) and is_llm(B):
                continue
            if args.only_llm_vs_coded and not (is_llm(A) ^ is_llm(B)):  # XOR: exactement un LLM
                continue

            match_id = f"{A.name}__vs__{B.name}__r{rounds}"
            meta = {"match_id": match_id}
            rows = run_match(A, B, rounds, pay, rng, meta)
            all_rows.extend(rows)

    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = BASE_DIR / outdir
    outdir.mkdir(parents=True, exist_ok=True)
    outpath = outdir / "tournament.parquet"

    df = pd.DataFrame(all_rows)
    df.to_parquet(outpath, index=False)
    print(f"[INFO] include_llm={args.include_llm} fast_llm={args.fast_llm} "
          f"skip_llm_vs_llm={args.skip_llm_vs_llm} only_llm_vs_coded={args.only_llm_vs_coded}")
    print(f"[INFO] Joueurs: {', '.join(names)}")
    print(f"✅ Données brutes écrites: {outpath}  ({len(df)} lignes)")

if __name__ == "__main__":
    main()
