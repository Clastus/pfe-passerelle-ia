import json
import os
import subprocess
import sys
import time
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"
HISTORY_FILE = "history.json"

# Transmet le secret Streamlit Cloud vers les variables d'environnement
# AVANT de démarrer le sous-processus FastAPI (uvicorn)
if "GEMINI_API_KEY" in st.secrets:
    os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]

st.set_page_config(
    page_title="PFE - Optimiseur de Prompts IA", page_icon="⚡", layout="wide"
)


@st.cache_resource
def start_backend():
    """Démarre automatiquement le serveur FastAPI en arrière-plan (utile pour Streamlit Cloud)."""
    try:
        requests.get(f"{API_URL}/docs", timeout=1)
    except Exception:
        env = os.environ.copy()
        if "GEMINI_API_KEY" in st.secrets:
            env["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]

        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "main:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
            ],
            env=env,
        )
        for _ in range(15):
            try:
                requests.get(f"{API_URL}/docs", timeout=1)
                break
            except Exception:
                time.sleep(0.5)


start_backend()


def load_history() -> list:
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_history(history: list) -> None:
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


if "history" not in st.session_state:
    st.session_state.history = load_history()
if "current_opt" not in st.session_state:
    st.session_state.current_opt = None
if "last_answer" not in st.session_state:
    st.session_state.last_answer = None

st.title("⚡ Passerelle Entreprise : Optimisation & Sécurisation de Prompts IA")

with st.sidebar:
    st.header("⚙️ Configuration")
    target_model = st.selectbox(
        "Stratégie de routage / Modèle",
        [
            "auto",
            "gemini-2.5-flash-lite",
            "gemini-2.5-flash",
            "gemini-2.5-pro",
        ],
        format_func=lambda x: (
            "🧠 Auto (Routage FinOps Intelligent)" if x == "auto" else x
        ),
        index=0,
    )
    st.caption(
        "En mode **Auto** : `LOW` → Flash-Lite | `MEDIUM` → Flash | `HIGH` → Gemini-2.5-Pro"
    )
    st.divider()
    st.header("📊 Métriques Globales")
    total_saved = sum(item["tokens_saved"] for item in st.session_state.history)
    total_cost = sum(
        item["total_net_cost_usd"] for item in st.session_state.history
    )
    total_pii = sum(item.get("pii_count", 0) for item in st.session_state.history)
    st.metric("Tokens économisés (cumul)", f"{total_saved} tokens")
    st.metric("Données PII protégées", f"{total_pii} éléments")
    st.metric("Coût net cumulé", f"${total_cost:.6f}")

    st.divider()
    if st.button("🗑️ Réinitialiser l'historique", use_container_width=True):
        st.session_state.history = []
        st.session_state.current_opt = None
        st.session_state.last_answer = None
        if os.path.exists(HISTORY_FILE):
            os.remove(HISTORY_FILE)
        st.rerun()

tab_chat, tab_dashboard = st.tabs(
    ["💬 Chat & Validation Avant/Après", "📈 Tableau de Bord"]
)

with tab_chat:
    raw_prompt = st.text_area(
        "Votre prompt brut :",
        height=120,
        placeholder="Ex: Bonjour, peux-tu s'il te plaît rédiger un mail de relance à M. Jean Dupont (jean.dupont@acme.fr, 06 12 34 56 78) pour la facture liée à l'IBAN FR7630006000011234567890189 ? Merci d'avance.",
    )

    if st.button("🔍 Analyser, Sécuriser et Optimiser", type="primary"):
        if not raw_prompt.strip():
            st.warning("Veuillez saisir un prompt.")
        else:
            with st.spinner("Anonymisation PII, vérification cache et optimisation..."):
                try:
                    res = requests.post(
                        f"{API_URL}/optimize",
                        json={
                            "raw_prompt": raw_prompt,
                            "target_model": target_model,
                        },
                    )
                    if res.status_code == 200:
                        opt_data = res.json()
                        st.session_state.current_opt = opt_data

                        if opt_data.get("cache_hit"):
                            st.session_state.last_answer = {
                                "answer": opt_data["cached_answer"],
                                "model_used": "CACHE SÉMANTIQUE (0 appel LLM)",
                                "routing_mode": "Cache Hit",
                                "llm_cost_usd": 0.0,
                                "optimizer_cost_usd": 0.0,
                                "total_net_cost_usd": 0.0,
                            }
                            st.session_state.history.append({
                                "action": "⚡ Cache Hit",
                                "model": "Cache Local",
                                "tokens_before": opt_data["tokens_before"],
                                "tokens_after": 0,
                                "tokens_saved": opt_data["tokens_before"],
                                "compression_pct": 100.0,
                                "pii_count": len(opt_data.get("pii_detected", [])),
                                "total_net_cost_usd": 0.0,
                            })
                            save_history(st.session_state.history)
                            st.rerun()
                        else:
                            st.session_state.last_answer = None
                    else:
                        st.error(f"Erreur API : {res.text}")
                except Exception as e:
                    st.error(
                        f"Impossible de joindre le backend FastAPI ({API_URL}) : {e}"
                    )

    if st.session_state.current_opt:
        opt = st.session_state.current_opt
        st.divider()

        pii_list = opt.get("pii_detected", [])
        if pii_list:
            st.success(
                f"🛡️ **Bouclier RGPD actif :** {len(pii_list)} donnée(s) sensible(s) masquée(s) avant envoi au cloud : `{', '.join(pii_list)}`"
            )

        if opt.get("cache_hit"):
            st.success(
                f"⚡ **CACHE SÉMANTIQUE ACTIVÉ !** Requête similaire détectée à **{round(opt['similarity_score']*100, 1)}%**. "
                f"100% des tokens économisés (`{opt['tokens_before']}` tokens) et **$0.000000** dépensé !"
            )
        else:
            st.subheader("⚖️ Comparaison Avant / Après")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Tokens Avant", opt["tokens_before"])
            m2.metric(
                "Tokens Après",
                opt["tokens_after"],
                delta=f"{-opt['tokens_saved']} tokens",
                delta_color="inverse",
            )
            m3.metric("Taux Compression", f"{opt['compression_rate_pct']}%")
            routed_label = (
                f"{opt['detected_complexity'].upper()} → {opt['recommended_model']}"
                if target_model == "auto"
                else f"{opt['detected_complexity'].upper()} (Manuel)"
            )
            m4.metric("Routage FinOps", routed_label)

            if opt["is_ambiguous"]:
                st.warning(
                    f"⚠️ **Prompt ambigu détecté :** {opt['ambiguity_reason']}"
                )

            if opt["improvements_made"]:
                st.info(
                    "✨ **Améliorations apportées :** "
                    + " • ".join(opt["improvements_made"])
                )

            col_before, col_after = st.columns(2)
            with col_before:
                st.markdown("**🔴 Prompt Original (Brut)**")
                st.text_area(
                    "Original",
                    value=opt["raw_prompt"],
                    height=160,
                    disabled=True,
                    label_visibility="collapsed",
                )

            with col_after:
                st.markdown("**🟢 Prompt Anonymisé & Optimisé (Modifiable)**")
                edited_prompt = st.text_area(
                    "Optimisé",
                    value=opt["optimized_prompt"],
                    height=160,
                    label_visibility="collapsed",
                )

            st.markdown("### Validation avant envoi au LLM :")
            b1, b2, b3 = st.columns(3)

            prompt_to_send = None
            action_chosen = None

            with b1:
                if st.button(
                    "✅ Accepter (ou version modifiée)",
                    use_container_width=True,
                    type="primary",
                ):
                    prompt_to_send = edited_prompt
                    action_chosen = (
                        "Accepté"
                        if edited_prompt == opt["optimized_prompt"]
                        else "Modifié"
                    )

            with b2:
                if st.button(
                    "↩️ Refuser (Envoyer l'original sécurisé)", use_container_width=True
                ):
                    prompt_to_send = opt["anonymized_raw_prompt"]
                    action_chosen = "Refusé (Original)"

            with b3:
                if st.button("🗑️ Annuler la requête", use_container_width=True):
                    st.session_state.current_opt = None
                    st.rerun()

            if prompt_to_send:
                with st.spinner("Exécution avec routage FinOps..."):
                    exec_res = requests.post(
                        f"{API_URL}/execute",
                        json={
                            "raw_prompt": opt["raw_prompt"],
                            "final_prompt": prompt_to_send,
                            "target_model": target_model,
                            "detected_complexity": opt["detected_complexity"],
                            "optimizer_cost_usd": opt["optimizer_cost_usd"],
                            "pii_mapping": opt.get("pii_mapping", {}),
                        },
                    )
                    if exec_res.status_code == 200:
                        ans_data = exec_res.json()
                        st.session_state.last_answer = ans_data
                        st.session_state.history.append({
                            "action": action_chosen,
                            "model": ans_data["model_used"],
                            "tokens_before": opt["tokens_before"],
                            "tokens_after": (
                                opt["tokens_after"]
                                if action_chosen != "Refusé (Original)"
                                else opt["tokens_before"]
                            ),
                            "tokens_saved": (
                                opt["tokens_saved"]
                                if action_chosen != "Refusé (Original)"
                                else 0
                            ),
                            "compression_pct": (
                                opt["compression_rate_pct"]
                                if action_chosen != "Refusé (Original)"
                                else 0.0
                            ),
                            "pii_count": len(pii_list),
                            "total_net_cost_usd": ans_data[
                                "total_net_cost_usd"
                            ],
                        })
                        save_history(st.session_state.history)
                        st.rerun()
                    else:
                        st.error(f"Erreur exécution : {exec_res.text}")

    if st.session_state.last_answer:
        ans = st.session_state.last_answer
        st.divider()
        st.subheader("🤖 Réponse du modèle (Désanonymisée localement)")
        st.markdown(ans["answer"])
        st.caption(
            f"Modèle : `{ans['model_used']}` ({ans.get('routing_mode', '')}) | Coût net total : `${ans['total_net_cost_usd']:.6f}` "
            f"(Optimiseur : `${ans['optimizer_cost_usd']:.6f}` + LLM : `${ans['llm_cost_usd']:.6f}`)"
        )

with tab_dashboard:
    st.subheader("📊 Suivi des performances, économies et sécurité")
    if not st.session_state.history:
        st.info(
            "Aucune requête exécutée pour le moment. Testez un prompt dans l'onglet Chat !"
        )
    else:
        st.dataframe(st.session_state.history, use_container_width=True)
        st.bar_chart(
            data=[
                {
                    "Requête": f"Req #{i+1}",
                    "Avant": h["tokens_before"],
                    "Après": h["tokens_after"],
                }
                for i, h in enumerate(st.session_state.history)
            ],
            x="Requête",
            y=["Avant", "Après"],
            stack=False,
        )
