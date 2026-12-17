# Passerelle Entreprise d'Optimisation & Sécurisation de Prompts IA (AI FinOps & RGPD Gateway)

Passerelle intermédiaire intelligente placée entre les collaborateurs d'une entreprise et les API de modèles de langage (LLM), conçue pour **réduire les coûts opérationnels (FinOps)**, **accélérer les temps de réponse** et **garantir la confidentialité des données sensibles (conformité RGPD)**.

---

## Démo en ligne

**[Tester l'application sur Streamlit Cloud](https://pfe-passerelle-ia.streamlit.app/)**
*(Aucune installation requise — si l'application est en veille, cliquez sur « Yes, get this app back up! » et patientez quelques secondes.)*

---

## Architecture & Pipeline de Traitement

```text
[Utilisateur (Streamlit)]
        │
        ▼ (1. Prompt brut avec données sensibles)
[Bouclier PII / RGPD (anonymizer.py)] ──► Masquage local ([PERSONNE_1], [EMAIL_1], [IBAN_1]...)
        │
        ▼ (2. Prompt anonymisé)
[Cache Sémantique (Vecteurs + Cosinus)] ──► Hit (>= 90%) : Réponse immédiate ($0.00 / 0 token)
        │ (Miss)
        ▼
[Agent Optimiseur (Gemini 3.5 Flash-Lite)] ──► Compression / Structuration + Complexité FinOps
        │
        ▼ (3. Validation humaine : Accepter / Modifier / Refuser)
[Routeur FinOps & Fallback local] ──► Low: Flash-Lite (3.5) | Medium: Flash (2.5) | High: Pro (2.5)
        │
        ▼ (4. Désanonymisation locale)
[Réponse finale restaurée + Tableau de bord des métriques]
