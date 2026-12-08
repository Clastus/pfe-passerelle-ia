# ⚡ Passerelle Entreprise d'Optimisation & Sécurisation de Prompts IA (AI FinOps & RGPD Gateway)

Passerelle intermédiaire intelligente placée entre les collaborateurs d'une entreprise et les API de modèles de langage (LLM), conçue pour **réduire les coûts opérationnels (FinOps)**, **accélérer les temps de réponse** et **garantir la confidentialité des données sensibles (conformité RGPD)**.

---

## 🏗️ Architecture & Pipeline de Traitement

```text
[Utilisateur (Streamlit)]
        │
        ▼ (1. Prompt brut avec données sensibles)
[Bouclier PII / RGPD (anonymizer.py)] ──► Masquage local ([PERSONNE_1], [EMAIL_1], [IBAN_1]...)
        │
        ▼ (2. Prompt anonymisé)
[Cache Sémantique (Embeddings + Cosinus)] ──► Hit (>= 90%) : Réponse immédiate ($0.00 / 0 token)
        │ (Miss)
        ▼
[Agent Optimiseur (Gemini 3.5 Flash-Lite)] ──► Compression + Évaluation de complexité
        │
        ▼ (3. Validation humaine : Accepter / Modifier / Refuser)
[Routeur FinOps & Fallback 503] ──► Low: Flash-Lite | Medium: Flash | High: Gemini-4-Hydrogen
        │
        ▼ (4. Désanonymisation locale)
[Réponse finale restaurée + Tableau de bord des métriques]