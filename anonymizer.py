import re

# Motifs de détection PII (RGPD / Entreprise)
PII_PATTERNS = [
    ("IBAN", r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
    ("EMAIL", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ("TEL", r"\b(?:\+33|0)[1-9](?:[\s.-]?\d{2}){4}\b"),
    ("IP", r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    ("SECRET", r"\b(?:sk-[A-Za-z0-9]{20,}|AIzaSy[A-Za-z0-9_-]{33}|AQ\.[A-Za-z0-9_-]{20,})\b"),
    # Détection simple des civilités suivies d'un nom propre (ex: M. Jean Dupont, Mme Sophie Martin)
    ("PERSONNE", r"\b(?:M\.|Mr\.|Mme|Mlle|Monsieur|Madame)\s+[A-ZÀ-Ÿ][a-zà-ÿ]+(?:\s+[A-ZÀ-Ÿ][a-zà-ÿ]+)?\b"),
]


def anonymize_text(text: str) -> tuple[str, dict[str, str], list[str]]:
    """
    Remplace les données sensibles par des jetons [TYPE_N].
    Retourne : (texte_anonymisé, table_de_correspondance, liste_des_types_masqués)
    """
    mapping: dict[str, str] = {}
    detected_types: list[str] = []
    anonymized = text

    for label, pattern in PII_PATTERNS:
        matches = list(re.finditer(pattern, anonymized))
        # Parcours inversé pour ne pas décaler les index lors du remplacement
        counter = len([k for k in mapping if k.startswith(f"[{label}_")])
        found_values = {}

        for match in matches:
            val = match.group(0)
            if val not in found_values:
                counter += 1
                token = f"[{label}_{counter}]"
                found_values[val] = token
                mapping[token] = val
                detected_types.append(f"{label} ({token})")

        for val, token in found_values.items():
            anonymized = anonymized.replace(val, token)

    return anonymized, mapping, detected_types


def deanonymize_text(text: str, mapping: dict[str, str]) -> str:
    """Réinjecte localement les vraies valeurs à la place des jetons [TYPE_N]."""
    restored = text
    for token, original_val in mapping.items():
        restored = restored.replace(token, original_val)
    return restored