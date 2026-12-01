"""Tokenisation adaptée au code : identifiants entiers + sous-mots."""
import re
from typing import List

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_PARTS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
_STOP = frozenset({
    "the", "a", "an", "is", "are", "of", "to", "in", "for", "and", "or",
    "what", "which", "how", "does", "do", "that", "this", "with", "by",
})


def tokenize(text: str) -> List[str]:
    """Retourne l'identifiant en minuscules puis ses sous-mots."""
    tokens: List[str] = []
    for word in _WORD.findall(text):
        low = word.lower()
        parts = [p.lower() for p in _PARTS.findall(word)]
        if low not in _STOP:
            tokens.append(low)
        if len(parts) > 1:
            tokens.extend(p for p in parts if p not in _STOP)
    return tokens
