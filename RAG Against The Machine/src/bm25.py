"""Index BM25 maison avec index inversé."""
import heapq
import math
from collections import Counter
from typing import Dict, List, Tuple


class BM25Index:
    """Index BM25 sur des documents déjà tokenisés."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        """Initialise les paramètres BM25 et un index vide."""
        self.k1 = k1
        self.b = b
        self.postings: Dict[str, List[Tuple[int, int]]] = {}
        self.doc_len: List[int] = []
        self.avgdl = 0.0
        self.idf: Dict[str, float] = {}

    def add(self, tokens: List[str]) -> int:
        """Ajoute un document et retourne son identifiant."""
        doc_id = len(self.doc_len)
        self.doc_len.append(len(tokens))
        for term, tf in Counter(tokens).items():
            self.postings.setdefault(term, []).append((doc_id, tf))
        return doc_id

    def finalize(self) -> None:
        """Calcule avgdl et les idf (après le dernier add)."""
        n = len(self.doc_len)
        self.avgdl = sum(self.doc_len) / n if n else 0.0
        self.idf = {
            term: math.log(1 + (n - len(post) + 0.5) / (len(post) + 0.5))
            for term, post in self.postings.items()
        }

    def search(self, tokens: List[str], k: int) -> List[Tuple[int, float]]:
        """Retourne les k meilleurs (doc_id, score), meilleur d'abord."""
        if k <= 0 or not self.doc_len:
            return []
        avgdl = self.avgdl or 1.0
        scores: Dict[int, float] = {}
        for term in set(tokens):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_id, tf in self.postings[term]:
                norm = 1 - self.b + self.b * self.doc_len[doc_id] / avgdl
                gain = idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
                scores[doc_id] = scores.get(doc_id, 0.0) + gain
        return heapq.nlargest(k, scores.items(), key=lambda x: x[1])
