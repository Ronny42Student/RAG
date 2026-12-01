"""Recherche dans l'index persisté."""
import pickle
from pathlib import Path
from typing import List

from src.indexer import INDEX_NAME, ChunkRef
from src.bm25 import BM25Index
from src.models import MinimalSource
from src.tokenizer import tokenize


class Retriever:
    """Charge l'index et répond à des requêtes."""

    def __init__(self, processed_dir: str = "data/processed") -> None:
        """Charge l'index depuis processed_dir."""
        path = Path(processed_dir) / INDEX_NAME
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Index introuvable: {path}. Lance d'abord 'index'."
            ) from exc
        except (pickle.UnpicklingError, EOFError, AttributeError,
                KeyError) as exc:
            raise ValueError(f"Index corrompu: {path}") from exc
        self.index: BM25Index = data["index"]
        self.chunks: List[ChunkRef] = data["chunks"]

    def search(self, query: str, k: int = 10) -> List[MinimalSource]:
        """Retourne les k meilleures sources pour la requête."""
        tokens = tokenize(query)
        if k <= 0 or not tokens:
            return []
        results: List[MinimalSource] = []
        for doc_id, _ in self.index.search(tokens, k):
            file_path, start, end = self.chunks[doc_id]
            results.append(MinimalSource(
                file_path=file_path,
                first_character_index=start,
                last_character_index=end,
            ))
        return results
