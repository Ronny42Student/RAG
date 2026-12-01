"""Métriques de rappel et diagnostic du chunking."""
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple, Sequence

from src.chunker import chunk_markdown, chunk_python
from src.models import AnsweredQuestion, MinimalSource, RagDataset, StudentSearchResults

IOU_THRESHOLD = 0.05
Span = Tuple[int, int]


def iou(a: MinimalSource, b: MinimalSource) -> float:
    """IoU de deux plages de caractères (0 si fichiers différents)."""
    if a.file_path != b.file_path:
        return 0.0
    first = max(a.first_character_index, b.first_character_index)
    last = min(a.last_character_index, b.last_character_index)
    if last <= first:
        return 0.0
    union = (
        max(a.last_character_index, b.last_character_index)
        - min(a.first_character_index, b.first_character_index)
    )
    return (last - first) / union


def _chunk_file(path: Path, size: int) -> List[Span]:
    """Chunke un fichier selon son extension ([] si illisible)."""
    try:
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
    except (OSError, UnicodeDecodeError):
        return []
    if path.suffix == ".py":
        return chunk_python(text, size)
    return chunk_markdown(text, size)


def chunking_ceiling(dataset_path: str, size: int = 2000) -> float:
    """Recall maximal atteignable avec ce chunking (retrieval parfait)."""
    with open(dataset_path, encoding="utf-8") as f:
        dataset = RagDataset.model_validate_json(f.read())
    cache: Dict[str, List[Span]] = {}
    per_question: List[float] = []
    missed: Counter[str] = Counter()

    for q in dataset.rag_questions:
        if not isinstance(q, AnsweredQuestion) or not q.sources:
            continue
        found = 0
        for src in q.sources:
            if src.file_path not in cache:
                cache[src.file_path] = _chunk_file(Path(src.file_path), size)
            hit = any(
                iou(src, MinimalSource(
                    file_path=src.file_path,
                    first_character_index=s,
                    last_character_index=e,
                )) >= IOU_THRESHOLD
                for s, e in cache[src.file_path]
            )
            if hit:
                found += 1
            else:
                missed[Path(src.file_path).suffix or "(aucune)"] += 1
                print(f"  manquée: {src.file_path} "
                      f"[{src.first_character_index}:"
                      f"{src.last_character_index}]")

        per_question.append(found / len(q.sources))

    ceiling = sum(per_question) / len(per_question) if per_question else 0.0
    print(f"{dataset_path}: plafond = {ceiling:.1%} "
          f"({len(per_question)} questions, size={size})")
    if missed:
        print("Sources manquées par extension :", dict(missed))
    return ceiling


def recall_at_k(
    student_search_results_path: str,
    dataset_path: str,
    ks: Sequence[int] = (1, 3, 5, 10),
) -> Dict[int, float]:
    """Calcule et affiche le recall@k contre un dataset de référence."""
    with open(student_search_results_path, encoding="utf-8") as f:
        results = StudentSearchResults.model_validate_json(f.read())
    with open(dataset_path, encoding="utf-8") as f:
        dataset = RagDataset.model_validate_json(f.read())
    by_id: Dict[str, List[MinimalSource]] = {}
    by_text: Dict[str, List[MinimalSource]] = {}
    for q in dataset.rag_questions:
        if isinstance(q, AnsweredQuestion):
            by_id[q.question_id] = q.sources
            by_text[q.question] = q.sources
    totals: Dict[int, List[float]] = {k: [] for k in ks}
    for res in results.search_results:
        gold = by_id.get(res.question_id) or by_text.get(res.question)
        if not gold:
            continue
        for k in ks:
            top = res.retrieved_sources[:k]
            found = sum(
                any(iou(g, r) >= IOU_THRESHOLD for r in top) for g in gold
            )
            totals[k].append(found / len(gold))
    scores = {
        k: (sum(v) / len(v) if v else 0.0) for k, v in totals.items()
    }
    n = len(totals[ks[0]])
    print(f"Questions évaluées: {n}")
    print("  ".join(f"Recall@{k}: {s:.3f}" for k, s in scores.items()))
    return scores
