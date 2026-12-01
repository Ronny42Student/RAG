"""Point d'entrée CLI: uv run python -m src <command> [options]."""
import functools
import sys
from pathlib import Path
from typing import Any, Callable, List

import fire
from tqdm import tqdm

from src.evaluator import recall_at_k
from src.indexer import MAX_ALLOWED_SIZE, build_index
from src.models import (
    MinimalAnswer,
    MinimalSearchResults,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from src.retriever import Retriever


def _guarded(func: Callable[..., None]) -> Callable[..., None]:
    """Transforme les erreurs attendues en message propre (code 1)."""
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> None:
        try:
            func(*args, **kwargs)
        except (OSError, ValueError) as exc:
            print(f"Erreur: {exc}", file=sys.stderr)
            sys.exit(1)
    return wrapper


@_guarded
def index(
    max_chunk_size: int = MAX_ALLOWED_SIZE,
    raw_dir: str = "data/raw",
    processed_dir: str = "data/processed",
) -> None:
    """Indexe data/raw et sauvegarde l'index dans data/processed."""
    n = build_index(raw_dir, processed_dir, max_chunk_size)
    print(f"Ingestion complete! Indexed {n} chunks under {processed_dir}/")


@_guarded
def search(
    query: str,
    k: int = 10,
    processed_dir: str = "data/processed",
) -> None:
    """Affiche les k meilleures sources pour une requête."""
    sources = Retriever(processed_dir).search(str(query), k)
    if not sources:
        print("Aucun résultat (requête vide, k=0 ou aucun mot reconnu).")
    for s in sources:
        print(f"{s.file_path} "
              f"[{s.first_character_index}:{s.last_character_index}]")


@_guarded
def search_dataset(
    dataset_path: str,
    k: int = 10,
    save_directory: str = "data/output/search_results",
    processed_dir: str = "data/processed",
) -> None:
    """Cherche pour toutes les questions et sauvegarde le JSON."""
    with open(dataset_path, encoding="utf-8") as f:
        dataset = RagDataset.model_validate_json(f.read())
    retriever = Retriever(processed_dir)
    results: List[MinimalSearchResults] = []
    for q in tqdm(dataset.rag_questions, desc="Searching", unit="q"):
        results.append(MinimalSearchResults(
            question_id=q.question_id,
            question=q.question,
            retrieved_sources=retriever.search(q.question, k),
        ))
    out = Path(save_directory)
    out.mkdir(parents=True, exist_ok=True)
    target = out / Path(dataset_path).name
    payload = StudentSearchResults(search_results=results, k=k)
    with open(target, "w", encoding="utf-8") as f:
        f.write(payload.model_dump_json(indent=2))
    print(f"Saved student_search_results to {target}")


@_guarded
def evaluate(
    student_search_results_path: str,
    dataset_path: str,
) -> None:
    """Affiche le recall@k contre un dataset de référence."""
    recall_at_k(student_search_results_path, dataset_path)


@_guarded
def answer(
    query: str,
    k: int = 5,
    processed_dir: str = "data/processed",
) -> None:
    """Répond à une question à partir des sources récupérées."""
    from src.generator import Generator

    query = str(query)
    sources = Retriever(processed_dir).search(query, k)
    if not sources:
        print("Aucun résultat (requête vide, k=0 ou aucun mot reconnu).")
        return
    print(Generator().answer(query, sources))
    print("\nSources:")
    for s in sources:
        print(f"  {s.file_path} "
              f"[{s.first_character_index}:{s.last_character_index}]")


@_guarded
def answer_dataset(
    student_search_results_path: str,
    save_directory: str = "data/output/search_results_and_answer",
    max_questions: int = 0,
) -> None:
    """Génère une réponse pour chaque question d'un fichier de résultats."""
    from src.generator import Generator

    with open(student_search_results_path, encoding="utf-8") as f:
        data = StudentSearchResults.model_validate_json(f.read())
    items = data.search_results
    if max_questions > 0:
        items = items[:max_questions]
    generator = Generator()
    answers: List[MinimalAnswer] = []
    for res in tqdm(items, desc="Answering", unit="q"):
        try:
            text = generator.answer(res.question, res.retrieved_sources)
        except (RuntimeError, ValueError, OSError) as exc:
            text = f"Answer generation failed: {exc}"
        answers.append(MinimalAnswer(
            question_id=res.question_id,
            question=res.question,
            retrieved_sources=res.retrieved_sources,
            answer=text,
        ))
    out = Path(save_directory)
    out.mkdir(parents=True, exist_ok=True)
    target = out / Path(student_search_results_path).name
    payload = StudentSearchResultsAndAnswer(
        search_results=answers, k=data.k
    )
    with open(target, "w", encoding="utf-8") as f:
        f.write(payload.model_dump_json(indent=2))
    print(f"Saved student_search_results_and_answer to {target}")


def main() -> None:
    """Expose les commandes via Fire."""
    fire.Fire({
        "index": index,
        "search": search,
        "search_dataset": search_dataset,
        "evaluate": evaluate,
        "answer": answer,
        "answer_dataset": answer_dataset,
    })


if __name__ == "__main__":
    main()
