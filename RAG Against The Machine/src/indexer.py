"""Construction de l'index à partir du corpus."""
import os
import pickle
from pathlib import Path
from typing import List, Tuple

from tqdm import tqdm

from src.bm25 import BM25Index
from src.chunker import chunk_markdown, chunk_python
from src.tokenizer import tokenize

EXTENSIONS = (".py", ".md")
INDEX_NAME = "index.pkl"
MAX_ALLOWED_SIZE = 2000
ChunkRef = Tuple[str, int, int]


def list_files(raw_dir: Path) -> List[Path]:
    """Liste triée des fichiers .py et .md du corpus."""
    return sorted(
        p for p in raw_dir.rglob("*")
        if p.is_file() and p.suffix in EXTENSIONS
    )


def build_index(
    raw_dir: str = "data/raw",
    processed_dir: str = "data/processed",
    max_chunk_size: int = MAX_ALLOWED_SIZE,
) -> int:
    """Chunke et indexe le corpus, retourne le nombre de chunks."""
    if not 0 < max_chunk_size <= MAX_ALLOWED_SIZE:
        raise ValueError(
            f"max_chunk_size doit être entre 1 et {MAX_ALLOWED_SIZE}"
        )
    root = Path(raw_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dossier introuvable: {raw_dir}")
    index = BM25Index()
    chunks: List[ChunkRef] = []
    for path in tqdm(list_files(root), desc="Indexing", unit="file"):
        try:
            with open(path, encoding="utf-8", newline="") as f:
                text = f.read()
        except (OSError, UnicodeDecodeError):
            continue
        rel = Path(os.path.relpath(path)).as_posix()
        inner = Path(os.path.relpath(path, root)).as_posix()
        path_tokens = tokenize(inner)
        chunker = chunk_python if path.suffix == ".py" else chunk_markdown
        for start, end in chunker(text, max_chunk_size):
            index.add(path_tokens + tokenize(text[start:end]))
            chunks.append((rel, start, end))
    index.finalize()
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / INDEX_NAME, "wb") as f:
        pickle.dump(
            {"index": index, "chunks": chunks, "size": max_chunk_size}, f
        )
    return len(chunks)
