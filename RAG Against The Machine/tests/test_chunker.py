"""Tests du chunker."""
from pathlib import Path
from typing import List, Tuple

import pytest

from src.chunker import chunk_markdown, chunk_python

RAW = Path("data/raw")


def _texts(text: str, spans: List[Tuple[int, int]]) -> List[str]:
    return [text[s:e] for s, e in spans]


def test_long_text_split_and_lossless() -> None:
    text = "line\n" * 1000
    spans = chunk_python(text, size=2000)
    assert all(e - s <= 2000 for s, e in spans)
    assert "".join(_texts(text, spans)) == text


def test_decorator_stays_with_function() -> None:
    a = "@deco\ndef a():\n    return 1\n\n"
    b = "def b():\n    return 2\n"
    text = a + b
    spans = chunk_python(text, size=30)
    chunks = _texts(text, spans)
    assert len(chunks) == 2
    assert chunks[0].startswith("@deco") and "def a" in chunks[0]
    assert chunks[1].startswith("def b")


def test_markdown_splits_on_headings() -> None:
    text = "# A\ntext\n\n# B\ntext\n"
    chunks = _texts(text, chunk_markdown(text, size=10))
    assert len(chunks) == 2
    assert chunks[1].startswith("# B")


def test_empty_text() -> None:
    assert chunk_python("") == []
    assert chunk_markdown("   \n") == []


@pytest.mark.skipif(not RAW.exists(), reason="corpus absent")
def test_real_corpus_respects_max_size() -> None:
    files = list(RAW.rglob("*.py"))[:300] + list(RAW.rglob("*.md"))[:300]
    for path in files:
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
        chunker = chunk_python if path.suffix == ".py" else chunk_markdown
        spans = chunker(text, 2000)
        prev_end = 0
        for s, e in spans:
            assert 0 < e - s <= 2000, path
            assert s >= prev_end, path
            prev_end = e
