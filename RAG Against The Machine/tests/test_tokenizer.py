"""Tests du tokenizer."""
from src.tokenizer import tokenize


def test_snake_case_keeps_identifier_and_parts() -> None:
    tokens = tokenize("max_model_len")
    assert {"max_model_len", "max", "model", "len"} <= set(tokens)


def test_camel_case() -> None:
    tokens = tokenize("AsyncLLMEngine")
    assert "asyncllmengine" in tokens
    assert "engine" in tokens


def test_stopwords_removed() -> None:
    assert tokenize("how is the engine") == ["engine"]


def test_empty() -> None:
    assert tokenize("") == []
