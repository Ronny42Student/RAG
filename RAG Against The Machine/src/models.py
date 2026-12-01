"""Modèles pydantic échangés entre les étapes du pipeline RAG."""
import uuid
from typing import List

from pydantic import BaseModel, ConfigDict, Field


class MinimalSource(BaseModel):
    """Un extrait de source : fichier + plage de caractères.

    Attributes:
        file_path: Chemin du fichier, tel que dans le corpus
            (ex. data/raw/vllm-0.10.1/docs/features/lora.md).
        first_character_index: Indice du premier caractère.
        last_character_index: Indice du dernier caractère.
    """

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """Une question sans réponse.

    Les champs inconnus du JSON sont tolérés et conservés.
    """

    model_config = ConfigDict(extra="allow")

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Une question avec ses sources de référence et sa réponse."""

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Un jeu de questions (avec ou sans réponses)."""

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Résultat de recherche pour une question."""

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Résultat de recherche + réponse générée."""

    answer: str


class StudentSearchResults(BaseModel):
    """Sortie de `search_dataset`."""

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Sortie de `answer_dataset`."""

    search_results: List[MinimalAnswer]
    k: int
