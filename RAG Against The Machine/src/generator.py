"""Génération de réponses avec Qwen3-0.6B à partir du contexte récupéré."""
import functools
import re
from typing import List

from src.models import MinimalSource

MODEL_NAME = "Qwen/Qwen3-0.6B"
CONTEXT_SOURCES = 5
MAX_CONTEXT_CHARS = 6000
NO_CONTEXT_ANSWER = "No relevant context was found to answer this question."

SYSTEM_PROMPT = (
    "You answer questions about the vLLM codebase and documentation. "
    "Use ONLY the context provided by the user. "
    "If the context does not contain the answer, say that it does not. "
    "Be concise: at most five sentences. "
    "Quote exact identifiers, parameter names or file names from the "
    "context when relevant. Do not invent anything."
)

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


@functools.lru_cache(maxsize=256)
def _read_file(path: str) -> str:
    """Lit un fichier (cache), '' si illisible."""
    try:
        with open(path, encoding="utf-8", newline="") as f:
            return f.read()
    except (OSError, UnicodeDecodeError):
        return ""


def build_context(
    sources: List[MinimalSource], max_chars: int = MAX_CONTEXT_CHARS
) -> str:
    """Assemble les extraits des sources dans la limite max_chars."""
    parts: List[str] = []
    used = 0
    for i, src in enumerate(sources, 1):
        text = _read_file(src.file_path)
        snippet = text[src.first_character_index:src.last_character_index]
        if not snippet.strip():
            continue
        snippet = snippet[:max_chars - used]
        if not snippet:
            break
        parts.append(f"[{i}] {src.file_path}\n{snippet}")
        used += len(snippet)
    return "\n\n".join(parts)


class Generator:
    """Encapsule le modèle Qwen3 (chargé une seule fois)."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        """Charge le tokenizer et le modèle sur CPU."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32
        )
        self.model.eval()

    def answer(
        self,
        question: str,
        sources: List[MinimalSource],
        max_new_tokens: int = 256,
    ) -> str:
        """Génère une réponse ancrée dans les premières sources."""
        context = build_context(sources[:CONTEXT_SOURCES])
        if not context:
            return NO_CONTEXT_ANSWER
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        with self._torch.no_grad():
            output = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return str(_THINK.sub("", text)).strip()
