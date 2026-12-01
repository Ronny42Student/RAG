"""Découpage des fichiers en chunks de taille bornée."""
import re
from typing import List, Optional, Tuple, Callable

Span = Tuple[int, int]

_PY_START = re.compile(r"^(?:@|(?:async )?def |class )", re.MULTILINE)
_PY_METHOD = re.compile(r"^ {4}(?:@|(?:async )?def )", re.MULTILINE)
_MD_START = re.compile(r"^#{1,6} ", re.MULTILINE)


def _split_long(text: str, start: int, end: int, size: int) -> List[Span]:
    """Coupe [start, end) en fenêtres équilibrées <= size, aux \\n."""
    total = end - start
    parts = -(-total // size)
    window = -(-total // parts)
    spans: List[Span] = []
    while end - start > size:
        cut = text.rfind("\n", start, start + window)
        cut = start + window if cut <= start else cut + 1
        spans.append((start, cut))
        start = cut
    if start < end:
        spans.append((start, end))
    return spans


def _method_cuts(text: str, start: int, end: int) -> List[int]:
    """Positions des méthodes (def indentés) strictement dans (start, end)."""
    cuts: List[int] = []
    for m in _PY_METHOD.finditer(text, start, end):
        if m.start() <= start:
            continue
        before = text[:m.start()].rstrip("\n").rsplit("\n", 1)[-1]
        if not m.group().lstrip().startswith("@") and (
            before.lstrip().startswith("@")
        ):
            continue
        cuts.append(m.start())
    return cuts


def _pack(
    text: str,
    cuts: List[int],
    size: int,
    lo: int = 0,
    hi: Optional[int] = None,
    sub: Optional[Callable[[str, int, int], List[int]]] = None,
) -> List[Span]:
    """Regroupe des blocs consécutifs tant que le total reste <= size."""
    end_all = len(text) if hi is None else hi
    points = sorted({lo, end_all, *(c for c in cuts if lo <= c <= end_all)})
    spans: List[Span] = []
    cur: Optional[Span] = None
    for b_start, b_end in zip(points, points[1:]):
        if b_end - b_start > size:
            if cur is not None:
                spans.append(cur)
                cur = None
            inner = sub(text, b_start, b_end) if sub else []
            if inner:
                spans.extend(_pack(text, inner, size, b_start, b_end))
            else:
                spans.extend(_split_long(text, b_start, b_end, size))
        elif cur is None:
            cur = (b_start, b_end)
        elif b_end - cur[0] <= size:
            cur = (cur[0], b_end)
        else:
            spans.append(cur)
            cur = (b_start, b_end)
    if cur is not None:
        spans.append(cur)
    return [s for s in spans if text[s[0]:s[1]].strip()]


def chunk_python(text: str, size: int = 2000) -> List[Span]:
    """Découpe du code Python aux frontières de def/class de premier niveau."""
    cuts: List[int] = []
    for m in _PY_START.finditer(text):
        before = text[:m.start()].rstrip("\n").rsplit("\n", 1)[-1]
        if not m.group().startswith("@") and before.startswith("@"):
            continue
        cuts.append(m.start())
    return _pack(text, cuts, size, sub=_method_cuts)


def chunk_markdown(text: str, size: int = 2000) -> List[Span]:
    """Découpe un Markdown aux titres, puis aux lignes si trop long."""
    cuts = [m.start() for m in _MD_START.finditer(text)]
    return _pack(text, cuts, size)
