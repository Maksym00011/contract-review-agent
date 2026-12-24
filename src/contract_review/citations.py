"""Checks that every quote the model gives really is in the contract."""

from .models import Chunk, Citation, QuoteRef

MIN_WORDS = 3
_SAME = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-", "‑": "-"})


def _normalise(text: str) -> tuple[str, list[int]]:
    """Ignores case, spacing and typographic quotes. Keeps each character's original offset."""
    out: list[str] = []
    offsets: list[int] = []
    for i, char in enumerate(text.translate(_SAME)):
        if char.isspace():
            if out and out[-1] != " ":
                out.append(" ")
                offsets.append(i)
            continue
        for lowered in char.lower():
            out.append(lowered)
            offsets.append(i)
    return "".join(out), offsets


def locate(quote: str, text: str) -> tuple[int, int] | None:
    needle = _normalise(quote)[0].strip().strip('"').strip()
    if len(needle.split()) < MIN_WORDS:
        return None
    haystack, offsets = _normalise(text)
    at = haystack.find(needle)
    if at < 0:
        return None
    return offsets[at], offsets[at + len(needle) - 1] + 1


def verify(refs: list[QuoteRef], shown: list[Chunk]) -> tuple[list[Citation], list[str]]:
    """Returns verified citations, plus a problem description for each quote that failed."""
    by_label = {chunk.label: chunk for chunk in shown}
    citations: list[Citation] = []
    problems: list[str] = []
    for ref in refs:
        chunk = by_label.get(ref.chunk.strip().strip("[]"))
        if chunk is None:
            problems.append(f"{ref.chunk!r} is not one of the excerpts")
            continue
        span = locate(ref.quote, chunk.text)
        if span is None:
            problems.append(f"The quote {ref.quote!r} is not in {chunk.label} word for word")
            continue
        citations.append(
            Citation(
                chunk=chunk.label,
                clause=chunk.clause,
                section=chunk.section,
                page=chunk.page_at(span[0]),
                quote=chunk.text[span[0] : span[1]],
            )
        )
    return citations, problems
