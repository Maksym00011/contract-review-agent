"""Turns a contract into clause-sized chunks that remember which page they came from."""

import hashlib
import io
import re

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from .models import Chunk

MAX_CHARS = 1_200
# A clause number at the start of a line, after a sentence, or after a wide gap: extracted text
# often runs several clauses together, as in "ARTICLE 5 -- FEES 5.1 Payment. ... 5.2 Taxes."
NUMBER = re.compile(
    r"""(?:^|(?<=[.;:)"”]\s)|(?<=\s\s)|(?<=[A-Z]{2}\s)(?=\d+\.\d))
    (?P<keyword>(?:ARTICLE|Article|SECTION|Section|§)\s*)?
    (?P<number>\d{1,2}(?:\.\d{1,3}){0,4}|[IVXL]{1,6})
    (?P<mark>\s?(?:[.):]|[-–]{1,2}))?
    (?P<gap>\s*)
    (?=[A-Z"“\[*(]|$)""",
    re.VERBOSE,
)
ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50}
MAX_GAP = 3  # numbers that may be skipped, because extraction loses some
SENTENCE_END = re.compile(r"(?<=[.;:])\s+")


class UnreadableDocument(ValueError):
    pass


def contract_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def read_pages(data: bytes, filename: str) -> list[str]:
    """PDF, or plain text with form feeds between pages."""
    if filename.lower().endswith(".pdf"):
        try:
            pages = [page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages]
        except (PyPdfError, ValueError, KeyError) as error:
            raise UnreadableDocument("The PDF is damaged or encrypted") from error
    else:
        try:
            pages = data.decode("utf-8-sig").split("\f")
        except UnicodeDecodeError as error:
            raise UnreadableDocument("Text files must be UTF-8") from error
    if not any(page.strip() for page in pages):
        raise UnreadableDocument("No text found. Scanned contracts need OCR first")
    return pages


class _Buffer:
    """Accumulates lines and records where each page starts."""

    def __init__(self) -> None:
        self.text = ""
        self.page_map: list[tuple[int, int]] = []

    def add(self, line: str, page: int) -> None:
        if self.text:
            self.text += " "
        if not self.page_map or self.page_map[-1][1] != page:
            self.page_map.append((len(self.text), page))
        self.text += line


Number = tuple[int, ...]


def _parse_number(text: str) -> Number:
    if text[0].isdigit():
        return tuple(int(part) for part in text.split("."))
    values = [ROMAN[char] for char in text]
    following = [*values[1:], 0]
    return (sum(-v if v < after else v for v, after in zip(values, following, strict=True)),)


def _continues(number: Number, last: Number, gap: int) -> bool:
    """True if `number` can come after `last`: 7.2 after 7.1, 7.1 after 7, 8 after 7.2."""
    if not last:
        return number[0] <= gap
    if number <= last:
        return False
    shared = 0
    while shared < min(len(number), len(last)) and number[shared] == last[shared]:
        shared += 1
    previous = last[shared] if shared < len(last) else 0
    return number[shared] - previous <= gap and all(part <= gap for part in number[shared + 1 :])


def _accept(match: re.Match[str], last: Number) -> Number | None:
    """Tells clause numbers from other numbers, such as a wrapped '30 Days after ...'."""
    roman = not match["number"][0].isdigit()
    if roman and not (match["keyword"] or (match["mark"] and match.start() == 0)):
        return None
    number = _parse_number(match["number"])
    explicit = bool(match["keyword"] or match["mark"] or len(number) > 1)
    if not explicit and not (match["gap"] and match.start() == 0):
        return None
    if _continues(number, last, MAX_GAP if explicit and not roman else 1):
        return number
    # Numbering starts again after a table of contents, or in a schedule.
    restarts = number in ((1,), (1, 1)) and explicit and match.start() == 0
    return number if restarts and last and last[0] > 1 else None


def _clauses(line: str, last: Number) -> list[tuple[str | None, Number, str]]:
    """Splits a line at clause numbers into (number as printed, number, text)."""
    parts: list[tuple[str | None, Number, str]] = []
    label, begin = None, 0
    for match in NUMBER.finditer(line):
        number = _accept(match, last)
        if number is None:
            continue
        if match.start() > begin or label:
            parts.append((label, last, line[begin : match.start()]))
        label, last, begin = match["number"], number, match.end()
    parts.append((label, last, line[begin:]))
    return parts


def _is_heading(text: str) -> bool:
    if len(text) > 80 or text.endswith((";", ",")):
        return False
    return not text.endswith(".") or text.isupper()


def _split(text: str) -> list[tuple[int, str]]:
    """Splits an over-long clause at sentence ends. Returns (offset, piece)."""
    if len(text) <= MAX_CHARS:
        return [(0, text)]
    starts = [0] + [match.end() for match in SENTENCE_END.finditer(text)] + [len(text)]
    pieces, begin = [], 0
    for previous, position in zip(starts, starts[1:], strict=False):
        if position - begin > MAX_CHARS and previous > begin:
            pieces.append((begin, text[begin:previous].rstrip()))
            begin = previous
        while position - begin > MAX_CHARS:  # one sentence longer than the limit
            cut = text.rfind(" ", begin, begin + MAX_CHARS)
            cut = cut + 1 if cut > begin else begin + MAX_CHARS
            pieces.append((begin, text[begin:cut].rstrip()))
            begin = cut
    if text[begin:].strip():
        pieces.append((begin, text[begin:].rstrip()))
    return pieces


def chunk_pages(pages: list[str], contract: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    buffer, clause = _Buffer(), None
    section_title: str | None = None
    last: Number = ()

    def flush() -> None:
        nonlocal buffer
        for offset, piece in _split(buffer.text):
            if not piece:
                continue
            first = max((p for p in buffer.page_map if p[0] <= offset), key=lambda p: p[0])
            later = [
                (start - offset, page)
                for start, page in buffer.page_map
                if offset < start < offset + len(piece)
            ]
            chunks.append(
                Chunk(
                    contract_id=contract,
                    index=len(chunks),
                    clause=clause,
                    section=section_title,
                    text=piece,
                    page_map=[(0, first[1]), *later],
                )
            )
        buffer = _Buffer()

    for page_number, page in enumerate(pages, start=1):
        for line in page.splitlines():
            for label, number, raw in _clauses(line.strip(), last):
                text = " ".join(raw.split())
                if label:
                    flush()
                    last, clause = number, label
                    if len(number) == 1:
                        section_title = text if text and _is_heading(text) else None
                        if section_title:
                            continue
                if text:
                    buffer.add(text, page_number)
    flush()
    return chunks
