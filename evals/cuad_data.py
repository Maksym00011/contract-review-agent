"""CUAD v1 (The Atticus Project, CC BY 4.0): 510 real contracts annotated by lawyers.

https://zenodo.org/records/4595826
"""

import hashlib
import json
import re
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

from contract_review.models import Chunk

DATA = Path(__file__).parent.parent / ".data" / "cuad" / "v1" / "CUAD_v1" / "CUAD_v1.json"
# Facts from the title page rather than clauses somebody would search for.
METADATA = {"Document Name", "Parties", "Agreement Date", "Effective Date"}


@dataclass
class Label:
    category: str
    question: str
    spans: list[tuple[int, int]]  # offsets that count non-space characters only


@dataclass
class CuadContract:
    title: str
    text: str
    labels: list[Label]


def _hash(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def split_of(title: str) -> str:
    """Contracts of one company often share wording, so a company is never in both splits."""
    company = re.sub(r"[^a-z]", "", re.split(r"[_\-]", title)[0].lower())
    return "test" if _hash(company) % 2 else "dev"


def load(split: str, limit: int | None = None) -> list[CuadContract]:
    raw = [d for d in json.loads(DATA.read_text("utf-8"))["data"] if split_of(d["title"]) == split]
    raw.sort(key=lambda d: _hash(d["title"]))
    contracts = []
    for item in raw[:limit]:
        paragraph = item["paragraphs"][0]
        text = paragraph["context"]
        solid = [i for i, char in enumerate(text) if not char.isspace()]
        labels = []
        for qa in paragraph["qas"]:
            category = qa["id"].split("__")[-1]
            if not qa["answers"] or category in METADATA:
                continue
            spans = {
                (
                    bisect_left(solid, a["answer_start"]),
                    bisect_left(solid, a["answer_start"] + len(a["text"])),
                )
                for a in qa["answers"]
            }
            question = qa["question"].split("Details:", 1)[1].strip()
            labels.append(Label(category, question, sorted(spans)))
        contracts.append(CuadContract(item["title"], text, labels))
    return contracts


def chunk_spans(text: str, chunks: list[Chunk]) -> list[tuple[int, int]]:
    """Where each chunk sits in the contract, in the same non-space offsets as the labels."""
    solid = "".join(text.split())
    spans, cursor = [], 0
    for chunk in chunks:
        piece = "".join(chunk.text.split())
        start = solid.find(piece, cursor)
        if start < 0:
            raise ValueError(f"Chunk {chunk.label} is not contiguous contract text")
        cursor = start + len(piece)
        spans.append((start, cursor))
    return spans


def overlaps(chunk: tuple[int, int], label: tuple[int, int]) -> bool:
    shared = min(chunk[1], label[1]) - max(chunk[0], label[0])
    return shared >= min(20, (label[1] - label[0]) / 2) and shared > 0
