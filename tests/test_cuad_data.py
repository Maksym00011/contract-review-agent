import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "evals"))

from contract_review.parsing import chunk_pages
from cuad_data import chunk_spans, overlaps, split_of


def test_chunk_positions_ignore_spacing_and_skip_headings():
    text = "1. FEES\n1.1  Pay\n now.\n1.2 Or later."
    solid = "".join(text.split())
    spans = chunk_spans(text, chunk_pages([text], "x"))
    assert [solid[a:b] for a, b in spans] == ["Paynow.", "Orlater."]


def test_overlap_needs_more_than_a_touch():
    assert overlaps((0, 100), (80, 200))
    assert not overlaps((0, 100), (95, 200))
    assert not overlaps((0, 100), (100, 104))
    assert overlaps((0, 100), (98, 102))  # half of a short label


def test_contracts_of_one_company_share_a_split():
    assert split_of("ACME,INC_01_02_2019-EX-10") == split_of("Acme, Inc_2020_S-1")
