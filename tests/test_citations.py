import pytest

from contract_review.citations import locate, verify
from contract_review.models import Chunk, QuoteRef

TEXT = "Customer’s liability — under this  Agreement\nis “unlimited”."
CHUNK = Chunk(contract_id="x", index=3, clause="10.2", text=TEXT, page_map=[(0, 4), (30, 5)])


@pytest.mark.parametrize(
    "quote",
    [
        "Customer's liability - under",
        'under this agreement is "unlimited"',
        '"liability — under this"',
    ],
)
def test_finds_quotes_despite_typography_case_and_spacing(quote):
    assert locate(quote, TEXT)


@pytest.mark.parametrize(
    "quote", ["Customer's liability is unlimited", "this Agreement", "", '"""']
)
def test_rejects_altered_or_trivial_quotes(quote):
    assert locate(quote, TEXT) is None


def test_offsets_survive_characters_that_grow_when_lowercased():
    text = "İİİ then the fee is fixed"
    start, end = locate("the fee is fixed", text)
    assert text[start:end] == "the fee is fixed"


def test_citation_carries_original_text_clause_and_page():
    [citation], problems = verify([QuoteRef(chunk="[c3]", quote="this agreement is")], [CHUNK])
    assert not problems
    assert citation.quote == "this  Agreement\nis"
    assert (citation.clause, citation.page) == ("10.2", 5 if TEXT.index("this") >= 30 else 4)


def test_reports_unknown_excerpt_and_invented_quote():
    refs = [
        QuoteRef(chunk="c9", quote="under this Agreement"),
        QuoteRef(chunk="c3", quote="a b c d"),
    ]
    citations, problems = verify(refs, [CHUNK])
    assert not citations and len(problems) == 2
