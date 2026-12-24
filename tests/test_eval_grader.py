import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "evals"))

from run import mentions


@pytest.mark.parametrize(
    ("text", "fact"),
    [
        ("Payable within forty-five days.", "45"),
        ("For Six months afterwards", "6"),
        ("One hundred (100), or 5% of fees", "5%"),
        ("No, it does not renew.", "no"),
    ],
)
def test_finds_facts(text, fact):
    assert mentions(text, fact)


@pytest.mark.parametrize(
    ("text", "fact"), [("within 145 days", "45"), ("forty-five days", "5"), ("notice is due", "no")]
)
def test_rejects_near_misses(text, fact):
    assert not mentions(text, fact)
