import pytest
from fpdf import FPDF

from contract_review.parsing import MAX_CHARS, UnreadableDocument, chunk_pages, read_pages


def chunks_of(*pages):
    return chunk_pages(list(pages), "id")


def test_clauses_keep_their_number_section_and_page():
    chunks = chunks_of(
        "1. FEES\n1.1 Customer shall pay.\n", "1.2 Fees are fixed.\n2. TERM\n2.1 One year."
    )
    assert [(c.clause, c.section, c.page_at(0)) for c in chunks] == [
        ("1.1", "FEES", 1),
        ("1.2", "FEES", 2),
        ("2.1", "TERM", 2),
    ]


def test_wrapped_numbers_do_not_start_a_clause():
    chunks = chunks_of("1. TERM\n1.1 Notice is due within\n30 Days of receipt, see\n1.1 Above.")
    assert len(chunks) == 1
    assert chunks[0].text == "Notice is due within 30 Days of receipt, see 1.1 Above."


def test_clause_spanning_two_pages_maps_each_part_to_its_page():
    [chunk] = chunks_of("1. TERM\n1.1 First part", "second part.")
    assert chunk.page_at(0) == 1
    assert chunk.page_at(chunk.text.index("second")) == 2


@pytest.mark.parametrize("unit", ["A sentence here. ", "word ", "x"])
def test_long_text_is_split_without_losing_anything(unit):
    text = (unit * 4000).strip()
    chunks = chunks_of(text)
    assert all(0 < len(c.text) <= MAX_CHARS for c in chunks)
    assert "".join(c.text for c in chunks).replace(" ", "") == text.replace(" ", "")


def test_pdf_text_and_pages_are_read():
    pdf = FPDF()
    pdf.set_font("Helvetica")
    for body in ("1. FEES\n1.1 Customer shall pay EUR 100.", "1.2 Fees are fixed."):
        pdf.add_page()
        pdf.multi_cell(0, 8, body)
    chunks = chunk_pages(read_pages(bytes(pdf.output()), "a.PDF"), "id")
    assert [(c.clause, c.page_at(0)) for c in chunks] == [("1.1", 1), ("1.2", 2)]


@pytest.mark.parametrize(
    ("data", "name"), [(b"not a pdf", "a.pdf"), (b" \n\f ", "a.txt"), (b"\xff\xfe\x00", "a.txt")]
)
def test_unreadable_files_are_rejected(data, name):
    with pytest.raises(UnreadableDocument):
        read_pages(data, name)


def numbers(*pages):
    return [chunk.clause for chunk in chunks_of(*pages)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ARTICLE I. DEFINITIONS\n1.1. Vendor means A.\n1.2. Buyer means B.", ["1.1", "1.2"]),
        ("ARTICLE 1 -- FEES 1.1 Payment is due. 1.2 Taxes are extra.", ["1.1", "1.2"]),
        ("Section 1.01 Terms apply.\nSection 1.02 They bind.", ["1.01", "1.02"]),
        ("1. Term. One year. 2. Fees. None. 3. Law. German.", ["1", "2", "3"]),
        ("1.1Payment is due.\n1.2Taxes are extra.", ["1.1", "1.2"]),
    ],
)
def test_numbering_styles_found_in_real_contracts(text, expected):
    assert numbers(text) == expected


def test_numbering_restarts_after_a_table_of_contents():
    contents = "1. Term 3\n2. Fees 4\n3. Law 5\n"
    assert numbers(contents, "1. Term. One year.\n2. Fees. None.")[-2:] == ["1", "2"]


@pytest.mark.parametrize(
    "text",
    [
        "1. Term. It ends as set out in Section 9.4 Below that, nothing applies.",
        "1. Term. Send notices to 62 North Avenue, or call. 24 Hours are enough.",
        "1. Term. It was signed by Louis V. Smith.",
    ],
)
def test_other_numbers_are_not_clauses(text):
    assert numbers(text) == ["1"]
