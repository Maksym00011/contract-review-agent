from typing import Literal

from pydantic import BaseModel, Field

Severity = Literal["none", "low", "medium", "high", "critical"]
SEVERITY_ORDER: dict[str, int] = {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}


class Chunk(BaseModel):
    contract_id: str
    index: int
    clause: str | None = None
    section: str | None = None
    text: str
    # (offset in text, page number): the page that text from this offset on comes from.
    page_map: list[tuple[int, int]]

    @property
    def label(self) -> str:
        return f"c{self.index}"

    @property
    def search_text(self) -> str:
        return f"{self.section}. {self.text}" if self.section else self.text

    def page_at(self, offset: int) -> int:
        page = self.page_map[0][1]
        for start, number in self.page_map:
            if start > offset:
                break
            page = number
        return page


class Contract(BaseModel):
    id: str
    title: str
    pages: int
    chunks: int


class Rule(BaseModel):
    id: str
    title: str
    query: str
    requirement: str
    max_severity: Severity = "high"


class Citation(BaseModel):
    """A quote that was found verbatim in the contract."""

    chunk: str
    clause: str | None
    section: str | None
    page: int
    quote: str


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            calls=self.calls + other.calls,
        )


# --- What the model returns ------------------------------------------------------------------


class SearchQueries(BaseModel):
    queries: list[str] = Field(description="Three short search queries, each worded differently")


class QuoteRef(BaseModel):
    chunk: str = Field(description="Label of the excerpt the quote comes from, e.g. c12")
    quote: str = Field(description="Exact, contiguous text copied from that excerpt")


class RuleAssessment(BaseModel):
    status: Literal["compliant", "deviation", "missing", "unclear"]
    severity: Severity = Field(description="Risk to our side; none when compliant")
    explanation: str = Field(description="Two or three sentences a business reader can follow")
    suggested_change: str | None = Field(description="Replacement wording, or null")
    citations: list[QuoteRef]


class DraftAnswer(BaseModel):
    answerable: bool = Field(description="True only if the excerpts contain the answer")
    answer: str
    citations: list[QuoteRef]
    better_query: str | None = Field(
        description="If not answerable: a search query more likely to find it, else null"
    )


# --- What the service returns ----------------------------------------------------------------


class Finding(BaseModel):
    rule_id: str
    title: str
    status: Literal["compliant", "deviation", "missing", "needs_human_review"]
    severity: Severity
    explanation: str
    suggested_change: str | None = None
    citations: list[Citation] = []
    clauses_checked: int


class ReviewReport(BaseModel):
    contract_id: str
    overall_risk: Severity
    counts: dict[str, int]
    findings: list[Finding]
    usage: Usage


class Answer(BaseModel):
    contract_id: str
    question: str
    answered: bool
    answer: str
    citations: list[Citation] = []
    usage: Usage
