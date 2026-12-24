"""Two LangGraph workflows: review against the playbook, and question answering.

review:  START -> (one branch per rule) check_rule -> report
         check_rule = retrieve -> assess -> [retry | widen the search | finish]
ask:     rewrite -> retrieve -> draft -> [retry | search again with a better query | finish]
"""

import asyncio
import operator
from collections import Counter
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from . import prompts
from .citations import verify
from .index import ContractIndex
from .llm import LLM
from .models import (
    SEVERITY_ORDER,
    Answer,
    Chunk,
    Citation,
    DraftAnswer,
    Finding,
    ReviewReport,
    Rule,
    RuleAssessment,
    SearchQueries,
    Usage,
)

MAX_CITATION_RETRIES = 1
WIDER = 3  # how much further to search before calling a topic missing

NOT_FOUND = "The contract does not appear to answer this question."
UNVERIFIED = "The answer could not be backed by an exact quote, so it was withheld."


class RuleState(TypedDict, total=False):
    contract_id: str
    our_party: str
    rule: Rule
    limit: int
    chunks: list[Chunk]
    assessment: RuleAssessment
    citations: list[Citation]
    problems: list[str]
    retries: int
    findings: Annotated[list[Finding], operator.add]
    usage: Annotated[Usage, operator.add]


class RuleOutput(TypedDict):
    findings: Annotated[list[Finding], operator.add]
    usage: Annotated[Usage, operator.add]


class ReviewState(TypedDict, total=False):
    contract_id: str
    our_party: str
    rules: list[Rule]
    findings: Annotated[list[Finding], operator.add]
    usage: Annotated[Usage, operator.add]
    report: ReviewReport


class AskState(TypedDict, total=False):
    contract_id: str
    question: str
    queries: list[str]
    chunks: list[Chunk]
    draft: DraftAnswer
    citations: list[Citation]
    problems: list[str]
    retries: int
    searches: int
    usage: Annotated[Usage, operator.add]
    answer: Answer


def _merge(old: list[Chunk], new: list[Chunk]) -> list[Chunk]:
    return list({chunk.index: chunk for chunk in [*old, *new]}.values())


class ContractAgent:
    def __init__(
        self, index: ContractIndex, llm: LLM, top_k: int = 5, *, rewrite: bool = True
    ) -> None:
        self._index = index
        self._llm = llm
        self._top_k = top_k
        self._rewrite_questions = rewrite
        self._review = self._build_review()
        self._ask = self._build_ask()

    async def review(self, contract_id: str, our_party: str, rules: list[Rule]) -> ReviewReport:
        state = {"contract_id": contract_id, "our_party": our_party, "rules": rules}
        return (await self._review.ainvoke(state))["report"]

    async def ask(self, contract_id: str, question: str) -> Answer:
        state = {"contract_id": contract_id, "question": question}
        return (await self._ask.ainvoke(state))["answer"]

    async def _search(self, contract_id: str, queries: list[str], limit: int) -> list[Chunk]:
        return await asyncio.to_thread(self._index.search_many, contract_id, queries, limit)

    # --- Review ------------------------------------------------------------------------------

    def _build_review(self):
        rule = StateGraph(RuleState, output_schema=RuleOutput)
        rule.add_node("retrieve", self._retrieve_for_rule)
        rule.add_node("assess", self._assess)
        rule.add_node("finish", self._finish_rule)
        rule.add_edge(START, "retrieve")
        rule.add_edge("retrieve", "assess")
        rule.add_conditional_edges(
            "assess", self._after_assess, {"retry": "assess", "widen": "retrieve", "ok": "finish"}
        )
        rule.add_edge("finish", END)

        review = StateGraph(ReviewState)
        review.add_node("check_rule", rule.compile())
        review.add_node("report", self._report)
        review.add_conditional_edges(START, self._fan_out, ["check_rule", "report"])
        review.add_edge("check_rule", "report")
        review.add_edge("report", END)
        return review.compile()

    def _fan_out(self, state: ReviewState):
        shared = {"contract_id": state["contract_id"], "our_party": state["our_party"]}
        sends = [Send("check_rule", {**shared, "rule": rule}) for rule in state["rules"]]
        return sends or "report"

    async def _retrieve_for_rule(self, state: RuleState) -> RuleState:
        # The second visit means the topic looked missing, so read much more of the contract.
        limit = self._top_k * WIDER if state.get("limit") else self._top_k
        chunks = await self._search(state["contract_id"], [state["rule"].query], limit)
        return {"limit": limit, "chunks": chunks, "problems": []}

    async def _assess(self, state: RuleState) -> RuleState:
        problems = state.get("problems") or []
        prompt = prompts.review_prompt(state["rule"], state["our_party"], state["chunks"], problems)
        result, usage = await self._llm.generate(prompts.REVIEW, prompt, RuleAssessment)
        citations, new_problems = verify(result.citations, state["chunks"])
        if result.status in ("compliant", "deviation") and not (citations or new_problems):
            new_problems = [f"Status {result.status} needs at least one quote"]
        return {
            "assessment": result,
            "citations": citations,
            "problems": new_problems,
            "retries": state.get("retries", 0) + bool(problems),
            "usage": usage,
        }

    def _after_assess(self, state: RuleState) -> str:
        if state["problems"] and state["retries"] < MAX_CITATION_RETRIES:
            return "retry"
        if state["assessment"].status == "missing" and state["limit"] == self._top_k:
            return "widen"
        return "ok"

    def _finish_rule(self, state: RuleState) -> RuleState:
        rule, result, citations = state["rule"], state["assessment"], state["citations"]
        status, explanation = result.status, result.explanation
        severity = min(result.severity, rule.max_severity, key=SEVERITY_ORDER.__getitem__)
        if status == "unclear":
            status = "needs_human_review"
        elif status != "missing" and not citations:
            status = "needs_human_review"
            explanation = f"No quote could be verified. Unverified note: {explanation}"
        if status == "compliant":
            severity = "none"
        finding = Finding(
            rule_id=rule.id,
            title=rule.title,
            status=status,
            severity=severity,
            explanation=explanation,
            suggested_change=None if status == "compliant" else result.suggested_change,
            citations=citations,
            clauses_checked=len(state["chunks"]),
        )
        return {"findings": [finding]}

    def _report(self, state: ReviewState) -> ReviewState:
        findings = sorted(
            state.get("findings") or [], key=lambda f: (-SEVERITY_ORDER[f.severity], f.rule_id)
        )
        report = ReviewReport(
            contract_id=state["contract_id"],
            overall_risk=findings[0].severity if findings else "none",
            counts=dict(Counter(finding.status for finding in findings)),
            findings=findings,
            usage=state.get("usage") or Usage(),
        )
        return {"report": report}

    # --- Questions ---------------------------------------------------------------------------

    def _build_ask(self):
        ask = StateGraph(AskState)
        ask.add_node("rewrite", self._rewrite)
        ask.add_node("retrieve", self._retrieve_for_question)
        ask.add_node("draft", self._draft)
        ask.add_node("finish", self._finish_answer)
        ask.add_edge(START, "rewrite")
        ask.add_edge("rewrite", "retrieve")
        ask.add_edge("retrieve", "draft")
        ask.add_conditional_edges(
            "draft", self._after_draft, {"retry": "draft", "search": "retrieve", "ok": "finish"}
        )
        ask.add_edge("finish", END)
        return ask.compile()

    async def _rewrite(self, state: AskState) -> AskState:
        question = state["question"]
        if not self._rewrite_questions:
            return {"queries": [question]}
        rewritten, usage = await self._llm.generate(prompts.REWRITE, question, SearchQueries)
        # The original stays first, so a poor rewrite cannot replace it.
        queries = [question, *(query for query in rewritten.queries[:3] if query.strip())]
        return {"queries": queries, "usage": usage}

    async def _retrieve_for_question(self, state: AskState) -> AskState:
        draft = state.get("draft")
        queries = [draft.better_query] if draft else state["queries"]
        found = await self._search(state["contract_id"], queries, self._top_k)
        return {
            "chunks": _merge(state.get("chunks") or [], found),
            "searches": state.get("searches", 0) + 1,
            "problems": [],
        }

    async def _draft(self, state: AskState) -> AskState:
        problems = state.get("problems") or []
        prompt = prompts.ask_prompt(state["question"], state["chunks"], problems)
        draft, usage = await self._llm.generate(prompts.ASK, prompt, DraftAnswer)
        citations, new_problems = verify(draft.citations, state["chunks"])
        if not draft.answerable:
            new_problems = []
        elif not (citations or new_problems):
            new_problems = ["An answer needs at least one quote"]
        return {
            "draft": draft,
            "citations": citations,
            "problems": new_problems,
            "retries": state.get("retries", 0) + bool(problems),
            "usage": usage,
        }

    def _after_draft(self, state: AskState) -> str:
        draft = state["draft"]
        if state["problems"] and state["retries"] < MAX_CITATION_RETRIES:
            return "retry"
        if not draft.answerable and draft.better_query and state["searches"] < 2:
            return "search"
        return "ok"

    def _finish_answer(self, state: AskState) -> AskState:
        draft, citations = state["draft"], state["citations"]
        answered = draft.answerable and bool(citations)
        if answered:
            text = draft.answer
        else:
            text = UNVERIFIED if draft.answerable else NOT_FOUND
        answer = Answer(
            contract_id=state["contract_id"],
            question=state["question"],
            answered=answered,
            answer=text,
            citations=citations if answered else [],
            usage=state["usage"],
        )
        return {"answer": answer}
