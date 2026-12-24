import re

import pytest

from conftest import FakeLLM
from contract_review.graph import ContractAgent
from contract_review.models import DraftAnswer, QuoteRef, Rule, RuleAssessment
from contract_review.service import load_playbook

RULE = Rule(
    id="cap",
    title="Liability",
    query="limitation of liability total liability unlimited",
    requirement="Mutual cap",
    max_severity="high",
)
QUOTE = "Customer's liability under this Agreement is unlimited"


def label_of(prompt, text):
    return re.search(rf"\[(c\d+)\][^\[]*{re.escape(text)}", prompt)[1]


def assessment(status="deviation", severity="critical", refs=()):
    return RuleAssessment(
        status=status, severity=severity, explanation="Why", suggested_change="Fix", citations=refs
    )


def draft(answerable=True, refs=(), better_query=None):
    return DraftAnswer(
        answerable=answerable, answer="It is unlimited", citations=refs, better_query=better_query
    )


def good(prompt):
    return [QuoteRef(chunk=label_of(prompt, QUOTE), quote=QUOTE)]


def bad(prompt):
    first_label = re.search(r"\[(c\d+)\]", prompt)[1]
    return [QuoteRef(chunk=first_label, quote="words that are not there")]


async def run_review(index, contract, reply, rules=(RULE,)):
    llm = FakeLLM(reply)
    report = await ContractAgent(index, llm).review(contract.id, "Customer", list(rules))
    return report, llm


async def test_verified_deviation_is_reported_with_its_source(index, saas):
    report, llm = await run_review(index, saas, lambda p, n: assessment(refs=good(p)))
    [finding] = report.findings
    assert finding.status == "deviation"
    assert finding.severity == "high"  # capped by the playbook
    assert (finding.citations[0].clause, finding.citations[0].page) == ("10.2", 3)
    assert len(llm.prompts) == 1


async def test_invented_quote_is_retried_with_feedback(index, saas):
    report, llm = await run_review(
        index, saas, lambda p, n: assessment(refs=bad(p) if n == 1 else good(p))
    )
    assert report.findings[0].status == "deviation"
    assert "words that are not there" in llm.prompts[1]
    assert report.usage.calls == 2


async def test_finding_without_a_real_quote_goes_to_a_human(index, saas):
    report, llm = await run_review(index, saas, lambda p, n: assessment("compliant", refs=bad(p)))
    assert report.findings[0].status == "needs_human_review"
    assert report.findings[0].citations == []
    assert len(llm.prompts) == 2


async def test_missing_topic_is_confirmed_by_a_wider_search(index, saas):
    report, llm = await run_review(index, saas, lambda p, n: assessment("missing"))
    assert len(llm.prompts) == 2
    assert llm.prompts[1].count("<excerpt>") > llm.prompts[0].count("<excerpt>")
    assert report.findings[0].status == "missing"
    assert report.findings[0].clauses_checked == 15


async def test_every_playbook_rule_is_checked_once_and_usage_adds_up(index, saas):
    rules = load_playbook()
    report, llm = await run_review(index, saas, lambda p, n: assessment("missing"), rules)
    assert sorted(f.rule_id for f in report.findings) == sorted(r.id for r in rules)
    assert report.usage.calls == len(llm.prompts) == 2 * len(rules)
    assert report.usage.input_tokens == 100 * len(llm.prompts)
    severities = [f.severity for f in report.findings]
    assert report.overall_risk == severities[0] == "critical"


async def ask(index, contract, reply):
    llm = FakeLLM(reply)
    return await ContractAgent(index, llm).ask(contract.id, "Is customer liability unlimited?"), llm


async def test_answer_with_verified_quote(index, saas):
    answer, _ = await ask(index, saas, lambda p, n: draft(refs=good(p)))
    assert answer.answered and answer.citations[0].clause == "10.2"


@pytest.mark.parametrize("refs", [bad, lambda prompt: []])
async def test_answer_without_proof_is_withheld(index, saas, refs):
    answer, llm = await ask(index, saas, lambda p, n: draft(refs=refs(p)))
    assert not answer.answered
    assert "unlimited" not in answer.answer
    assert len(llm.prompts) == 2


async def test_second_search_uses_the_better_query_and_keeps_old_excerpts(index, saas):
    def reply(prompt, n):
        return draft(False, better_query="scheduled maintenance") if n == 1 else draft(False)

    answer, llm = await ask(index, saas, reply)
    assert not answer.answered
    assert "scheduled maintenance" not in llm.prompts[0]
    assert "scheduled maintenance" in llm.prompts[1]
    assert QUOTE in llm.prompts[1]


async def test_search_is_repeated_at_most_once(index, saas):
    _, llm = await ask(index, saas, lambda p, n: draft(False, better_query="again"))
    assert len(llm.prompts) == 2


@pytest.mark.parametrize("rewrite", [True, False])
async def test_rewritten_queries_reach_clauses_the_question_misses(index, saas, rewrite):
    llm = FakeLLM(lambda p, n: draft(False))
    llm.rewrites.queries = ["scheduled maintenance availability", " "]
    agent = ContractAgent(index, llm, top_k=3, rewrite=rewrite)
    answer = await agent.ask(saas.id, "Is customer liability unlimited?")
    assert QUOTE in llm.prompts[0]
    assert ("scheduled maintenance" in llm.prompts[0]) == rewrite
    assert answer.usage.calls == (2 if rewrite else 1)
