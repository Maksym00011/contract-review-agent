"""Quality gate.

python evals/run.py retrieval --embedder offline   free, no model download
python evals/run.py retrieval                      free, downloads the local models once
python evals/run.py answers | review               calls the Claude API and costs money

Exits with status 1 when a metric falls below evals/thresholds.yaml.
"""

import argparse
import asyncio
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from statistics import mean, median

import anthropic
import yaml
from pydantic import BaseModel, Field

from contract_review.config import Settings
from contract_review.graph import ContractAgent
from contract_review.index import ContractIndex, build_index
from contract_review.llm import LLM, LLMError, build_llm
from contract_review.models import Answer, Usage
from contract_review.parsing import chunk_pages, read_pages
from contract_review.service import ingest, load_playbook

ROOT = Path(__file__).parent
# USD per million tokens (input, output), for the cost column only.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    # Paid tier; the free tier costs nothing.
    "gemini-helium": (1.5, 7.5),
    "gemini-3.5-flash-lite": (0.3, 2.5),
}


class Judgement(BaseModel):
    claims: int = Field(description="Number of factual claims the answer makes")
    unsupported: list[str] = Field(description="Claims the clauses do not support")


JUDGE = (
    "Split the answer into factual claims about the contract. A claim is supported only if "
    "the cited clauses state it or directly imply it. List every unsupported claim."
)


class SavedLLM:
    """Keeps every answer on disk, so a run cut short by a quota continues where it stopped."""

    def __init__(self, llm: LLM, folder: Path) -> None:
        self.model = llm.model
        self._llm = llm
        self._folder = folder / llm.model

    async def generate(self, system, prompt, schema):
        content = json.dumps([system, prompt, schema.model_json_schema()])
        path = self._folder / f"{hashlib.sha256(content.encode()).hexdigest()[:24]}.json"
        if path.exists():
            saved = json.loads(path.read_text("utf-8"))
            return schema.model_validate(saved["result"]), Usage(**saved["usage"])
        result, usage = await self._llm.generate(system, prompt, schema)
        path.parent.mkdir(parents=True, exist_ok=True)
        saved = {"result": result.model_dump(), "usage": usage.model_dump()}
        path.write_text(json.dumps(saved, ensure_ascii=False), "utf-8")
        return result, usage


def load(name: str):
    return yaml.safe_load((ROOT / name).read_text("utf-8"))


def load_samples(index: ContractIndex) -> dict[str, str]:
    paths = sorted((ROOT.parent / "samples").glob("*.txt"))
    return {path.stem: ingest(index, path.read_bytes(), path.name).id for path in paths}


def cost(usage: Usage, model: str) -> float | None:
    if model not in PRICES:
        return None
    price_in, price_out = PRICES[model]
    return (usage.input_tokens * price_in + usage.output_tokens * price_out) / 1e6


def search_sets() -> dict[str, list[tuple[str, str, list[str]]]]:
    """(contract, query, clauses that answer it) for both ways the agent searches."""
    questions = [
        (case["contract"], case["question"], case["clauses"])
        for case in load("cases.yaml")
        if case["clauses"]
    ]
    queries = {rule.id: rule.query for rule in load_playbook()}
    rules = [
        (case["contract"], queries[rule_id], clauses)
        for case in load("review_cases.yaml")
        for rule_id, clauses in case.get("evidence", {}).items()
    ]
    return {"questions": questions, "rules": rules}


def retrieval(index: ContractIndex, ids: dict[str, str], can_rerank: bool) -> dict[str, float]:
    variants = [("dense", False), ("sparse", False), ("hybrid", False)]
    if can_rerank:
        variants.append(("hybrid", True))
    metrics: dict[str, float] = {}
    for set_name, cases in search_sets().items():
        print(f"\n{set_name}: {len(cases)} searches\n")
        print("| Search | hit@1 | hit@3 | hit@5 | MRR |\n|---|---|---|---|---|")
        for mode, rerank in variants:
            ranks = []
            for contract, query, clauses in cases:
                found = index.search(ids[contract], query, 5, mode, rerank)
                hits = [i for i, chunk in enumerate(found, 1) if chunk.clause in clauses]
                ranks.append(hits[0] if hits else None)
            scores = {f"hit@{k}": mean(bool(r and r <= k) for r in ranks) for k in (1, 3, 5)}
            scores["mrr"] = mean(1 / r if r else 0 for r in ranks)
            name = mode + (" + rerank" if rerank else "")
            print(f"| {name} | " + " | ".join(f"{v:.2f}" for v in scores.values()) + " |")
        # The last variant is the one the agent uses, so the gate applies to it.
        metrics |= {f"{set_name}_{key}": value for key, value in scores.items()}
    return metrics


def mentions(text: str, fact: str) -> bool:
    """Looks for a whole word, and treats 'forty-five' and '45' as the same."""
    units = "zero one two three four five six seven eight nine ten eleven twelve".split()
    tens = "twenty thirty forty fifty sixty seventy eighty ninety".split()
    words = {word: number for number, word in enumerate(units)} | {"fifteen": 15}
    words |= {word: number * 10 for number, word in enumerate(tens, 2)}
    words |= {f"{t}-{u}": words[t] + words[u] for t in tens for u in units[1:10]}
    pattern = "|".join(sorted(words, key=len, reverse=True))
    text = re.sub(rf"\b(?:{pattern})\b", lambda m: str(words[m[0]]), text.lower())
    return bool(re.search(rf"(?<!\w){re.escape(fact.lower())}(?!\w)", text))


def clause_texts() -> dict[str, dict[str, str]]:
    paths = (ROOT.parent / "samples").glob("*.txt")
    return {
        path.stem: {
            chunk.label: chunk.text
            for chunk in chunk_pages(read_pages(path.read_bytes(), path.name), path.stem)
        }
        for path in paths
    }


async def judge(llm: LLM, answer: Answer, clauses: dict[str, str]) -> tuple[float, Usage]:
    cited = dict.fromkeys(citation.chunk for citation in answer.citations)
    listed = "\n".join(f"- {clauses[label]}" for label in cited)
    prompt = f"Cited clauses:\n{listed}\n\nQuestion: {answer.question}\n\nAnswer: {answer.answer}"
    verdict, usage = await llm.generate(JUDGE, prompt, Judgement)
    claims = max(verdict.claims, len(verdict.unsupported), 1)
    return 1 - len(verdict.unsupported) / claims, usage


async def finished(tasks: list) -> list:
    """Runs everything and keeps what succeeded: one failed call must not waste a paid run."""
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for result in results:
        if isinstance(result, LLMError | anthropic.AnthropicError):
            print(f"FAILED {type(result).__name__}: {result}")
        elif isinstance(result, BaseException):
            raise result
    done = [result for result in results if not isinstance(result, BaseException)]
    if not done:
        sys.exit("Every call failed, so there is nothing to measure")
    print(f"{len(done)} of {len(results)} cases finished")
    return done


async def answers(
    agent: ContractAgent, llm: LLM, ids: dict[str, str], model: str, limit: int | None
):
    clauses = clause_texts()

    async def run(case):
        started = time.perf_counter()
        answer = await agent.ask(ids[case["contract"]], case["question"])
        seconds = time.perf_counter() - started
        faithful, judge_usage = None, Usage()
        if answer.answered:
            faithful, judge_usage = await judge(llm, answer, clauses[case["contract"]])
        return case, answer, seconds, faithful, judge_usage

    results = await finished([run(case) for case in load("cases.yaml")[:limit]])
    rows, usage, judge_usage = [], Usage(), Usage()
    for case, answer, seconds, faithful, judged in results:
        usage, judge_usage = usage + answer.usage, judge_usage + judged
        expected = bool(case["clauses"])
        rows.append(
            {
                "question": case["question"],
                "answer": answer.answer,
                "cited": [citation.clause for citation in answer.citations],
                "right_to_answer": answer.answered == expected,
                "facts": all(mentions(answer.answer, fact) for fact in case["facts"])
                if expected
                else None,
                "clause_cited": any(c.clause in case["clauses"] for c in answer.citations)
                if expected
                else None,
                "faithfulness": faithful,
                "seconds": round(seconds, 1),
            }
        )
    names = ("right_to_answer", "facts", "clause_cited", "faithfulness")
    metrics = {}
    for name in names:
        values = [row[name] for row in rows if row[name] is not None]
        metrics[name] = mean(values) if values else 0.0
    for row in rows:
        if any(row[name] is not None and row[name] < 1 for name in names):
            print(f"CHECK {row['question']}\n      {row['answer']}\n      cited {row['cited']}")
    print(f"\nMedian latency: {median(row['seconds'] for row in rows):.1f} s")
    report_cost("Agent", usage, model)
    report_cost("Judge", judge_usage, model)
    return metrics, rows


async def review(agent: ContractAgent, ids: dict[str, str], model: str, limit: int | None):
    rows, usage = [], Usage()

    async def run(case, rule):
        return case, await agent.review(ids[case["contract"]], case["our_party"], [rule])

    checks = [
        (case, rule)
        for case in load("review_cases.yaml")
        for rule in load_playbook()
        if rule.id in case["expected"]
    ]
    for case, report in await finished([run(*check) for check in checks[:limit]]):
        usage += report.usage
        for finding in report.findings:
            expected = case["expected"][finding.rule_id]
            rows.append(
                {"contract": case["contract"], "expected": expected, **finding.model_dump()}
            )
            if finding.status != expected:
                print(
                    f"CHECK {case['contract']}/{finding.rule_id}: {finding.status}, not {expected}"
                )
                print(f"      {finding.explanation}")
    report_cost("Agent", usage, model)
    return {"status_accuracy": mean(row["status"] == row["expected"] for row in rows)}, rows


def report_cost(who: str, usage: Usage, model: str) -> None:
    spent = cost(usage, model)
    price = "price unknown" if spent is None else f"${spent:.2f}"
    print(
        f"{who}: {usage.calls} calls, {usage.input_tokens:,} in, "
        f"{usage.output_tokens:,} out, {price}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("suite", choices=["retrieval", "answers", "review"])
    parser.add_argument("--embedder", choices=["fastembed", "offline"])
    parser.add_argument("--limit", type=int, help="Only the first N cases of a paid suite")
    args = parser.parse_args()
    settings = Settings(**({"embedder": args.embedder} if args.embedder else {}))

    index = build_index(settings, in_memory=True)
    ids = load_samples(index)
    rows: list[dict] = []
    if args.suite == "retrieval":
        can_rerank = settings.rerank and settings.embedder == "fastembed"
        metrics = retrieval(index, ids, can_rerank)
        gate = f"retrieval_{settings.embedder}"
    else:
        llm = SavedLLM(build_llm(settings), ROOT / "results" / "saved")
        agent = ContractAgent(index, llm, settings.top_k, rewrite=settings.rewrite_questions)
        if args.suite == "answers":
            work = answers(agent, llm, ids, llm.model, args.limit)
        else:
            work = review(agent, ids, llm.model, args.limit)
        metrics, rows = asyncio.run(work)
        gate = args.suite
        out = ROOT / "results" / f"{args.suite}.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(
            json.dumps(
                {"model": llm.model, "metrics": metrics, "rows": rows}, indent=2, ensure_ascii=False
            )
        )

    failed = False
    print(f"\nGate: {gate}")
    for name, minimum in (load("thresholds.yaml").get(gate) or {}).items():
        ok = metrics[name] >= minimum
        failed |= not ok
        print(f"  {'pass' if ok else 'FAIL'}  {name}: {metrics[name]:.2f} (minimum {minimum})")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
