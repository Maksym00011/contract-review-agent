"""Search quality on real contracts. Free: local models only, no Claude API.

python evals/cuad.py --contracts 30                 development set, for trying things out
python evals/cuad.py --split test --contracts 60    held-out set, for the final check only
"""

import argparse
import asyncio
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from statistics import mean

import cuad_data
from contract_review import prompts
from contract_review.config import Settings
from contract_review.index import build_index
from contract_review.llm import build_llm
from contract_review.models import Contract, SearchQueries
from contract_review.parsing import chunk_pages
from run import ROOT, SavedLLM

# (mode, rerank, None or the RRF constant used to merge the question with its rewrites)
VARIANTS = {
    "dense": ("dense", False, None),
    "BM25": ("sparse", False, None),
    "hybrid": ("hybrid", False, None),
    "dense + rerank": ("dense", True, None),
    "hybrid + rerank": ("hybrid", True, None),
    "rewrites, k=60": ("hybrid", True, 60),
    "rewrites, k=5": ("hybrid", True, 5),
    "rewrites, k=0": ("hybrid", True, 0),
    "rewrites, k=5, no rerank": ("hybrid", False, 5),
}
SINGLE = [name for name, variant in VARIANTS.items() if variant[2] is None]
KINDS = ("question", "category")
TOPS = (5, 10)
METRICS = ("hit@5", "recall@5", "recall@10", "mrr")
BATCH = 5
SAVED = ROOT / "results" / "saved"
THREADS = 2  # per job, so that parallel jobs do not overload the computer


def score(found: list[tuple[int, int]], label: cuad_data.Label) -> dict[str, float]:
    """`found` holds the position in the contract of each result, best first."""
    matches = [[cuad_data.overlaps(chunk, span) for span in label.spans] for chunk in found]
    first = next((rank for rank, match in enumerate(matches, 1) if any(match)), None)
    result = {"hit@5": float(bool(first and first <= 5)), "mrr": 1 / first if first else 0.0}
    for top in TOPS:
        covered = [any(column) for column in zip(*matches[:top], strict=True)]
        result[f"recall@{top}"] = sum(covered) / len(label.spans)
    return result


def difference(a: list[list[float]], b: list[list[float]]) -> tuple[float, float, float]:
    """Mean of a - b with a 95% bootstrap interval. Resamples contracts, not single queries."""
    pairs = [[x - y for x, y in zip(p, q, strict=True)] for p, q in zip(a, b, strict=True)]
    rng = random.Random(0)
    means = sorted(
        mean(value for group in rng.choices(pairs, k=len(pairs)) for value in group)
        for _ in range(1000)
    )
    return mean(value for group in pairs for value in group), means[25], means[974]


class CachedReranker:
    """Variants rerank mostly the same candidates, so score each pair only once."""

    def __init__(self, reranker) -> None:
        self._reranker = reranker
        self._scores: dict[tuple[str, str], float] = {}

    def scores(self, query: str, texts: list[str]) -> list[float]:
        new = [text for text in dict.fromkeys(texts) if (query, text) not in self._scores]
        if new:
            for text, value in zip(new, self._reranker.scores(query, new), strict=True):
                self._scores[query, text] = value
        return [self._scores[query, text] for text in texts]


async def rewrite_all(texts: set[str]) -> dict[str, list[str]]:
    """Asks the model for rewrites, or reads them from disk if an earlier run saved them."""
    llm = SavedLLM(build_llm(Settings()), SAVED)

    async def one(text: str) -> tuple[str, list[str]]:
        rewritten, _ = await llm.generate(prompts.REWRITE, text, SearchQueries)
        return text, [text, *rewritten.queries[:3]]

    return dict(await asyncio.gather(*(one(text) for text in sorted(texts))))


def evaluate(
    contracts: list[cuad_data.CuadContract],
    variants: list[str],
    kinds: list[str],
    rewrites: dict[str, list[str]],
) -> dict:
    """Indexes one batch and returns {(query kind, variant, metric): [scores per contract]}."""
    index = build_index(Settings(model_threads=THREADS), in_memory=True)
    index._reranker = CachedReranker(index._reranker)
    results = defaultdict(list)
    for number, contract in enumerate(contracts):
        key = str(number)
        chunks = chunk_pages([contract.text], key)
        index.add(Contract(id=key, title=contract.title, pages=1, chunks=len(chunks)), chunks)
    for number, contract in enumerate(contracts):
        key = str(number)
        spans = cuad_data.chunk_spans(contract.text, chunk_pages([contract.text], key))
        for kind in kinds:
            for name in variants:
                mode, rerank, k = VARIANTS[name]
                rows = []
                for label in contract.labels:
                    text = getattr(label, kind)
                    queries = [text] if k is None else rewrites[text]
                    found = index.search_many(key, queries, max(TOPS), mode, rerank, k or 0)
                    rows.append(score([spans[chunk.index] for chunk in found], label))
                for metric in METRICS:
                    results[kind, name, metric].append([row[metric] for row in rows])
    return dict(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--contracts", type=int, default=30)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=SINGLE)
    parser.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
    parser.add_argument("--skip", type=int, default=0, help="Leave out the first N contracts")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()

    started = time.perf_counter()
    loaded = cuad_data.load(args.split, args.skip + args.contracts)[args.skip :]
    contracts = [c for c in loaded if c.labels]
    rewrites = {}
    if any(VARIANTS[name][2] is not None for name in args.variants):
        texts = {getattr(x, kind) for c in contracts for x in c.labels for kind in args.kinds}
        rewrites = asyncio.run(rewrite_all(texts))
    # The batch size is fixed, so BM25 statistics do not depend on the number of jobs.
    batches = [contracts[i : i + BATCH] for i in range(0, len(contracts), BATCH)]
    results = defaultdict(list)
    with ProcessPoolExecutor(args.jobs) as pool:
        work = partial(evaluate, variants=args.variants, kinds=args.kinds, rewrites=rewrites)
        for part in pool.map(work, batches):
            for key, value in part.items():
                results[key] += value

    labels = sum(len(contract.labels) for contract in contracts)
    print(f"{args.split}: {len(contracts)} contracts, {labels} labelled topics, ", end="")
    print(f"{time.perf_counter() - started:.0f} s")
    base = args.variants[0]
    for kind in args.kinds:
        print(f"\nQuery: CUAD {kind}\n")
        print(f"| Search | {' | '.join(METRICS)} | recall@10 vs {base} (95% interval) |")
        print("|---" * (len(METRICS) + 2) + "|")
        for name in args.variants:
            cells = [f"{mean(v for g in results[kind, name, m] for v in g):.2f}" for m in METRICS]
            delta, low, high = difference(
                results[kind, name, "recall@10"], results[kind, base, "recall@10"]
            )
            versus = "" if name == base else f"{delta:+.3f} ({low:+.3f} to {high:+.3f})"
            print(f"| {name} | {' | '.join(cells)} | {versus} |")


if __name__ == "__main__":
    main()
