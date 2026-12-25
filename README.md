# Contract Review Agent

Upload a contract and get two things: a risk review against your own playbook, and answers to
questions about it. Every statement comes with a quote, a clause number and a page, and the code
checks that the quote really is in the document. Answers that cannot be backed up are withheld.

This is a review aid, not legal advice.

## How it works

```mermaid
flowchart LR
  U[PDF or TXT] --> P[Split into clauses] --> Q[(Qdrant<br/>dense + BM25)]
  Q --> R[RRF fusion, reranking] --> A[Claude, structured output]
  A --> V{Quotes found<br/>word for word?}
  V -- no, retry once --> A
  V -- still no --> H[Human review<br/>or no answer]
  V -- yes --> F[Finding or answer<br/>with clause and page]
```

- **Review:** LangGraph runs one branch per playbook rule. If a topic looks missing, the agent
  searches three times as many clauses before it says so.
- **Questions:** the model rewrites the question in contract language, and the agent searches
  with every version. If that search does not find the answer, the agent rewrites the query and
  searches once more.
- **Quote checks are plain code**, not another model call: see `citations.py`.
- **Uploaded text is untrusted.** The prompt treats it as evidence, never as instructions.

## Run it

Needs Python 3.11+ and access to the Claude API: `ant auth login`, or set `ANTHROPIC_API_KEY`.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/uvicorn --factory contract_review.api:create_app
```

To use Gemini instead, copy `.env.example` to `.env`, set `CR_LLM_PROVIDER=gemini` and add
`GEMINI_API_KEY`. On Gemini's free tier Google may use what you send to improve its products, so
do not upload confidential contracts there.

Open http://127.0.0.1:8000/docs. Qdrant runs embedded, with its data in `.data/`. The first start
downloads the embedding and reranking models (about 150 MB) into `.data/models`. To run with a Qdrant server
instead, use `docker compose up --build` with `ANTHROPIC_API_KEY` set.

| Request | Purpose |
|---|---|
| `POST /contracts` | Upload a PDF or TXT file |
| `GET /contracts` | List uploaded contracts |
| `POST /contracts/{id}/review` | `{"our_party": "Halden Logistics GmbH"}` |
| `POST /contracts/{id}/ask` | `{"question": "Can we terminate early?"}` |

Edit `src/contract_review/playbook.yaml` to change what is reviewed. Settings are in
`.env.example` and `config.py`.

## Quality checks

```bash
.venv/bin/pytest
.venv/bin/python evals/run.py retrieval --embedder offline   # free, runs in CI
.venv/bin/python evals/run.py retrieval                      # free, local models, also in CI
.venv/bin/python evals/run.py answers                        # calls the model, may cost money
.venv/bin/python evals/run.py review                         # calls the model, may cost money
```

`retrieval` compares dense, BM25, hybrid and reranked search on two sets: questions, and
the playbook queries the review uses. `answers` measures whether the
agent answers only when it should, whether facts and clauses are right, and faithfulness.
`review` compares findings with the expected status. Each fails if a metric drops below
`evals/thresholds.yaml`.

The sample set is small: 28 questions (3 with no answer in the contract) and 16 rule checks on two fictional contracts. It catches
regressions but does not prove quality on real contracts. For search, see the next section.

## Search results on real contracts

Measured on [CUAD v1](https://zenodo.org/records/4595826): 510 commercial contracts in which
lawyers marked the relevant passages. Companies are split between a development and a test set,
so similar contracts never appear in both. The settings were chosen on 28 development contracts.
The table shows the single run on 40 test contracts (373 labelled topics, 2026-12-22).

*Recall* is the share of marked passages found in the top 5 or 10 clauses. The queries come from
CUAD itself: the category name ("Cap On Liability"), which resembles our playbook queries, and
the lawyers' question about it.

| Search | Category: recall@5 | recall@10 | Question: recall@5 | recall@10 |
|---|---|---|---|---|
| dense | 0.67 | 0.79 | 0.62 | 0.76 |
| hybrid | 0.73 | 0.82 | **0.71** | 0.81 |
| hybrid + rerank (default) | **0.77** | **0.84** | 0.66 | 0.81 |

- **Hybrid search beats dense search** for both kinds of query: +0.06 and +0.09 recall@5, with
  95% intervals that exclude zero. Reranking adds more for keyword queries but not for questions.
- **The agent reads 10 clauses, not 5.** That finds 7 to 15 points more of the marked passages
  for about twice the excerpt tokens.
- **About one marked passage in six is still missed** at the default settings, so a finding of
  "missing" needs a human check.
- **Fictional samples pointed the other way.** On the two contracts in `samples/`, dense search
  alone looked best (MRR 0.86 against 0.78), because they are short and simple. They now serve
  only as a fast regression check in CI.
- **Real contracts exposed a parser bug.** The first version found no clause numbers in 51% of
  development contracts. After the fix it is 9%, and 4% on the test set. Most of the rest are
  short documents without numbering.

### Rewriting questions

People ask "Can we walk away?", contracts say "terminate for convenience". So the agent first asks
the model for three formal rewrites, searches with the question and all rewrites, and merges the
results. Measured with the CUAD questions and `gemini-3.5-flash-lite` rewrites, on 30 test
contracts not used before (335 labelled topics, 2026-12-24):

| Search | recall@5 | recall@10 | MRR |
|---|---|---|---|
| question only | 0.61 | 0.72 | 0.58 |
| question + 3 rewrites (default) | **0.70** | **0.79** | **0.67** |

The gain in recall@10 is +0.067 (95% interval +0.039 to +0.099). It costs one more short model
call per question. Reviews do not use it, because playbook queries are already worded formally.
Turn it off with `CR_REWRITE_QUESTIONS=false`.

To repeat it (106 MB download; a run takes two to three minutes on a laptop):

```bash
mkdir -p .data/cuad/v1 && curl -L -o .data/cuad/CUAD_v1.zip "https://zenodo.org/api/records/4595826/files/CUAD_v1.zip/content"
unzip .data/cuad/CUAD_v1.zip CUAD_v1/CUAD_v1.json -d .data/cuad/v1
.venv/bin/python evals/cuad.py
```

CUAD is by The Atticus Project, licensed CC BY 4.0. It is not included in this repository.

## Answers and reviews

Measured on 2026-12-22 (reviews) and 2026-12-24 (answers) with `gemini-3.5-flash-lite` on the two fictional sample contracts.
Claude, the default provider, has not been measured yet.

| Check | Result |
|---|---|
| Review status matches the expected one | 15 of 16 |
| Answers when it should, declines when the contract is silent | 28 of 28 |
| Answer has the right facts and cites the right clause | 25 of 25 |
| Faithfulness to the cited clauses, judged by the same model | 0.98 |

- **Rewriting fixed a wrong answer.** Asked "Can we walk away without giving a reason?", the
  first version said yes and cited the non-renewal clause, because search had missed clause 5.2,
  which denies the customer that right. This case prompted the change, so 25 of 25 is not
  independent evidence. The CUAD result above is.
- **A verified quote is not proof of a right answer.** It shows that the text exists, not that it
  is the clause that settles the question.
- **The one review mismatch is debatable.** The agent flagged the consulting agreement because
  its liability cap does not cover indemnities. The playbook says "never unlimited", so its
  reading may be better than the expected label.
- **The grader was corrected after the first run,** using the same saved answers. It had not
  recognised numbers written as words, had required two facts nobody asked for, and had judged
  against short quotes instead of whole clauses. Before that, facts scored 0.80 and
  faithfulness 0.88; after it, both scored 0.96, still without rewriting.

Model answers are saved in `evals/results/saved`, so a run stopped by a quota can continue.

## Limits

- Scanned PDFs need OCR first.
- Clause detection handles decimal numbers, "Section 1.01" and "Article IV". Other contracts are
  split by length. CUAD was tested as plain text, so PDF layouts may add errors.
- The default search models are English-only.
- There is no login. Do not expose the API to a network as it is.
- The Docker setup has not been tested yet.

## License

[MIT](LICENSE)
