from conftest import SAMPLES
from contract_review.index import bm25_query, tokenize
from contract_review.service import ingest


def test_search_never_leaks_other_contracts(index, saas, consulting):
    for mode in ("dense", "sparse", "hybrid"):
        found = index.search(consulting.id, "liability fees termination", 20, mode)
        assert found and {chunk.contract_id for chunk in found} == {consulting.id}


def test_exact_terms_rank_first(index, saas):
    assert index.search(saas.id, "scheduled maintenance availability", 3)[0].clause == "2.2"


def test_reranker_decides_the_final_order(index, saas):
    class PreferDelaware:
        def scores(self, query, texts):
            return [float("exclusive jurisdiction" in text) for text in texts]

    index._reranker = PreferDelaware()
    assert index.search(saas.id, "courts law agreement", 1)[0].clause == "12.2"


def test_uploading_twice_does_not_duplicate(index, saas):
    before = index.search(saas.id, "fees", 50)
    again = ingest(index, (SAMPLES / "saas_agreement.txt").read_bytes(), "saas_agreement.txt")
    assert again == saas
    assert index.contracts() == [saas]
    assert len(index.search(saas.id, "fees", 50)) == len(before)


def test_default_mode_comes_from_settings(settings, saas):
    from contract_review.index import build_index
    from contract_review.service import ingest as add

    settings.search_mode = "sparse"
    sparse_only = build_index(settings, in_memory=True)
    add(sparse_only, (SAMPLES / "saas_agreement.txt").read_bytes(), "saas_agreement.txt")
    assert sparse_only.search(saas.id, "what is it?", 3) == []
    sparse_only.close()


def test_query_without_searchable_words(index, saas):
    assert bm25_query("what is it?").indices == []
    assert index.search(saas.id, "what is it?", 3, "sparse") == []


def test_tokenizer_joins_word_forms_and_handles_cyrillic():
    assert tokenize("renewal fees") == tokenize("Renewal FEE")
    assert tokenize("Договір діє") == ["договір", "діє"]


def test_search_many_rewards_agreement_and_has_no_duplicates(index, saas):
    queries = ["courts jurisdiction Delaware", "exclusive jurisdiction dispute"]
    found = index.search_many(saas.id, queries, 5)
    assert found[0].clause == "12.2"
    assert len({chunk.index for chunk in found}) == len(found) == 5
