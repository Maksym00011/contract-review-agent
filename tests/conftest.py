from pathlib import Path

import pytest

from contract_review.config import Settings
from contract_review.index import build_index
from contract_review.models import SearchQueries, Usage
from contract_review.service import ingest

SAMPLES = Path(__file__).parent.parent / "samples"


class FakeLLM:
    """Replies with whatever `reply(prompt, call_number)` returns, and records the prompts."""

    model = "fake"

    def __init__(self, reply):
        self.reply = reply
        self.prompts: list[str] = []
        self.rewrites = SearchQueries(queries=["customer liability"])

    async def generate(self, system, prompt, schema):
        if schema is SearchQueries:
            return self.rewrites, Usage(input_tokens=5, output_tokens=5, calls=1)
        self.prompts.append(prompt)
        result = self.reply(prompt, len(self.prompts))
        assert isinstance(result, schema)
        return result, Usage(input_tokens=100, output_tokens=10, calls=1)


@pytest.fixture
def settings():
    return Settings(_env_file=None, embedder="offline")


@pytest.fixture
def index(settings):
    index = build_index(settings, in_memory=True)
    yield index
    index.close()


@pytest.fixture
def saas(index):
    return ingest(index, (SAMPLES / "saas_agreement.txt").read_bytes(), "saas_agreement.txt")


@pytest.fixture
def consulting(index):
    path = SAMPLES / "consulting_agreement.txt"
    return ingest(index, path.read_bytes(), path.name)
