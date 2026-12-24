import json

import httpx
import pytest
from google.genai import types

from contract_review.config import Settings
from contract_review.llm import ClaudeLLM, GeminiLLM, LLMError, build_llm
from contract_review.models import DraftAnswer

DRAFT = {"answerable": True, "answer": "Yes", "citations": [], "better_query": None}


def gemini(reason="STOP", text=None, status=200, rpm=6000, message="per day limit", failures=99):
    sent = []

    def handler(request):
        sent.append((request, json.loads(request.content)))
        if status != 200 and len(sent) <= failures:
            error = {"code": status, "message": message, "status": "RESOURCE_EXHAUSTED"}
            return httpx.Response(status, json={"error": error})
        body = {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": text or json.dumps(DRAFT)}]},
                    "finishReason": reason,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 12,
                "candidatesTokenCount": 3,
                "thoughtsTokenCount": 4,
            },
        }
        return httpx.Response(200, json=body)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    settings = Settings(
        _env_file=None, llm_provider="gemini", gemini_requests_per_minute=rpm, GEMINI_API_KEY="test"
    )
    return GeminiLLM(settings, types.HttpOptions(httpx_async_client=client)), sent


async def test_request_and_parsed_result():
    llm, sent = gemini()
    result, usage = await llm.generate("system", "prompt", DraftAnswer)
    assert result == DraftAnswer(**DRAFT)
    assert (usage.input_tokens, usage.output_tokens, usage.calls) == (12, 7, 1)
    request, body = sent[0]
    assert llm.model in str(request.url)
    assert "test" not in str(request.url)  # the key belongs in a header
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert "answerable" in json.dumps(body["generationConfig"]["responseJsonSchema"])


@pytest.mark.parametrize(
    "case", [{"reason": "SAFETY"}, {"reason": "MAX_TOKENS"}, {"text": '{"answer'}, {"status": 429}]
)
async def test_unusable_responses_raise(case):
    llm, _ = gemini(**case)
    with pytest.raises(LLMError):
        await llm.generate("system", "prompt", DraftAnswer)


async def test_requests_are_spaced_out(monkeypatch):
    waits = []

    async def sleep(seconds):
        waits.append(round(seconds))

    monkeypatch.setattr("contract_review.llm.asyncio.sleep", sleep)
    llm, _ = gemini(rpm=6)
    for _ in range(3):
        await llm.generate("system", "prompt", DraftAnswer)
    assert waits == [0, 10, 20]


@pytest.mark.parametrize("key", [None, ""])
def test_missing_key_is_explained(key, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = Settings(_env_file=None, llm_provider="gemini", GEMINI_API_KEY=key)
    with pytest.raises(LLMError, match=".env"):
        build_llm(settings)


def test_claude_stays_the_default(settings):
    assert isinstance(build_llm(settings), ClaudeLLM)


def test_key_never_shows_up_in_printed_settings():
    assert "secret-value" not in repr(Settings(_env_file=None, GEMINI_API_KEY="secret-value"))


async def test_daily_quota_stops_all_further_requests():
    llm, sent = gemini(status=429)
    for _ in range(3):
        with pytest.raises(LLMError, match="daily"):
            await llm.generate("system", "prompt", DraftAnswer)
    assert len(sent) == 1


async def test_minute_limit_waits_as_long_as_asked(monkeypatch):
    waits = []

    async def sleep(seconds):
        waits.append(round(seconds))

    monkeypatch.setattr("contract_review.llm.asyncio.sleep", sleep)
    llm, sent = gemini(status=429, message="per minute limit. Please retry in 41.5s.", failures=1)
    await llm.generate("system", "prompt", DraftAnswer)
    assert len(sent) == 2
    assert waits[-1] in (42, 43)
