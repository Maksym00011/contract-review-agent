import json

import anthropic
import httpx2
import pytest

from contract_review.llm import ClaudeLLM, LLMError
from contract_review.models import DraftAnswer

DRAFT = {"answerable": True, "answer": "Yes", "citations": [], "better_query": None}


def llm_with(settings, stop_reason="end_turn", text=None):
    sent = []

    def handler(request):
        sent.append((request, json.loads(request.content)))
        content = [{"type": "text", "text": text or json.dumps(DRAFT)}]
        body = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": settings.llm_model,
            "content": [] if stop_reason == "refusal" else content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 12, "output_tokens": 3},
        }
        return httpx2.Response(200, json=body)

    http = anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler))
    client = anthropic.AsyncAnthropic(api_key="test", http_client=http)
    return ClaudeLLM(settings, client), sent


async def test_request_shape_and_parsed_result(settings):
    llm, sent = llm_with(settings)
    result, usage = await llm.generate("system", "prompt", DraftAnswer)
    assert result == DraftAnswer(**DRAFT)
    assert (usage.input_tokens, usage.output_tokens, usage.calls) == (12, 3, 1)
    request, body = sent[0]
    assert body["model"] == "claude-opus-5-5"
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"]["effort"] == "medium"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in request.headers["anthropic-beta"]
    assert not {"temperature", "top_p", "top_k", "tool_choice"} & body.keys()


async def test_haiku_gets_no_server_side_fallback(settings):
    settings.llm_model = "claude-haiku-5-5"
    llm, sent = llm_with(settings)
    await llm.generate("system", "prompt", DraftAnswer)
    assert "fallbacks" not in sent[0][1]


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
async def test_unusable_responses_raise(settings, stop_reason):
    llm, _ = llm_with(settings, stop_reason)
    with pytest.raises(LLMError):
        await llm.generate("system", "prompt", DraftAnswer)


async def test_cut_off_json_is_an_llm_error(settings):
    llm, _ = llm_with(settings, "max_tokens", '{"answerable": tr')
    with pytest.raises(LLMError):
        await llm.generate("system", "prompt", DraftAnswer)


async def test_missing_credentials_are_explained(settings, monkeypatch, tmp_path):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    with pytest.raises(LLMError, match="ant auth login"):
        await ClaudeLLM(settings).generate("system", "prompt", DraftAnswer)
