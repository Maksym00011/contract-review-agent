import asyncio
import re
import time
from typing import Protocol, TypeVar

import anthropic
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from .config import Settings
from .models import Usage

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The model could not give a usable answer."""


class LLM(Protocol):
    model: str

    async def generate(self, system: str, prompt: str, schema: type[T]) -> tuple[T, Usage]: ...


class ClaudeLLM:
    def __init__(self, settings: Settings, client: anthropic.AsyncAnthropic | None = None) -> None:
        # The SDK finds credentials itself: ANTHROPIC_API_KEY or an `ant auth login` profile.
        self._client = client or anthropic.AsyncAnthropic()
        self._settings = settings
        self.model = settings.llm_model
        self._slots = asyncio.Semaphore(settings.llm_concurrency)

    async def generate(self, system: str, prompt: str, schema: type[T]) -> tuple[T, Usage]:
        settings = self._settings
        extra = {}
        if "haiku" not in settings.llm_model:
            # If a safety classifier declines, the API retries on a recommended model.
            extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        try:
            async with self._slots:
                response = await self._client.beta.messages.parse(
                    model=settings.llm_model,
                    max_tokens=settings.llm_max_tokens,
                    thinking={"type": "adaptive"},
                    output_config={"effort": settings.llm_effort},
                    output_format=schema,
                    system=system,
                    messages=[{"role": "user", "content": prompt}],
                    **extra,
                )
        except ValidationError as error:
            # The SDK validates before we can look at stop_reason, e.g. on a cut-off answer.
            raise LLMError("The model returned incomplete or invalid JSON") from error
        except TypeError as error:
            # This is how the SDK reports that it found no credentials at all.
            if "authentication method" not in str(error):
                raise
            raise LLMError(
                "No Claude API credentials. Run `ant auth login` or set ANTHROPIC_API_KEY"
            ) from error
        if response.stop_reason == "refusal":
            raise LLMError("The model declined this request")
        if response.stop_reason == "max_tokens":
            raise LLMError("The answer was cut off. Raise CR_LLM_MAX_TOKENS")
        if response.parsed_output is None:
            raise LLMError(f"No structured output (stop reason: {response.stop_reason})")
        usage = Usage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            calls=1,
        )
        return response.parsed_output, usage


RATE_LIMIT_ATTEMPTS = 4


class GeminiLLM:
    def __init__(self, settings: Settings, http_options: types.HttpOptions | None = None) -> None:
        if settings.gemini_api_key is None or not settings.gemini_api_key.get_secret_value():
            raise LLMError("No Gemini API key. Set GEMINI_API_KEY in .env")
        options = http_options or types.HttpOptions(
            timeout=300_000,  # milliseconds
            # 429 is handled below, because the daily limit is not worth retrying.
            retry_options=types.HttpRetryOptions(
                attempts=4, initial_delay=5, max_delay=60, http_status_codes=[500, 502, 503, 504]
            ),
        )
        self._client = genai.Client(
            api_key=settings.gemini_api_key.get_secret_value(), http_options=options
        )
        self.model = settings.gemini_model
        self._max_tokens = settings.llm_max_tokens
        self._interval = 60 / settings.gemini_requests_per_minute
        self._next_start = 0.0
        self._used_up: str | None = None

    async def _wait_for_turn(self) -> None:
        """Spaces requests evenly, because the free tier allows only a few per minute."""
        now = time.monotonic()
        start = max(now, self._next_start)
        self._next_start = start + self._interval
        await asyncio.sleep(start - now)

    async def _request(
        self, prompt: str, config: types.GenerateContentConfig
    ) -> types.GenerateContentResponse:
        for attempt in range(1, RATE_LIMIT_ATTEMPTS + 1):
            await self._wait_for_turn()
            if self._used_up:
                raise LLMError(self._used_up)
            try:
                return await self._client.aio.models.generate_content(
                    model=self.model, contents=prompt, config=config
                )
            except errors.APIError as error:
                message = str(error.message)
                if error.code == 429 and "per day" in message:
                    self._used_up = f"The daily Gemini quota for {self.model} is used up"
                    raise LLMError(self._used_up) from error
                if error.code != 429 or attempt == RATE_LIMIT_ATTEMPTS:
                    raise LLMError(f"Gemini API error {error.code}: {message[:200]}") from error
                hint = re.search(r"retry in ([\d.]+)s", message)
                self._next_start = time.monotonic() + (float(hint[1]) if hint else 30) + 1
        raise AssertionError("unreachable")

    async def generate(self, system: str, prompt: str, schema: type[T]) -> tuple[T, Usage]:
        config = types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=self._max_tokens,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
        )
        response = await self._request(prompt, config)
        reason = response.candidates[0].finish_reason if response.candidates else None
        if reason == types.FinishReason.MAX_TOKENS:
            raise LLMError("The answer was cut off. Raise CR_LLM_MAX_TOKENS")
        if reason != types.FinishReason.STOP or not response.text:
            raise LLMError(f"Gemini gave no answer (reason: {reason})")
        try:
            result = schema.model_validate_json(response.text)
        except ValidationError as error:
            raise LLMError("The model returned incomplete or invalid JSON") from error
        meta = response.usage_metadata or types.GenerateContentResponseUsageMetadata()
        usage = Usage(
            input_tokens=meta.prompt_token_count or 0,
            # Thinking is billed as output.
            output_tokens=(meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0),
            calls=1,
        )
        return result, usage


def build_llm(settings: Settings) -> LLM:
    return GeminiLLM(settings) if settings.llm_provider == "gemini" else ClaudeLLM(settings)
