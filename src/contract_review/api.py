import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import anthropic
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .config import Settings
from .graph import ContractAgent
from .index import ContractIndex, build_index
from .llm import LLM, LLMError, build_llm
from .models import Answer, Contract, ReviewReport
from .parsing import UnreadableDocument
from .service import ingest, load_playbook

log = logging.getLogger(__name__)


class ReviewRequest(BaseModel):
    our_party: str = Field(min_length=1, max_length=200, examples=["Halden Logistics GmbH"])
    rules: list[str] | None = Field(None, description="Playbook rule ids. Default: all rules")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2_000)


def create_app(
    settings: Settings | None = None,
    index: ContractIndex | None = None,
    llm: LLM | None = None,
) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.index = index or await asyncio.to_thread(build_index, settings)
        app.state.agent = ContractAgent(
            app.state.index,
            llm or build_llm(settings),
            settings.top_k,
            rewrite=settings.rewrite_questions,
        )
        app.state.playbook = load_playbook()
        yield
        if index is None:
            app.state.index.close()

    app = FastAPI(title="Contract Review Agent", version="0.1.0", lifespan=lifespan)

    async def find(contract_id: str) -> Contract:
        found = await asyncio.to_thread(app.state.index.contracts, contract_id)
        if not found:
            raise HTTPException(404, "Contract not found")
        return found[0]

    @app.exception_handler(LLMError)
    async def llm_failed(_: Request, error: LLMError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, 502)

    @app.exception_handler(anthropic.AnthropicError)
    async def claude_failed(_: Request, error: anthropic.AnthropicError) -> JSONResponse:
        log.error("Claude API error: %s", error)
        if isinstance(error, anthropic.RateLimitError):
            return JSONResponse({"detail": "Rate limited by the Claude API. Try later"}, 503)
        if isinstance(error, anthropic.AuthenticationError | anthropic.PermissionDeniedError):
            return JSONResponse({"detail": "The Claude API rejected the credentials"}, 502)
        return JSONResponse({"detail": "The Claude API request failed"}, 502)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/contracts")
    async def list_contracts() -> list[Contract]:
        return await asyncio.to_thread(app.state.index.contracts)

    @app.post("/contracts", status_code=201)
    async def upload_contract(file: UploadFile) -> Contract:
        name = file.filename or ""
        if not name.lower().endswith((".pdf", ".txt")):
            raise HTTPException(415, "Upload a .pdf or .txt file")
        limit = settings.max_upload_mb * 1024 * 1024
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"The file is larger than {settings.max_upload_mb} MB")
        try:
            return await asyncio.to_thread(ingest, app.state.index, data, name)
        except UnreadableDocument as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/contracts/{contract_id}/review")
    async def review(contract_id: str, body: ReviewRequest) -> ReviewReport:
        await find(contract_id)
        rules = app.state.playbook
        if body.rules is not None:
            unknown = set(body.rules) - {rule.id for rule in rules}
            if unknown or not body.rules:
                raise HTTPException(422, f"Unknown or empty rules: {sorted(unknown)}")
            rules = [rule for rule in rules if rule.id in body.rules]
        return await app.state.agent.review(contract_id, body.our_party, rules)

    @app.post("/contracts/{contract_id}/ask")
    async def ask(contract_id: str, body: AskRequest) -> Answer:
        await find(contract_id)
        return await app.state.agent.ask(contract_id, body.question)

    return app
