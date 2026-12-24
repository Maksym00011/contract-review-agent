from importlib.resources import files
from pathlib import Path

import yaml

from .index import ContractIndex
from .models import Contract, Rule
from .parsing import chunk_pages, contract_id, read_pages


def load_playbook(path: Path | None = None) -> list[Rule]:
    source = path or files("contract_review").joinpath("playbook.yaml")
    return [Rule(**rule) for rule in yaml.safe_load(source.read_text("utf-8"))["rules"]]


def ingest(index: ContractIndex, data: bytes, filename: str) -> Contract:
    pages = read_pages(data, filename)
    identifier = contract_id(data)
    chunks = chunk_pages(pages, identifier)
    title = Path(filename).stem
    contract = Contract(id=identifier, title=title, pages=len(pages), chunks=len(chunks))
    index.add(contract, chunks)
    return contract
