import pytest
from fastapi.testclient import TestClient

from conftest import SAMPLES, FakeLLM
from contract_review.api import create_app
from contract_review.llm import LLMError
from contract_review.models import DraftAnswer, RuleAssessment


def reply(prompt, n):
    if "Question:" in prompt:
        return DraftAnswer(answerable=False, answer="", citations=[], better_query=None)
    return RuleAssessment(
        status="missing", severity="low", explanation="-", suggested_change=None, citations=[]
    )


@pytest.fixture
def client(settings, index):
    with TestClient(create_app(settings, index, FakeLLM(reply))) as client:
        yield client


def upload(client, name="saas_agreement.txt", data=None):
    data = data or (SAMPLES / "saas_agreement.txt").read_bytes()
    return client.post("/contracts", files={"file": (name, data)})


def test_upload_list_review_and_ask(client):
    created = upload(client)
    assert created.status_code == 201
    contract = created.json()
    assert client.get("/contracts").json() == [contract]

    url = f"/contracts/{contract['id']}"
    body = {"our_party": "Customer", "rules": ["insurance"]}
    report = client.post(f"{url}/review", json=body).json()
    assert report["counts"] == {"missing": 1}
    answer = client.post(f"{url}/ask", json={"question": "Is there insurance?"}).json()
    assert answer["answered"] is False


def test_bad_requests(client, settings):
    assert upload(client, "a.docx").status_code == 415
    assert upload(client, "a.pdf", b"nope").status_code == 422
    settings.max_upload_mb = 0
    assert upload(client).status_code == 413
    assert client.post("/contracts/nope/ask", json={"question": "Hello?"}).status_code == 404


@pytest.mark.parametrize("rules", [["nope"], []])
def test_unknown_or_empty_rules(client, rules):
    contract_id = upload(client).json()["id"]
    body = {"our_party": "Customer", "rules": rules}
    assert client.post(f"/contracts/{contract_id}/review", json=body).status_code == 422


def test_model_failure_is_a_502(settings, index):
    def fail(prompt, n):
        raise LLMError("The model declined this request")

    with TestClient(create_app(settings, index, FakeLLM(fail))) as client:
        contract_id = upload(client).json()["id"]
        response = client.post(f"/contracts/{contract_id}/ask", json={"question": "Why so?"})
    assert response.status_code == 502
    assert response.json() == {"detail": "The model declined this request"}
