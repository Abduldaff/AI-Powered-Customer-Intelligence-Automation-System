from fastapi.testclient import TestClient

from app.database.session import init_db
from app.main import app

init_db()
client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_extract_endpoint():
    response = client.post("/extract", json={"message": "Order ORD-555666 amount $10.00"})
    assert response.status_code == 200
    body = response.json()
    assert body["order_id"] == "ORD-555666"


def test_assistant_returns_static_and_dynamic_analytics_answers(monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.intelligence.generate_ollama_text",
        lambda system, user: (
            "Here is the dynamically phrased summary." if system and user else ""
        ),
    )

    response = client.post(
        "/assistant",
        json={"message": "Show the workspace analytics overview"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["static_answer"].startswith("The current workspace contains ")
    assert body["dynamic_answer"] == "Here is the dynamically phrased summary."
    assert body["answer"] == body["dynamic_answer"]


def test_assistant_keeps_static_answer_when_ollama_fails(monkeypatch):
    def unavailable(system, user):
        assert system and user
        raise RuntimeError("local model is unavailable")

    monkeypatch.setattr(
        "app.api.routes.intelligence.generate_ollama_text",
        unavailable,
    )

    response = client.post(
        "/assistant",
        json={"message": "Show the workspace analytics overview"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == body["static_answer"]
    assert body["dynamic_answer"] is None
    assert "local model is unavailable" in body["dynamic_error"]
