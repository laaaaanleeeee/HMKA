import importlib
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from src.database import database
from src.database.models import Message


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Start the API with a brand-new database and a fake pipeline."""
    engine = create_engine(
        f"sqlite:///{tmp_path / 'chat.db'}",
        connect_args={"check_same_thread": False},
    )
    original_engine = database.engine
    monkeypatch.setattr(database, "engine", engine)
    database.SessionLocal.configure(bind=engine)

    pipeline = SimpleNamespace(
        run=lambda query, history: {"answer": "Trả lời", "results": []}
    )
    monkeypatch.setitem(
        sys.modules,
        "src.api.dependencies",
        SimpleNamespace(create_rag_pipeline=lambda: pipeline),
    )
    monkeypatch.delitem(sys.modules, "src.api.main", raising=False)
    main = importlib.import_module("src.api.main")

    yield TestClient(main.app)

    database.SessionLocal.configure(bind=original_engine)
    engine.dispose()
    sys.modules.pop("src.api.main", None)


def test_first_chat_works_on_a_new_database(client):
    response = client.post("/api/v1/chat", json={"query": "Arcoxia là gì?"})
    assert response.status_code == 200

    conversation_id = response.json()["conversation_id"]
    history = client.get(f"/api/v1/conversations/{conversation_id}").json()

    assert [item["role"] for item in history["messages"]] == [
        "user",
        "assistant",
    ]


def test_unknown_conversation_returns_404(client):
    unknown = "00000000-0000-4000-8000-000000000000"
    assert client.get(f"/api/v1/conversations/{unknown}").status_code == 404


def test_conversations_cannot_be_opened_by_counting(client):
    ids = {
        client.post("/api/v1/chat", json={"query": "Xin chào"}).json()[
            "conversation_id"
        ]
        for _ in range(2)
    }

    assert all(len(conversation_id) == 36 for conversation_id in ids)
    assert len(ids) == 2
    assert client.get("/api/v1/conversations/1").status_code == 422


def test_conversation_continues_with_its_id(client):
    first = client.post("/api/v1/chat", json={"query": "Một"}).json()
    second = client.post(
        "/api/v1/chat",
        json={"query": "Hai", "conversation_id": first["conversation_id"]},
    ).json()
    history = client.get(
        f"/api/v1/conversations/{first['conversation_id']}"
    ).json()

    assert second["conversation_id"] == first["conversation_id"]
    assert len(history["messages"]) == 4


def test_times_are_utc_and_in_order(client):
    conversation_id = client.post(
        "/api/v1/chat", json={"query": "Xin chào"}
    ).json()["conversation_id"]
    history = client.get(f"/api/v1/conversations/{conversation_id}").json()

    created = datetime.fromisoformat(history["created_at"])
    updated = datetime.fromisoformat(history["updated_at"])

    assert created.utcoffset() == timedelta(0)
    assert created <= updated
    assert abs(datetime.now(timezone.utc) - updated) < timedelta(minutes=1)


def test_deleted_conversation_is_gone(client):
    conversation_id = client.post(
        "/api/v1/chat", json={"query": "Xin chào"}
    ).json()["conversation_id"]
    url = f"/api/v1/conversations/{conversation_id}"

    assert client.delete(url).status_code == 204
    assert client.get(url).status_code == 404
    assert client.delete(url).status_code == 404

    with database.SessionLocal() as session:
        assert session.query(Message).count() == 0


def test_chat_page_is_served_without_hiding_the_api(client):
    page = client.get("/")

    assert page.status_code == 200
    assert "Tra cứu thông tin thuốc" in page.text
    assert client.get("/app.js").status_code == 200
    assert client.get("/style.css").status_code == 200
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/docs").status_code == 200


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_blank_question_is_rejected(client, query):
    assert client.post("/api/v1/chat", json={"query": query}).status_code == 422


def test_spaces_around_a_question_are_removed(client):
    response = client.post("/api/v1/chat", json={"query": "  Arcoxia?  "})
    history = client.get(
        f"/api/v1/conversations/{response.json()['conversation_id']}"
    ).json()

    assert history["messages"][0]["content"] == "Arcoxia?"
