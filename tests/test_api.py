import importlib
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from src.database import database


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
    assert client.get("/api/v1/conversations/999").status_code == 404
