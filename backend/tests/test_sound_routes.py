"""Tests for the /sound (music & SFX) routes and model registry."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend import models
from backend.backends import SOUND_ENGINES, get_all_model_configs, get_model_config
from backend.database import Base, SoundGeneration, get_db
from backend.routes import sound as sound_routes


@pytest.fixture
def db_session(tmp_path):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture
def client(db_session, monkeypatch):
    enqueued = []

    def fake_enqueue(generation_id, coro):
        enqueued.append(generation_id)
        coro.close()

    monkeypatch.setattr(sound_routes, "enqueue_generation", fake_enqueue)
    monkeypatch.setattr(sound_routes, "get_sound_backend_for_engine", lambda engine: _FakeBackend())

    app = FastAPI()
    app.include_router(sound_routes.router)
    app.dependency_overrides[get_db] = lambda: db_session
    with TestClient(app) as c:
        c.enqueued = enqueued
        yield c


class _FakeBackend:
    def __init__(self):
        self.loaded = False

    def _is_model_cached(self, model_size=None):
        return True

    def is_loaded(self):
        return self.loaded


def test_sound_models_registered_with_licences():
    names = {cfg.model_name for cfg in get_all_model_configs()}
    assert {"musicgen-small", "musicgen-melody", "stable-audio-3-small-sfx"} <= names
    assert SOUND_ENGINES == {
        "musicgen": "MusicGen Small",
        "musicgen_melody": "MusicGen Melody",
        "stable_audio_sfx": "Stable Audio 3 Small-SFX",
    }
    assert get_model_config("musicgen-small").licence == "CC-BY-NC"


def test_sound_engines_endpoint(client):
    response = client.get("/sound/engines")
    assert response.status_code == 200
    engines = {e["engine"]: e for e in response.json()["engines"]}
    assert set(engines) == set(SOUND_ENGINES)
    sfx = engines["stable_audio_sfx"]
    assert sfx["models"][0]["max_duration"] == 120
    assert sfx["models"][0]["commercial_use"] is False


def test_generate_sound_queues_and_lists(client):
    response = client.post(
        "/sound/generate",
        json={"prompt": "a door slam", "kind": "sfx", "duration": 2.0, "seed": 7},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "queued"
    assert body["engine"] == "stable_audio_sfx"
    assert body["model_name"] == "stable-audio-3-small-sfx"
    assert client.enqueued == [body["id"]]

    listing = client.get("/sound/generations").json()["generations"]
    assert [g["id"] for g in listing] == [body["id"]]

    single = client.get(f"/sound/generations/{body['id']}")
    assert single.status_code == 200
    assert single.json()["prompt"] == "a door slam"


def test_generate_sound_rejects_kind_engine_mismatch_and_limits(client):
    mismatch = client.post(
        "/sound/generate",
        json={"prompt": "x", "kind": "sfx", "engine": "musicgen"},
    )
    assert mismatch.status_code == 400
    too_long = client.post(
        "/sound/generate",
        json={"prompt": "x", "kind": "music", "duration": 60},
    )
    assert too_long.status_code == 400
    melody_no_ref = client.post(
        "/sound/generate",
        json={"prompt": "x", "kind": "music", "engine": "musicgen_melody"},
    )
    assert melody_no_ref.status_code == 400


def test_cancel_and_delete_sound_generation(client, db_session):
    created = client.post(
        "/sound/generate",
        json={"prompt": "rain", "kind": "sfx", "duration": 2},
    ).json()
    gen_id = created["id"]

    cancelled = client.post(f"/sound/generations/{gen_id}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"

    deleted = client.delete(f"/sound/generations/{gen_id}")
    assert deleted.status_code == 200
    assert db_session.query(SoundGeneration).filter_by(id=gen_id).first() is None
