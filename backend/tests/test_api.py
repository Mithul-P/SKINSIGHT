import json

import pytest
from fastapi.testclient import TestClient

from app import samples
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_seeded_history_is_public(client):
    rows = client.get("/api/screenings").json()
    assert len(rows) >= 10 and all(not r["mine"] for r in rows)
    assert client.get("/api/stats").json()["total"] == len(rows)


def test_samples_and_image(client):
    ids = [s["id"] for s in client.get("/api/samples").json()]
    assert "even-mole" in ids
    r = client.get("/api/samples/even-mole.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"


def test_analyze_upload_is_private_to_its_browser(client):
    png = samples.sample_png("several-colours")
    r = client.post("/api/analyze", files={"file": ("x.png", png, "image/png")},
                    data={"diameter_mm": "8.1", "body_site": "Back"}, headers={"X-Client-Id": "browser-a"})
    assert r.status_code == 200
    body = r.json()
    assert body["final_tier"] == "URGENT" and body["mine"]
    assert client.get(f"/api/screenings/{body['id']}", headers={"X-Client-Id": "browser-a"}).status_code == 200
    assert client.get(f"/api/screenings/{body['id']}", headers={"X-Client-Id": "browser-b"}).status_code == 404
    assert client.get(f"/api/screenings/{body['id']}").status_code == 404


def test_analyze_stream(client, monkeypatch):
    monkeypatch.setattr("app.main.STEP_DELAY", 0)
    r = client.post("/api/analyze?stream=true", data={"sample_id": "even-mole", "diameter_mm": "4.2", "pain": "true"})
    lines = [json.loads(l) for l in r.text.strip().splitlines()]
    assert [l["type"] for l in lines][-1] == "result"
    assert lines[0]["step"]["agent"] == "vision"
    assert lines[-1]["screening"]["final_tier"] == "URGENT"


def test_bad_inputs(client):
    assert client.post("/api/analyze", data={"diameter_mm": "4"}).status_code == 422
    r = client.post("/api/analyze", files={"file": ("a.png", b"not an image", "image/png")}, data={"diameter_mm": "4"})
    assert r.status_code == 415
