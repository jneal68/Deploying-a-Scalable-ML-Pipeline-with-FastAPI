"""Tests for the FastAPI endpoints using the in-process test client."""
import json

from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

SAMPLE = {
    "age": 37,
    "workclass": "Private",
    "fnlgt": 178356,
    "education": "HS-grad",
    "education-num": 10,
    "marital-status": "Married-civ-spouse",
    "occupation": "Prof-specialty",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}


def test_get_root_status_and_body():
    """GET on the root returns a 200 and the greeting."""
    r = client.get("/")
    assert r.status_code == 200
    assert json.loads(r.text)["message"] == "Hello from the API!"


def test_post_inference_status_and_body():
    """POST on /data/ returns a 200 and a census salary label."""
    r = client.post("/data/", json=SAMPLE)
    assert r.status_code == 200
    body = json.loads(r.text)
    assert body["result"] in {">50K", "<=50K"}


def test_post_inference_high_earner():
    """The obvious high-earner profile predicts the >50K label."""
    high = dict(SAMPLE)
    high.update({"age": 52, "education": "Masters", "education-num": 14,
                 "occupation": "Exec-managerial", "capital-gain": 15024,
                 "hours-per-week": 60})
    r = client.post("/data/", json=high)
    assert r.status_code == 200
    assert json.loads(r.text)["result"] == ">50K"


def test_post_missing_field_is_rejected():
    """A POST body missing a required field gets a 422."""
    bad = dict(SAMPLE)
    bad.pop("age")
    r = client.post("/data/", json=bad)
    assert r.status_code == 422
