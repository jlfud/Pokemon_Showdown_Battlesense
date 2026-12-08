"""Tests for the local recommendation API used by the Chrome extension."""

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from src.api.server import make_server
from src.recommendation.engine import Recommender
from tests.test_recommendation import FixedPredictor


@pytest.fixture
def base_url():
    predictor = FixedPredictor([{"action_type": "move", "target": "Magma Storm", "probability": 1.0}])
    server = make_server(Recommender(predictor=predictor), port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _post(url, body: bytes):
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request) as response:
        return response.status, dict(response.headers), json.loads(response.read())


def test_health(base_url):
    with urllib.request.urlopen(f"{base_url}/health") as response:
        assert json.loads(response.read()) == {"status": "ok"}


def test_recommend_returns_ranked_actions_with_cors(base_url):
    status, headers, payload = _post(f"{base_url}/recommend", Path("examples/recommend_state.json").read_bytes())
    assert status == 200
    assert headers["Access-Control-Allow-Origin"] == "*"
    assert payload["recommended"]["target"] == "Earthquake"
    assert len(payload["recommendations"]) == 7


def test_bad_state_is_rejected_not_crashing(base_url):
    with pytest.raises(urllib.error.HTTPError) as error:
        _post(f"{base_url}/recommend", b'{"player": {}}')
    assert error.value.code == 422
    with pytest.raises(urllib.error.HTTPError) as error:
        _post(f"{base_url}/recommend", b"not json")
    assert error.value.code == 400


def test_lead_is_unavailable_without_a_lead_model(base_url):
    with pytest.raises(urllib.error.HTTPError) as error:
        _post(f"{base_url}/lead", Path("examples/lead_state.json").read_bytes())
    assert error.value.code == 503


def test_lead_returns_ranked_leads():
    from collections import Counter

    from src.recommendation.leads import LeadRates, LeadRecommender

    predictor = FixedPredictor([{"action_type": "move", "target": "Magma Storm", "probability": 1.0}])
    recommender = Recommender(predictor=predictor)
    leader = LeadRecommender(recommender, LeadRates(Counter(), Counter()))
    server = make_server(recommender, port=0, lead_recommender=leader)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/lead"
        status, _, payload = _post(url, Path("examples/lead_state.json").read_bytes())
        assert status == 200
        assert len(payload["leads"]) == 6 and len(payload["opponent_leads"]) == 6
        with pytest.raises(urllib.error.HTTPError) as error:
            _post(url, b'{"player": {"team": []}, "opponent": {"team": []}}')
        assert error.value.code == 422
    finally:
        server.shutdown()
        server.server_close()
