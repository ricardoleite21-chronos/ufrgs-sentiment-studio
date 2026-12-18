from pathlib import Path
import json
import shutil
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sentiment.api import create_app
from sentiment.infer import SentimentModel
from sentiment.batch import run

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"


@pytest.fixture(scope="module")
def model():
    return SentimentModel(ART)


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(ART))


def test_known_model_manifest(model):
    metrics = model.metrics
    assert metrics["split"]["duplicates_across_splits"] == 0
    assert (
        metrics["split"]["train"] + metrics["split"]["validation"] + metrics["split"]["test"]
        == metrics["dataset"]["sample_rows"]
    )
    assert metrics["test"]["macro_f1"] > 0.60
    assert metrics["selected_model"] == max(
        (k for k in metrics["validation"] if k not in {"majority", "lexical"}),
        key=lambda k: metrics["validation"][k]["macro_f1"],
    )
    assert sum(map(sum, metrics["test"]["confusion_matrix"])) == metrics["split"]["test"]


@pytest.mark.parametrize(
    "text",
    [
        "Gostei muito do produto e recomendo.",
        "Não funcionou e não recomendo.",
        "É um produto razoável, atende parcialmente.",
    ],
)
def test_probabilities_and_explanations(model, text):
    r = model.predict([text])[0]
    assert r["label"] in {"positivo", "negativo", "neutro"}
    assert abs(sum(r["probabilities"].values()) - 1) < 1e-8
    assert 0 <= r["confidence"] <= 1
    assert "supporting_terms" in r
    assert all(x["contribution"] > 0 for x in r["supporting_terms"])
    assert r["review_required"] == (r["confidence"] < model.metrics["confidence"]["threshold"])


@pytest.mark.parametrize("texts", [[], ["a"], ["!!!"], ["x" * 2001], ["teste"] * 201, [None]])
def test_invalid_input(model, texts):
    with pytest.raises(ValueError):
        model.predict(texts)


def test_model_integrity(tmp_path):
    shutil.copy(ART / "metrics.json", tmp_path / "metrics.json")
    (tmp_path / "model.joblib").write_bytes(b"not trusted")
    with pytest.raises(ValueError, match="Hash"):
        SentimentModel(tmp_path)


def test_model_version(tmp_path):
    shutil.copy(ART / "model.joblib", tmp_path / "model.joblib")
    manifest = json.loads((ART / "metrics.json").read_text())
    manifest["environment"]["scikit_learn"] = "0.0.0"
    (tmp_path / "metrics.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Versão"):
        SentimentModel(tmp_path)


def test_api_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_api_root_and_static(client):
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/app.css").status_code == 200


def test_api_metrics(client):
    assert client.get("/api/metrics").json()["split"]["test"] == 5400


def test_api_prediction(client):
    r = client.post("/api/predict", json={"text": "Produto excelente, adorei!"})
    assert r.status_code == 200 and r.json()["label"] in {"positivo", "neutro", "negativo"}


def test_api_bad_prediction(client):
    assert client.post("/api/predict", json={"text": "a"}).status_code == 422
    assert client.post("/api/predict", json={"text": "!!!"}).status_code == 422


def test_api_batch(client):
    r = client.post("/api/batch", json={"texts": ["Muito bom", "Horrível", "Razoável"]})
    assert r.status_code == 200
    data = r.json()
    assert sum(data["distribution"].values()) == data["count"] == 3
    assert "supporting_terms" not in data["predictions"][0]


def test_api_bad_batch(client):
    assert client.post("/api/batch", json={"texts": ["!!!"]}).status_code == 422
    assert client.post("/api/batch", json={"texts": []}).status_code == 422


def test_batch_export(tmp_path):
    out = tmp_path / "pred.csv"
    assert run(ROOT / "data/demo.csv", out, ART) == 6
    df = pd.read_csv(out)
    assert len(df) == 6 and "text" not in df.columns
    assert {"label", "confidence", "review_required", "p_positivo", "p_negativo", "p_neutro"} <= set(df.columns)


def test_bad_batch_file(tmp_path):
    source = tmp_path / "bad.csv"
    source.write_text("other\nfoo\n")
    with pytest.raises(ValueError):
        run(source, tmp_path / "result.csv", ART)
