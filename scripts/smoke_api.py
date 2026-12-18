"""Smoke test HTTP real, independente de bibliotecas externas e do runtime."""
from __future__ import annotations

import argparse
import json
import math
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, ProxyHandler, build_opener

LABELS = {"negativo", "neutro", "positivo"}
MODEL = "word_char_logreg"
# Acesso exclusivamente ao serviço de validação explícito, sem proxy do ambiente.
OPENER = build_opener(ProxyHandler({}))


def request(base, path, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = Request(
        f"{base.rstrip('/')}{path}", data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json, text/html"},
    )
    with OPENER.open(req, timeout=5) as response:
        raw = response.read().decode("utf-8")
        assert response.status == 200, (path, response.status)
        if response.headers.get_content_type() == "application/json":
            return json.loads(raw)
        return raw


def run(base, wait):
    deadline = time.monotonic() + wait
    while True:
        try:
            health = request(base, "/health")
            assert health == {"status": "ok", "model": MODEL}, health
            break
        except (URLError, TimeoutError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(1)
    print("PASS /health: modelo carregado", flush=True)
    metrics = request(base, "/api/metrics")
    assert metrics["selected_model"] == MODEL
    assert metrics["dataset"]["sample_rows"] == 36000
    assert metrics["split"]["test"] == 5400
    assert metrics["test"]["macro_f1"] > 0.60
    print("PASS /api/metrics: manifesto e métricas reais", flush=True)
    home = request(base, "/")
    assert isinstance(home, str) and "Sentiment Lab BR" in home
    assert isinstance(request(base, "/static/app.css"), str)
    assert isinstance(request(base, "/static/app.js"), str)
    print("PASS / e /static: dashboard e recursos", flush=True)
    positive = "Gostei muito do produto, chegou antes do prazo e funciona perfeitamente."
    negative = "Produto péssimo, chegou quebrado e não funciona."
    neutral = "É razoável, atende parcialmente."
    result = request(base, "/api/predict", {"text": positive})
    assert result["label"] == "positivo", result
    assert set(result["probabilities"]) == LABELS
    assert math.isclose(sum(result["probabilities"].values()), 1.0, abs_tol=1e-8)
    assert 0 <= result["confidence"] <= 1
    assert isinstance(result["supporting_terms"], list)
    print("PASS /api/predict: classe, probabilidade e explicação", flush=True)
    batch = request(base, "/api/batch", {"texts": [positive, negative, neutral]})
    assert batch["count"] == 3 and len(batch["predictions"]) == 3
    assert set(batch["distribution"]) == LABELS
    assert sum(batch["distribution"].values()) == 3
    print("PASS /api/batch: contagem e distribuição", flush=True)
    try:
        request(base, "/api/predict", {"text": ""})
    except HTTPError as exc:
        assert exc.code == 422, exc.code
    else:
        raise AssertionError("Entrada inválida não rejeitada")
    print("PASS /api/predict: entrada inválida rejeitada (422)", flush=True)
    print("6 verificações HTTP aprovadas", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--wait", type=float, default=60)
    args = parser.parse_args()
    run(args.base_url, args.wait)
