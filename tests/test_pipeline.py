"""Synthetic smoke test exercises the complete training pipeline without downloading data."""

import json
import sys
from pathlib import Path
import pandas as pd
from sentiment import train, report, batch, data
from sentiment.infer import SentimentModel


def synthetic_reviews(path):
    extra = "azul verde vermelho amarelo branco preto cinza laranja roxo rosa grande pequeno novo antigo bonito simples leve pesado largo curto fino grosso".split()
    words = "casa mesa cadeira janela rua jardim porta livro papel escola aula viagem mochila carro caixa celular tela teclado caneta xicara garrafa sapato blusa camisa mar praia campo flor pedra ponte".split()
    rows = []
    for label, base, rating in [
        ("pos", "ótimo excelente recomendo", 5),
        ("neu", "razoável mediano normal", 3),
        ("neg", "péssimo ruim defeito", 1),
    ]:
        for i in range(100):
            detail = words[i % len(words)] + " " + words[(i // 10 + i * 3) % len(words)]
            detail += " " + " ".join(extra[(i+j) % len(extra)] for j in range(4))
            rows.append(
                {
                    "review_text": base + " " + detail + " " + label + chr(97 + i // 26) + chr(97 + i % 26),
                    "overall_rating": rating,
                    "site_category_lv1": "teste",
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


def test_end_to_end_training_reporting(tmp_path, monkeypatch):
    path = tmp_path / "raw.csv"
    synthetic_reviews(path)
    out = tmp_path / "artifacts"
    monkeypatch.setattr(sys, "argv", ["train", "--data", str(path), "--max-rows", "240", "--out", str(out)])
    train.main()
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["dataset"]["sample_rows"] == 240
    assert metrics["split"]["test"] == 36
    assert len(metrics["validation"]) == 6
    assert metrics["test"]["macro_f1"] > 0.9
    model = SentimentModel(out)
    assert model.predict(["excelente recomendo"])[0]["label"] == "positivo"
    report.make_report(out / "metrics.json", tmp_path / "figures")
    for name in ["comparacao.png", "confusao.png"]:
        assert (tmp_path / "figures" / name).stat().st_size > 1000


def test_cli_batch(tmp_path, monkeypatch):
    source = Path("data/demo.csv")
    out = tmp_path / "demo.csv"
    monkeypatch.setattr(sys, "argv", ["batch", "--input", str(source), "--output", str(out)])
    batch.main()
    assert len(pd.read_csv(out)) == 6


def test_download_mock(tmp_path, monkeypatch):
    import io

    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(b"test-data"))
    path = tmp_path / "raw" / "source.csv"
    data.download(path)
    assert path.read_bytes() == b"test-data"
    assert not path.with_suffix(".part").exists()
