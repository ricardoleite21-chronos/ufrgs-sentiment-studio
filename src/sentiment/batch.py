"""Importa CSV local (coluna text) e exporta predições sem copiar o texto original."""

import argparse
from pathlib import Path
import pandas as pd
from .infer import SentimentModel


def run(source: Path, output: Path, artifacts: Path):
    df = pd.read_csv(source, dtype={"text": "string"})
    if "text" not in df.columns or df.text.isna().any() or df.empty:
        raise ValueError("CSV precisa de coluna text preenchida")
    model = SentimentModel(artifacts)
    predictions = []
    texts = df.text.tolist()
    for i in range(0, len(texts), 200):
        predictions.extend(model.predict(texts[i : i + 200], explain=False))
    rows = []
    for i, pred in enumerate(predictions, 1):
        rows.append(
            {
                "row": i,
                "label": pred["label"],
                "confidence": pred["confidence"],
                "review_required": pred["review_required"],
                **{f"p_{k}": v for k, v in pred["probabilities"].items()},
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    a = p.parse_args()
    print(f"{run(a.input, a.output, a.artifacts)} avaliações classificadas")


if __name__ == "__main__":
    main()
