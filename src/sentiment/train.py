"""Treina candidatos apenas em treino, seleciona em validação e mede no teste isolado."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import platform
import time
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import Normalizer
from .data import SOURCE, SEED, download, load_reviews, split_reviews, sha256_file
from .text import LABELS, lexical


def vectorizer(**kwargs):
    return TfidfVectorizer(
        ngram_range=(1, 2), min_df=5, max_features=30000, sublinear_tf=True, strip_accents=None, **kwargs
    )


def candidates():
    def logistic():
        return LogisticRegression(max_iter=250, C=3, class_weight="balanced", random_state=SEED)

    return {
        "tfidf_nb": Pipeline([("features", vectorizer()), ("classifier", MultinomialNB(alpha=0.4))]),
        "tfidf_logreg": Pipeline([("features", vectorizer()), ("classifier", logistic())]),
        "word_char_logreg": Pipeline(
            [
                (
                    "features",
                    FeatureUnion(
                        [
                            ("word", vectorizer()),
                            (
                                "char",
                                TfidfVectorizer(
                                    analyzer="char", ngram_range=(3, 5), min_df=8, max_features=24000, sublinear_tf=True
                                ),
                            ),
                        ]
                    ),
                ),
                ("classifier", logistic()),
            ]
        ),
        "lsa_logreg": Pipeline(
            [
                ("features", vectorizer()),
                ("svd", TruncatedSVD(n_components=48, n_iter=5, random_state=SEED)),
                ("norm", Normalizer(copy=False)),
                ("classifier", logistic()),
            ]
        ),
    }


def score(y, pred):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, labels=LABELS, average="weighted", zero_division=0)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/raw/B2W-Reviews01.csv"))
    p.add_argument("--max-rows", type=int, default=36000, help="0 usa todos os registros elegíveis")
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    if args.max_rows < 0:
        p.error("--max-rows deve ser >= 0")
    if args.download and not args.data.exists():
        download(args.data)
    df, stats = load_reviews(args.data, args.max_rows)
    train, val, test = split_reviews(df)
    print("Dataset:", stats, "splits", list(map(len, (train, val, test))), flush=True)
    # Baselines no treinamento seletivo; ambos comparados na mesma validação.
    dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros(len(train)), train.label)
    val_scores = {
        "majority": score(val.label, dummy.predict(np.zeros(len(val)))),
        "lexical": score(val.label, val.text.map(lexical)),
    }
    fitted = {}
    elapsed = {}
    for name, pipe in candidates().items():
        start = time.perf_counter()
        pipe.fit(train.text, train.label)
        val_scores[name] = score(val.label, pipe.predict(val.text))
        elapsed[name] = round(time.perf_counter() - start, 2)
        fitted[name] = pipe
        print(name, val_scores[name], elapsed[name], flush=True)
    winner = max(fitted, key=lambda name: val_scores[name]["macro_f1"])
    # Somente o vencedor selecionado no conjunto de validação é medido em teste.
    best = fitted[winner]
    pred = best.predict(test.text)
    prob = best.predict_proba(test.text)
    eval_df = test.assign(prediction=pred, correct=test.label.to_numpy() == pred, confidence=prob.max(axis=1))
    categories = []
    for category, group in eval_df.groupby("category"):
        if len(group) >= 30:
            categories.append(
                {
                    "category": str(category),
                    "n": len(group),
                    "accuracy": float(group.correct.mean()),
                    "macro_f1": score(group.label, group.prediction)["macro_f1"],
                }
            )
    categories.sort(key=lambda g: g["n"], reverse=True)
    slices = []
    for name, selector in {
        "curto_ate_40": test.text.str.len() <= 40,
        "medio_41_120": test.text.str.len().between(41, 120),
        "longo_acima_120": test.text.str.len() > 120,
        "negacao": test.text.str.contains(r"\b(?:não|nao|nunca|jamais|nem)\b", regex=True),
    }.items():
        part = eval_df.loc[selector]
        if len(part):
            slices.append(
                {
                    "slice": name,
                    "n": len(part),
                    "accuracy": float(part.correct.mean()),
                    "macro_f1": score(part.label, part.prediction)["macro_f1"],
                }
            )
    threshold = 0.55
    covered = eval_df.confidence >= threshold
    metrics = {
        "dataset": {"name": "B2W-Reviews01", "source": SOURCE, "license": "CC BY-NC-SA 4.0", **stats},
        "split": {
            "seed": SEED,
            "train": len(train),
            "validation": len(val),
            "test": len(test),
            "duplicates_across_splits": 0,
            "class_distribution": {
                key: part.label.value_counts().sort_index().to_dict()
                for key, part in [("train", train), ("validation", val), ("test", test)]
            },
        },
        "method": {
            "selection": "macro_f1 validation; no test-based selection",
            "label_mapping": {"1-2": "negativo", "3": "neutro", "4-5": "positivo"},
            "normalization": "NFKC, casefold, email/URL/numeric masking; negation preserved",
        },
        "validation": val_scores,
        "train_seconds": elapsed,
        "selected_model": winner,
        "test": {
            **score(test.label, pred),
            "classification_report": classification_report(
                test.label, pred, labels=LABELS, output_dict=True, zero_division=0
            ),
            "confusion_matrix": confusion_matrix(test.label, pred, labels=LABELS).tolist(),
            "labels": list(LABELS),
        },
        "confidence": {
            "threshold": threshold,
            "coverage": float(covered.mean()),
            "accuracy_on_covered": float(eval_df.loc[covered, "correct"].mean()) if covered.any() else None,
            "note": "probabilities uncalibrated; threshold is heuristic",
        },
        "slices": slices,
        "categories": categories,
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    model_path = args.out / "model.joblib"
    joblib.dump(best, model_path, compress=3)
    metrics["model_sha256"] = sha256_file(model_path)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Winner:", winner, "test:", score(test.label, pred), "artifact bytes:", model_path.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
