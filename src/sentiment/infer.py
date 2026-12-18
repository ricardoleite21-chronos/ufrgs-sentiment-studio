"""Inferência e contribuições locais; não confundir explicação linear com causalidade."""

from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import sklearn
from .data import sha256_file
from .text import normalize


class SentimentModel:
    def __init__(self, folder: Path):
        self.metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        path = folder / "model.joblib"
        if sha256_file(path) != self.metrics["model_sha256"]:
            raise ValueError("Hash do modelo difere do manifesto")
        if sklearn.__version__ != self.metrics["environment"]["scikit_learn"]:
            raise ValueError("Versão scikit-learn diferente da usada no treinamento; instale requirements.txt")
        # joblib usa pickle: carregue exclusivamente o artefato confiável e versionado.
        self.model = joblib.load(path)
        self.labels = [str(label) for label in self.model.classes_]
        self.clf = self.model.named_steps["classifier"]
        self.features = self.model.named_steps["features"]
        self.names = self.features.get_feature_names_out()

    def predict(self, texts: list[str], explain=True) -> list[dict]:
        if not 1 <= len(texts) <= 200:
            raise ValueError("Envie de 1 a 200 avaliações")
        if any(not isinstance(t, str) or not 3 <= len(t.strip()) <= 2000 for t in texts):
            raise ValueError("Cada avaliação deve ter de 3 a 2.000 caracteres")
        prepared = [normalize(t) for t in texts]
        if any(len(t) < 3 or not any(c.isalnum() for c in t) for t in prepared):
            raise ValueError("Texto sem conteúdo alfanumérico")
        probabilities = self.model.predict_proba(prepared)
        labels = self.model.predict(prepared)
        encoded = self.features.transform(prepared) if explain else None
        results = []
        for i, (label, row) in enumerate(zip(labels, probabilities)):
            index = self.labels.index(str(label))
            alts = np.argsort(row)[::-1]
            runner = int(next(j for j in alts if j != index))
            confidence = float(row[index])
            result = {
                "label": str(label),
                "confidence": confidence,
                "probabilities": {key: float(value) for key, value in zip(self.labels, row)},
                "review_required": confidence < self.metrics["confidence"]["threshold"],
                "model": self.metrics["selected_model"],
            }
            if explain:
                if hasattr(self.clf, "feature_log_prob_"):
                    weights = self.clf.feature_log_prob_[index] - self.clf.feature_log_prob_[runner]
                else:
                    weights = self.clf.coef_[index] - self.clf.coef_[runner]
                if "svd" in self.model.named_steps:
                    weights = weights @ self.model.named_steps["svd"].components_
                    latent = self.model.named_steps["svd"].transform(encoded[i])
                    weights = weights / max(float(np.linalg.norm(latent)), 1e-12)
                sparse = encoded[i].tocsr()
                terms = []
                for j, v in zip(sparse.indices, sparse.data):
                    contribution = float(weights[j] * v)
                    name = str(self.names[j])
                    if name.startswith("char__"):
                        continue
                    name = name.removeprefix("word__")
                    if contribution > 0:
                        terms.append({"term": name, "contribution": contribution})
                result["supporting_terms"] = sorted(terms, key=lambda x: x["contribution"], reverse=True)[:6]
                result["explanation"] = (
                    "Contribuições positivas em relação à segunda classe; fragmentos de caracteres omitidos na visualização."
                )
            results.append(result)
        return results
