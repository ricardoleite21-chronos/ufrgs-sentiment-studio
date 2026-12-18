"""API local de classificação e painel. Não grava avaliações submetidas."""

from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .infer import SentimentModel
import os

STATIC = Path(__file__).parent / "static"


class Prediction(BaseModel):
    text: str = Field(min_length=3, max_length=2000)


class Batch(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=200)


def create_app(folder=None):
    model = SentimentModel(Path(folder or os.environ.get("SENTIMENT_ARTIFACT_DIR", "artifacts")))
    app = FastAPI(title="Sentiment Lab BR", version="1.0.0")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model.metrics["selected_model"]}

    @app.get("/api/metrics")
    def metrics():
        return model.metrics

    @app.post("/api/predict")
    def predict(body: Prediction):
        try:
            return model.predict([body.text])[0]
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/batch")
    def batch(body: Batch):
        try:
            rows = model.predict(body.texts, explain=False)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        counts = {label: sum(r["label"] == label for r in rows) for label in model.labels}
        return {
            "count": len(rows),
            "distribution": counts,
            "needs_review": sum(r["review_required"] for r in rows),
            "predictions": rows,
        }

    return app
