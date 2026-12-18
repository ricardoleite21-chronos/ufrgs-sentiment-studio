#!/usr/bin/env bash
# Etapas de qualidade partilhadas entre execução local e o GitHub Actions.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python -m ruff check src tests scripts
python -m pytest --cov=sentiment --cov-report=term-missing --cov-report=xml:outputs/coverage.xml --cov-fail-under=85
python -m sentiment.batch --input data/demo.csv --output outputs/demo.csv
python - <<'PY'
import csv
from pathlib import Path
with Path("outputs/demo.csv").open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 6, rows
assert {r["label"] for r in rows} == {"negativo", "neutro", "positivo"}, rows
print("Lote: 6 predições, 3 classes verificadas")
PY
