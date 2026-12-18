"""Importação reprodutível de corpus público, sem persistir textos de avaliação."""

from __future__ import annotations
import csv
import hashlib
from pathlib import Path
import urllib.request
import pandas as pd
from sklearn.model_selection import train_test_split
from .text import normalize, label_rating

SOURCE = "https://raw.githubusercontent.com/americanas-tech/b2w-reviews01/main/B2W-Reviews01.csv"
SEED = 42


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    try:
        with urllib.request.urlopen(SOURCE, timeout=60) as response, temp.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load_reviews(path: Path, max_rows: int = 36000):
    with path.open(encoding="utf-8-sig") as stream:
        sep = csv.Sniffer().sniff(stream.readline(), delimiters=",;").delimiter
    df = pd.read_csv(
        path,
        sep=sep,
        usecols=["review_text", "overall_rating", "site_category_lv1"],
        dtype={"review_text": "string", "site_category_lv1": "string"},
    )
    stats = {"source_rows": len(df), "sha256": sha256_file(path), "delimiter": sep}
    rating = pd.to_numeric(df["overall_rating"], errors="coerce")
    df = df.loc[rating.isin([1, 2, 3, 4, 5]) & df.review_text.notna()].copy()
    df["label"] = df["overall_rating"].astype(int).map(label_rating)
    df["text"] = df.review_text.map(normalize)
    df["category"] = df["site_category_lv1"].fillna("Não informada")
    df = df.loc[df.text.str.len().between(3, 5000), ["text", "label", "category"]].copy()
    stats["eligible_before_dedup"] = len(df)
    conflicts = df.groupby("text", sort=False).label.transform("nunique").gt(1)
    stats["conflicting_rows_removed"] = int(conflicts.sum())
    df = df.loc[~conflicts].drop_duplicates("text").reset_index(drop=True)
    stats["unique_eligible"] = len(df)
    if max_rows and len(df) > max_rows:
        df, _ = train_test_split(df, train_size=max_rows, stratify=df.label, random_state=SEED)
    df = df.reset_index(drop=True)
    stats["sample_rows"] = len(df)
    stats["class_distribution"] = df.label.value_counts().sort_index().to_dict()
    return df, stats


def split_reviews(df, seed=SEED):
    train, remaining = train_test_split(df, test_size=0.30, stratify=df.label, random_state=seed)
    val, test = train_test_split(remaining, test_size=0.50, stratify=remaining.label, random_state=seed)
    sets = [set(part.text) for part in (train, val, test)]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise ValueError("Textos repetidos entre conjuntos")
    return train, val, test
