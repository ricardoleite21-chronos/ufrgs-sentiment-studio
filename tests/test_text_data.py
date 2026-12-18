from pathlib import Path
import pandas as pd
import pytest
from sentiment.text import normalize, label_rating, lexical
from sentiment.data import load_reviews, split_reviews, sha256_file


@pytest.mark.parametrize(
    ("value", "expected"), [(1, "negativo"), (2, "negativo"), (3, "neutro"), (4, "positivo"), (5, "positivo")]
)
def test_labels(value, expected):
    assert label_rating(value) == expected


def test_invalid_rating():
    with pytest.raises(ValueError):
        label_rating(0)


def test_normalization():
    text = normalize("  NÃO gostei  de https://site.com e user@example.com, pedido 123456. ")
    assert "não gostei" in text and "link" in text and "email" in text and "numero" in text
    assert "@" not in text and "123456" not in text and "https://" not in text


def test_preserves_diacritics_negation():
    assert normalize("  ÓTIMO, não   recomendo! ") == "ótimo, não recomendo!"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ótimo excelente", "positivo"),
        ("péssimo horrível", "negativo"),
        ("não recomendo", "negativo"),
        ("não é ruim", "positivo"),
        ("chegou ontem", "neutro"),
        ("não recomendo. ótimo", "neutro"),
    ],
)
def test_lexical(text, expected):
    assert lexical(text) == expected


@pytest.mark.parametrize("sep", [",", ";"])
def test_data_cleaning(tmp_path: Path, sep):
    path = tmp_path / "sample.csv"
    df = pd.DataFrame(
        {
            "review_text": ["Excelente", "excelente", "misto", "misto", "ruim", "", "Boa", "Inválida"],
            "overall_rating": [5, 5, 3, 1, 1, 3, 4, 7],
            "site_category_lv1": ["demo"] * 8,
        }
    )
    df.to_csv(path, index=False, sep=sep)
    cleaned, stats = load_reviews(path, 0)
    assert len(cleaned) == 3
    assert stats["conflicting_rows_removed"] == 2
    assert stats["sha256"] == sha256_file(path)
    assert set(cleaned.columns) == {"text", "label", "category"}


def test_stratified_splits():
    df = pd.DataFrame(
        [
            {"text": f"demo {label} {i}", "label": label}
            for label in ["negativo", "neutro", "positivo"]
            for i in range(100)
        ]
    )
    a, b, c = split_reviews(df)
    assert (len(a), len(b), len(c)) == (210, 45, 45)
    assert not (set(a.text) & set(b.text) or set(a.text) & set(c.text) or set(b.text) & set(c.text))
    assert a.label.value_counts().to_dict() == dict(negativo=70, neutro=70, positivo=70)
