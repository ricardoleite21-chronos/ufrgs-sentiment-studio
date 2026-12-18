"""Normalização conservadora e baseline lexical autoral."""

import re
import unicodedata
from html import unescape

LABELS = ("negativo", "neutro", "positivo")
EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b")
URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
# Reduz exposição de padrões numéricos (telefone, CPF, rastreio), sem pretensão de anonimização total.
NUMBER = re.compile(r"\b\d[\d.()/+ -]*\d\b|\b\d+\b")
TOKEN = re.compile(r"\b\w+\b|[.!?;]", re.UNICODE)
POSITIVE = set(
    "ótimo otimo ótima excelente maravilhoso perfeita perfeito bom boa gostei recomendo satisfeito satisfeita incrível rapido rápida adorei qualidade eficiente funciona confiável aprovado maravilhoso top".split()
)
NEGATIVE = set(
    "ruim péssimo pessimo péssima horrível defeito quebrado quebrada decepcionado decepcionada lixo atraso atrasado lento falha problema terrível arrependido arrependida nunca pior fraco fraca insatisfeito insatisfeita".split()
)
NEGATORS = {"não", "nao", "nem", "jamais", "nunca", "sem"}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", unescape(text)).casefold()
    text = URL.sub(" link ", text)
    text = EMAIL.sub(" email ", text)
    text = NUMBER.sub(" numero ", text)
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", text)
    return " ".join(text.split())


def label_rating(rating: int) -> str:
    if rating not in (1, 2, 3, 4, 5):
        raise ValueError("nota deve estar entre 1 e 5")
    return "negativo" if rating < 3 else "positivo" if rating > 3 else "neutro"


def lexical(text: str) -> str:
    score = 0
    invert = 0
    for word in TOKEN.findall(normalize(text)):
        if word in ".!?;":
            invert = 0
            continue
        if word in NEGATORS:
            invert = 3
            continue
        value = int(word in POSITIVE) - int(word in NEGATIVE)
        score += -value if invert else value
        invert = max(0, invert - 1)
    return "positivo" if score > 0 else "negativo" if score < 0 else "neutro"
