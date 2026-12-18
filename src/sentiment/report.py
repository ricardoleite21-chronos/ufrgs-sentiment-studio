"""Gera figuras agregadas para o README a partir de metrics.json."""

import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_report(metrics_path: Path, out: Path):
    m = json.loads(metrics_path.read_text())
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "figure.facecolor": "#f2f7f7",
            "axes.facecolor": "#f2f7f7",
            "axes.labelcolor": "#152d39",
            "text.color": "#152d39",
            "xtick.color": "#45606a",
            "ytick.color": "#45606a",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    labels = {
        "majority": "Maioria",
        "lexical": "Léxico",
        "tfidf_nb": "TF-IDF + NB",
        "tfidf_logreg": "TF-IDF + LR",
        "word_char_logreg": "Palavra + caractere LR",
        "lsa_logreg": "LSA + LR",
    }
    vals = sorted(m["validation"].items(), key=lambda kv: kv[1]["macro_f1"])
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    names = [labels[k] for k, v in vals]
    values = [v["macro_f1"] for k, v in vals]
    bars = ax.barh(
        names, values, color=["#098c83" if k == m["selected_model"] else "#8fb5bb" for k, v in vals], height=0.62
    )
    ax.set_xlim(0, 1)
    ax.set_xlabel("Macro F1 (validação)")
    ax.set_title("Comparação dos métodos", loc="left", fontweight="bold", fontsize=17, pad=16)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=4)
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "comparacao.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    matrix = np.array(m["test"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    ax.imshow(matrix, cmap="GnBu")
    ax.set_xticks(range(3), m["test"]["labels"])
    ax.set_yticks(range(3), m["test"]["labels"])
    for i in range(3):
        for j in range(3):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > matrix.max() * 0.55 else "#12323d",
                fontweight="bold",
            )
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Rótulo derivado da nota")
    ax.set_title("Matriz de confusão · teste isolado", fontweight="bold", fontsize=16, pad=15)
    fig.tight_layout()
    fig.savefig(out / "confusao.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("2 figuras de avaliação geradas")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metrics", type=Path, default=Path("artifacts/metrics.json"))
    p.add_argument("--out", type=Path, default=Path("docs/assets"))
    a = p.parse_args()
    make_report(a.metrics, a.out)
