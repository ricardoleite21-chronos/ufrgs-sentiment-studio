# Rastreabilidade acadêmica e prática

O certificado da UFRGS/Lúmina, de 20 horas (11–18/05/2021, 100% de aproveitamento), encontra-se em [PDF oficial](evidencias/certificado-ufrgs.pdf). O [verificador público](https://lumina.ufrgs.br/mod/simplecertificate/verify.php?code=1209a290-b83c-11eb-beab-69923fc03975) permite consultar o código. A relação abaixo deriva dos assuntos da segunda página do certificado; os exercícios foram elaborados independentemente em 2026, não representam exercícios originais do curso.

| Núcleo | Atividade prática | Evidência |
|---|---|---|
| Conceitos de análise de sentimento | Definir polaridade e rótulo aproximado; construir baseline majoritário e léxico | [text.py](../src/sentiment/text.py) |
| Processamento de linguagem natural | Normalizar Unicode, preservar negação, representar textos por n-gramas e TF-IDF | [text.py](../src/sentiment/text.py) e [train.py](../src/sentiment/train.py) |
| Etapas da análise | Carregar dados reais, excluir conflitos e duplicatas, criar conjuntos estratificados, medir qualidade | [data.py](../src/sentiment/data.py) |
| Técnicas de classificação | Comparar abordagens de léxico, aprendizado supervisionado e representação semântica latente (LSA) | [comparação](assets/comparacao.png) |
| Aplicações, ferramentas e exemplos | Consumir modelo por API, painel, notebook e CSV; examinar resultados e limitações | [dashboard](assets/dashboard.png), [notebook](../notebooks/01_sentiment_lab.ipynb), [API](../src/sentiment/api.py) |

## Competências demonstradas

- Ciência de dados: formulação de problema, avaliação multiclasse, precisão, recall e F1.
- Engenharia de dados: limpeza, separação de dados, controle de duplicidade, rastreabilidade de origem.
- Desenvolvimento: Python, scikit-learn, FastAPI, HTML/CSS/JS, testes, empacotamento e CI.
- Governança de ML: documentação de versões, licença, model card e limites de uso humano.
