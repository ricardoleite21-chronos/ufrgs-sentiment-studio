# Sentiment Lab BR | Análise de Sentimentos em Computação — UFRGS

[![UFRGS · Lúmina](https://img.shields.io/badge/UFRGS-L%C3%BAmina-173F68?style=flat-square)](https://lumina.ufrgs.br/)
[![Certificação](https://img.shields.io/badge/Certificado-20h%20%7C%20100%25-198754?style=flat-square)](docs/evidencias/certificado-ufrgs.pdf)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Dockerfile-lint%20aprovado-2496ED?style=flat-square&logo=docker&logoColor=white)](docs/evidencias/docker-validacao.txt)
[![CI GitHub Actions](https://github.com/ricardoleite21-chronos/ufrgs-sentiment-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/ricardoleite21-chronos/ufrgs-sentiment-studio/actions/workflows/ci.yml)
[![Testes locais](https://img.shields.io/badge/Testes%20locais-41%20aprovados-198754?style=flat-square)](docs/evidencias/pytest.txt)
[![Coverage](https://img.shields.io/badge/Cobertura-96.21%25-198754?style=flat-square)](docs/evidencias/pytest.txt)
[![Macro F1](https://img.shields.io/badge/Macro%20F1%20teste-70.51%25-147D82?style=flat-square)](artifacts/metrics.json)

**Laboratório de NLP aplicado à análise de avaliações de consumidores em português brasileiro.** Uma solução educacional de ponta a ponta que classifica textos como positivos, neutros ou negativos, compara técnicas de classificação, documenta métricas e expõe inferências via API, processamento em lote e interface web.

Projeto de portfólio independente de **Ricardo Oliveira Junqueira Leite**, inspirado na formação de Análise de Sentimentos em Computação da UFRGS. Não é um produto comercial nem um trabalho oficial da universidade.

## Demonstração

![Painel Sentiment Lab BR executado localmente](docs/assets/dashboard.png)

## Certificação acadêmica

| Informação | Evidência |
|---|---|
| Instituição | Universidade Federal do Rio Grande do Sul (UFRGS) — Lúmina |
| Curso | Análise de Sentimentos em Computação |
| Carga horária | 20 horas |
| Período | 11 a 18 de maio de 2021 |
| Aproveitamento | 100% |
| Código | `1209a290-b83c-11eb-beab-69923fc03975` |
| Certificado | [PDF oficial (2 páginas)](docs/evidencias/certificado-ufrgs.pdf) |
| Verificação | [Validador público UFRGS/Lúmina](https://lumina.ufrgs.br/mod/simplecertificate/verify.php?code=1209a290-b83c-11eb-beab-69923fc03975) |

O PDF é a segunda via identificada como **CÓPIA** pelo sistema emissor. O projeto foi desenvolvido posteriormente como demonstração prática das competências, com avaliação local em dezembro de 2026.

## Alinhamento com o curso

| Conteúdo da certificação | Aplicação no projeto |
|---|---|
| Conceitos básicos de análise de sentimentos | Polaridade em três classes, definição de tarefa e limitações |
| Processamento de linguagem natural | Normalização Unicode, preservação de negação, TF-IDF e n-gramas |
| Etapas da análise de sentimentos | Ingestão, controle de qualidade, amostragem estratificada e separação treino/validação/teste |
| Técnicas de classificação | Baselines majoritário e léxico; Naive Bayes, regressão logística, LSA e combinação de features |
| Aplicações, ferramentas e exemplos | API REST, dashboard, notebook, lote CSV e interpretação local |

Consulte [a trilha de aprendizagem e a relação com o certificado](docs/trilha.md).

## Arquitetura

```mermaid
flowchart LR
  A[B2W-Reviews01] --> B[Limpeza e normalização]
  B --> C[Deduplicação e amostra]
  C --> D[Train 70%]
  C --> E[Val 15%]
  C --> F[Test 15%]
  D --> G[Seis abordagens]
  E --> H[Seleção por macro F1]
  G --> H
  H --> I[Modelo selecionado]
  F --> J[Avaliação isolada]
  I --> J
  I --> K[API FastAPI]
  I --> L[Processamento CSV]
  K --> M[Interface web]
  J --> N[Métricas e relatórios]
```

## Dados reais e metodologia

A fonte é o [B2W-Reviews01](https://github.com/americanas-tech/b2w-reviews01), corpus de avaliações de e-commerce brasileiro publicado por Real, Oshiro e Mafra (2019). A polaridade é aproximada pela nota: 1–2 = negativo, 3 = neutro, 4–5 = positivo. Não é anotação manual independente.

| Etapa | Quantidade |
|---|---:|
| Registros de origem | 132.373 |
| Elegíveis antes da deduplicação | 129.097 |
| Removidos por conflito de rótulo | 50 |
| Textos únicos elegíveis | 126.673 |
| Amostra estratificada (seed 42) | 36.000 |
| Treino / validação / teste | 25.200 / 5.400 / 5.400 |
| Duplicatas normalizadas entre conjuntos | 0 |

O pipeline ajusta os vetorizadores somente no treino; compara candidatos na validação; avalia apenas o modelo selecionado no teste. A fonte integral não é redistribuída no repositório.

## Resultados obtidos

| Abordagem | Macro F1 na validação |
|---|---:|
| Classe majoritária | 25,46% |
| Léxico de polaridade | 50,13% |
| TF-IDF + Naive Bayes | 64,86% |
| TF-IDF + regressão logística | 69,22% |
| LSA + regressão logística | 65,52% |
| **TF-IDF de palavras e caracteres + regressão logística** | **69,68%** |

![Comparação dos candidatos em validação](docs/assets/comparacao.png)

**Modelo selecionado — 5.400 exemplos no teste isolado**

| Métrica | Resultado |
|---|---:|
| Acurácia | 80,46% |
| Macro F1 | 70,51% |
| F1 ponderado | 80,96% |
| F1 negativo | 83,97% |
| F1 neutro | 39,45% |
| F1 positivo | 88,10% |

![Matriz de confusão do conjunto de teste](docs/assets/confusao.png)

A classe neutra apresenta desempenho inferior, o que justifica análise de erros e revisão humana. O limiar de 0,55 cobre 90,24% do teste, com 84,05% de acurácia no subconjunto coberto; as probabilidades não são calibradas. Consulte [métricas completas](artifacts/metrics.json) e [model card](docs/model-card.md).

## Executar localmente

Python 3.12. Sem conta cloud, token ou acesso pago. Os comandos devem ser executados na raiz do repositório.

```bash
git clone https://github.com/ricardoleite21-chronos/ufrgs-sentiment-studio.git
cd ufrgs-sentiment-studio
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-deps
python -m uvicorn sentiment.api:create_app --factory --host 127.0.0.1 --port 8000
```

Abra [http://127.0.0.1:8000](http://127.0.0.1:8000) ou [Swagger](http://127.0.0.1:8000/docs). O modelo e suas métricas já estão versionados; não é necessário baixar os dados para inferência.

| Endpoint | Finalidade |
|---|---|
| GET `/health` | Status do modelo |
| GET `/api/metrics` | Métricas, distribuição e avaliação |
| POST `/api/predict` | Polaridade, probabilidades e contribuição dos termos |
| POST `/api/batch` | Até 200 textos e distribuição de classes |

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"Produto excelente, chegou antes do prazo."}'
```

### Lote CSV

```bash
python -m sentiment.batch --input data/demo.csv --output outputs/predicoes.csv
```

Exemplo de saída: [predições demonstrativas](docs/evidencias/demo-predicoes.csv). A saída não replica o texto original.

### Reproduzir treinamento e gráficos

```bash
python -m sentiment.train --download --max-rows 36000
python -m sentiment.report
```

Leia [origem, licença e integridade do corpus](data/README.md) antes do download. O modelo local usa os artefatos versionados, que são substituídos ao treinar novamente.

### Notebook

```bash
python -m pip install -r requirements-notebook.txt
python -m jupyter notebook notebooks/01_sentiment_lab.ipynb
```

### Testes e qualidade

```bash
bash scripts/validate-ci.sh
```

### Docker — build e validação automatizada

```bash
docker build -t sentiment-lab-br .
docker run --rm -p 127.0.0.1:8000:8000 sentiment-lab-br
```

O comando abaixo constrói a imagem, inicia um contêiner isolado, testa a API via HTTP, verifica o UID sem privilégios e exige healthcheck saudável. Funciona com Docker Engine disponível e Bash.

```bash
bash scripts/smoke-docker.sh
```

### CI no GitHub Actions

O [workflow](.github/workflows/ci.yml) dispara automaticamente no push e pull request, ou manualmente em **Actions → Sentiment Lab quality → Run workflow**. São dois jobs independentes: qualidade Python (lint, testes, cobertura, lote) e Docker (build, execução real, healthcheck e seis verificações HTTP). Cada job publica as próprias evidências. A badge acima é dinâmica e reflete o resultado no GitHub; os resultados locais não equivalem a uma execução hospedada.

[Execuções do workflow](https://github.com/ricardoleite21-chronos/ufrgs-sentiment-studio/actions/workflows/ci.yml).

## Organização

```text
artifacts/             # Modelo treinado, métricas e licença
data/                  # Exemplo fictício e instruções de dataset
docs/                  # Evidências, ementa, model card e gráficos
notebooks/             # Análise exploratória das métricas e inferência
src/sentiment/         # Pipeline NLP, API, lote e frontend
tests/                 # Testes unitários, integração e smoke test
scripts/               # Validação CI e smoke tests HTTP/Docker
.github/workflows/     # CI de qualidade
```

## Auditoria de qualidade

| Componente | Estado |
|---|---|
| Ingestão, treino e avaliação com dados reais | Executado |
| 41 testes automatizados | Aprovados — cobertura 96,21% |
| Ruff | Aprovado |
| API, dashboard e processamento em lote | Executados localmente |
| Notebook | Células executadas em IPython; kernel Jupyter externo não validado |
| Certificado | PDF oficial incluído |
| Docker | Dockerfile aprovado no Hadolint; 6 checks HTTP locais aprovados; build/run nativos aguardam runner Docker |
| GitHub Actions | YAML aprovado no actionlint e job de qualidade executado localmente; execução hospedada após publicação |

[Relatório de validação](docs/validacao.md) · [Evidências](docs/evidencias/) · [Model card](docs/model-card.md)

## Licenças, referências e uso responsável

- Código original: [MIT](LICENSE).
- B2W-Reviews01 e artefatos derivados distribuídos: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Ver [atribuição e condições](artifacts/LICENSE.md). Não usar o modelo distribuído em produção comercial sem autorização/licenciamento adequado.
- Certificado: documento emitido pela UFRGS, incluído como comprovação pessoal; não é abrangido pela licença MIT.
- O modelo classifica opiniões de um domínio histórico específico, não emoções humanas, nem intenção. Não use em decisões de alto impacto sobre pessoas, avaliação de trabalhadores ou inferências sensíveis.

**Autor:** [Ricardo Oliveira Junqueira Leite](https://github.com/ricardoleite21-chronos) · [LinkedIn](https://www.linkedin.com/in/ricardo-oliveira-junqueira-leite/)
