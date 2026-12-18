# Relatório de validação local — 18/12/2026

## Ambiente

Linux, Python 3.12.16, scikit-learn 1.8.0, pandas 2.2.3 e NumPy 2.3.5. As versões utilizadas no treinamento constam no manifesto.

| Verificação | Resultado | Evidência |
|---|---|---|
| Corpus real e amostragem | 132.373 registros lidos, 36.000 amostrados | [treino](evidencias/treino.txt) |
| Treino dos quatro candidatos supervisionados + dois baselines | Executado e avaliado | [métricas](../artifacts/metrics.json) |
| Teste isolado do vencedor | 5.400 textos; macro F1 70,51%; acurácia 80,46% | [gráfico](assets/confusao.png) |
| Testes unitários/integrados e smoke test de treinamento | 41 aprovados; cobertura 96,21% | [pytest](evidencias/pytest.txt) |
| Lint Ruff | Aprovado | [ruff](evidencias/ruff.txt) |
| API + dashboard | Chromium headless local, endpoints HTTP reais, 0 erros JS | [browser](evidencias/browser.txt), [captura](assets/dashboard.png) |
| Lote CSV | Seis entradas fictícias classificadas | [saída](evidencias/demo-predicoes.csv) |
| Notebook | Cinco células de código executadas em IPython; kernel externo Jupyter não iniciado por restrição de sockets | [notebook](../notebooks/01_sentiment_lab.ipynb), [log](evidencias/notebook.txt) |
| Certificado | PDF oficial de duas páginas obtido do emissor | [arquivo](evidencias/certificado-ufrgs.pdf) |
| Dockerfile e smoke HTTP | Hadolint aprovado, seis checks HTTP aprovados em processo local; build e container nativos aguardam daemon | [Dockerfile](../Dockerfile), [evidência](evidencias/docker-validacao.txt), [smoke](evidencias/smoke-http.txt) |
| CI | Actionlint aprovado; job de qualidade reproduzido localmente; dois jobs hospedados automáticos após publicação | [workflow](../.github/workflows/ci.yml), [evidência](evidencias/ci-validacao.txt) |

Os 41 testes passaram com dois avisos de depreciação das dependências (AnyIO/Pytest e Starlette/httpx); não são falhas. A cobertura refere-se às linhas Python de `src/sentiment`, não ao frontend, Docker ou infraestrutura.

Os logs locais são exportados sem caminhos absolutos do ambiente. A execução no GitHub ocorre quando o repositório é publicado. A aplicação é uma demonstração local não comercial; não foi implantada como serviço público. O certificado não equivale a certificação profissional do projeto ou à avaliação de adequação em produção.

## Revisão de infraestrutura

- Docker 28.5.2: cliente e daemon obtidos do pacote oficial. A inicialização do daemon em ambiente isolado foi bloqueada pela criação de socket Unix (Operation not permitted). Não ocorreu build nem execução de contêiner. O Dockerfile, agora com UID/GID numéricos sem root e healthcheck, passou no Hadolint.
- O script HTTP foi executado contra a API Uvicorn local e passou em seis verificações. O mesmo script roda contra o contêiner real no GitHub.
- O YAML passou no actionlint. O script de qualidade executou lint, 41 testes, cobertura de 96,21% e validação de seis predições CSV, também em ambiente virtual limpo com instalação das dependências declaradas (um aviso de depreciação, nenhuma falha). A API pública do GitHub retornou HTTP 404 para o endereço previsto, e a CLI não tinha sessão autenticada; portanto não foi possível disparar ou verificar um run hospedado. Ao publicar, o workflow será executado automaticamente.
