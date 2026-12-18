# Fonte e dados

- Corpus: B2W-Reviews01, avaliações de consumidores de e-commerce brasileiro (2018).
- Origem: [repositório original](https://github.com/americanas-tech/b2w-reviews01).
- Referência: Real, L.; Oshiro, M.; Mafra, A. (2019). *B2W-Reviews01: An Open Product Reviews Corpus*. Proceedings of the XII Symposium in Information and Human Language Technology (STIL).
- Licença original: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Atribuição e compartilhamento pela mesma licença, sem uso comercial.
- Colunas lidas: `review_text`, `overall_rating` e `site_category_lv1`. As demais (p.ex. metadados de avaliadores) não são carregadas no pipeline.
- O CSV original não está incluído. Para reproduzir: `python -m sentiment.train --download --max-rows 36000`.
- O download padrão é salvo em `data/raw/B2W-Reviews01.csv`, ignorado pelo Git.
- SHA-256 do arquivo utilizado: `821fb0bf9f7230b0fba4e4f9fadd75a66d1a9ff0b1657810791d33007eb2ab38`. Compare com `artifacts/metrics.json` após reproduzir; o upstream pode mudar.
- `demo.csv` contém seis frases fictícias originais, distribuídas pela licença MIT do código.

A normalização mascara links, e-mails e números e não garante anonimização absoluta. Nenhum comentário real nem metadado individual do corpus é publicado nas evidências; o vocabulário aprendido pode conter termos frequentes da fonte. Não inclua dados pessoais nas entradas do serviço.
