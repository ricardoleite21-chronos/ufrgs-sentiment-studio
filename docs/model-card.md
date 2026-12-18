# Model card — Word + char Logistic Regression

## Contexto e propósito

Modelo supervisionado em português brasileiro, destinado a educação e experimentação no domínio de avaliações históricas de e-commerce. A classificação usa categorias derivadas das estrelas (1–2, 3, 4–5); não se trata de detecção de emoções ou verdade objetiva sobre intenção.

## Dados e avaliação

- 132.373 avaliações de origem; 126.673 textos únicos elegíveis; amostra estratificada de 36.000 com seed 42.
- 25.200 treino, 5.400 validação, 5.400 teste. Os vetorizadores aprendem apenas no treino.
- Baselines majoritário e léxico; candidatos de Naive Bayes, regressão logística com palavras, combinação palavras/caracteres e LSA.
- Escolha entre modelos treináveis baseada em macro F1 na validação; o teste é reservado ao vencedor.
- O modelo vencedor usa palavras 1–2 gramas, caracteres 3–5 gramas e regressão logística com pesos de classe balanceados.

| Classe | Suporte no teste | F1 |
|---|---:|---:|
| Negativo | 1.390 | 83,97% |
| Neutro | 675 | 39,45% |
| Positivo | 3.335 | 88,10% |

Acurácia: 80,46%; macro F1: 70,51%; F1 ponderado: 80,96%. Resultados e recortes por categoria e comprimento: [metrics.json](../artifacts/metrics.json).

## Interpretação e revisão

A API destaca termos de palavras com contribuição positiva dos coeficientes locais em relação à segunda classe. N-gramas de caracteres não aparecem na explicação visual para preservar legibilidade. A interpretação é parcial; não é causalidade nem garantia da previsão.

Limiar ilustrativo de 0,55: quando a probabilidade máxima fica abaixo, recomenda-se revisão humana. Cobertura no teste: 90,24%; acurácia entre os cobertos: 84,05%. Probabilidades não calibradas; classe neutra é particularmente desafiadora.

## Limitações e riscos

- Rótulos aproximados por estrelas: podem não corresponder ao sentimento expresso.
- Avaliações de 2018, de uma única fonte; não foi medida generalização temporal, regional ou entre domínios.
- Desbalanceamento, ambiguidade, sarcasmo, ironia, negadores complexos e opiniões mistas podem causar erros.
- A separação evita duplicatas normalizadas exatas; não garante remoção de paráfrases ou agrupamento por usuário/produto, pois esses campos não são utilizados.
- Nenhuma avaliação de equidade demográfica foi realizada. Não utilizar para decisões automatizadas de alto impacto ou avaliação individual de pessoas.
- O corpus e os artefatos derivados são não comerciais. Não declarar conformidade com políticas ou produção certificada.

## Segurança e reprodução

A aplicação verifica a versão do scikit-learn e o SHA-256 em relação ao manifesto antes de carregar o modelo. Isso detecta divergência entre arquivos, mas não autentica a origem de um manifesto alterado. Joblib usa pickle: nunca carregue artefatos ou manifestos não confiáveis. A interface/API é de demonstração local; não inclui autenticação, TLS, rate limit, observabilidade produtiva nem validação de infraestrutura de nuvem.
