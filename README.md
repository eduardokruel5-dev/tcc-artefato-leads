# Projeto Streamlit — Lead Scoring B2B Completo

Este projeto transforma o código do TCC em um dashboard Streamlit mais completo, incluindo as análises e gráficos do notebook: A1, B1-B6, ranking de leads, análise individual, explicabilidade SHAP/importância e diagnóstico de perdas C1/C2.

## Como rodar no VS Code

1. Extraia o `.zip`.
2. Abra a pasta `streamlit_tcc_leads_completo` no VS Code.
3. Abra o terminal em **Terminal > New Terminal**.
4. Rode os comandos abaixo, um por vez:

```bash
python -m venv .venv
```

No Windows:

```bash
.venv\Scripts\activate
```

Instale as bibliotecas:

```bash
pip install -r requirements.txt
```

Rode o app:

```bash
streamlit run app.py
```

Se o navegador não abrir sozinho, acesse:

```text
http://localhost:8501
```

## O que há no dashboard

- **Visão geral e A1**: win rate por ano, mês e variáveis categóricas com qui-quadrado.
- **Experimentos B1-B6**: comparação por estágio do funil, algoritmos, split temporal vs aleatório, rolling window, ablation, imputação e balanceamento.
- **Ranking de leads**: score de conversão, prioridade e recomendação comercial.
- **Análise individual de lead**: comparação do lead selecionado com médias da base, médias de WON/LOST, segmentos semelhantes, variáveis numéricas e leads parecidos.
- **Explicabilidade**: importância global e explicação local por SHAP quando disponível.
- **Diagnóstico de perdas C1/C2**: taxonomia de motivos de perda e estágio de perda.
- **Exportação**: CSVs de scores, conversão por variável, taxonomia de perdas e importância SHAP.

## Observações importantes

- Para rodar os experimentos B1-B6, entre na aba **Experimentos B1-B6** e clique em **Rodar plano de experimentos B1-B6**.
- Essa etapa pode demorar alguns minutos.
- O modo rápido mantém os principais cenários e evita modelos mais lentos.
- A planilha deve ter a coluna `status` com WON/LOST ou 1/0.
- De preferência, use a mesma planilha trabalhada no notebook do TCC.

## Correção de robustez para a planilha do grupo

Esta versão inclui uma correção no pré-processamento para aceitar colunas categóricas com textos como `EXISTING_ACCOUNT`, booleanos (`True/False`) e valores vazios misturados. Assim, o app evita o erro `Cannot use constant strategy with non-numeric data` ao treinar o modelo.
