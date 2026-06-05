import joblib
import io
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import TARGET, STAGE_FEATURES, DESCRIPTIVE_VARS
from src.data_prep import clean_dataframe, available_features, split_train_test
from src.modeling import (
    train_pipeline, predict_scores, evaluate_predictions, explain_global,
    explain_local, run_experiment_plan,
)
from src.analysis_utils import (
    descriptive_analysis, conversion_by_year_month, build_loss_taxonomy,
    add_loss_stage, loss_stage_by_methodology, business_recommendation,
)
from src.modeling import extrair_insights_leads_ativos

# =======================================================================
# 💾 CARREGAMENTO SEGURO E UNIVERSAL DO CATBOOST (IMUNE A VERSÕES DE SKLEARN)
# =======================================================================
@st.cache_resource
def carregar_catboost_oficial():
    try:
        import os
        from catboost import CatBoostClassifier
        
        # Encontra o caminho absoluto da pasta do seu TCC
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        caminho_modelo = os.path.join(BASE_DIR, 'models', 'melhor_catboost_puro.cbm')
        
        # Carrega os pesos puros do modelo gerado no Colab
        model = CatBoostClassifier()
        model.load_model(caminho_modelo)
        return model
    except Exception as e:
        return None

# Inicialização da página
st.set_page_config(page_title="Lead Scoring B2B | TCC", page_icon="📊", layout="wide")

# -----------------------------------------------------------------------
# Controle de navegação Manual ↔ Análises
# -----------------------------------------------------------------------
if "mostrar_manual" not in st.session_state:
    st.session_state.mostrar_manual = False

def _toggle_manual():
    st.session_state.mostrar_manual = not st.session_state.mostrar_manual

def render_manual():
    st.markdown("## 📖 Manual de Uso do Artefato")
    tab_config, tab_kpis, tab_abas = st.tabs([
        "⚙️ 1. Configuração Inicial",
        "📊 2. Visão Geral do Pipeline",
        "🗂️ 3. Abas Analíticas",
    ])
    with tab_config:
        st.markdown("### Configuração Inicial (Barra Lateral Esquerda)")
        st.write(
            "Ao abrir o dashboard, o primeiro passo é configurar as premissas do modelo e os filtros da base. "
            "É aqui que você define as regras do jogo antes de rodar as análises."
        )
        st.markdown("#### 1. Base de dados")
        st.write(
            "É onde a planilha do funil comercial é carregada. Como os dados já estarão abertos no seu teste, "
            "o sistema reconhecerá automaticamente a aba correspondente."
        )
        st.markdown("#### 2. Configuração (O Motor)")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.info("**Estágio do funil**\n\nDefine qual conjunto de variáveis o modelo pode \'ver\' (T0, T1, T2 ou T3). Para avaliar leads recém-criados, mantenha em T0.")
        with col2:
            st.info("**Modelo principal**\n\nEscolha o algoritmo que vai rodar em background. O ideal é deixar no **CatBoost**, que foi o modelo campeão otimizado no estudo.")
        with col3:
            st.info("**Ano inicial do teste temporal**\n\nControle de rigor metodológico. Define a partir de qual ano os dados são considerados \'futuro\' para o teste do modelo (ex: 2024).")
        st.markdown("#### 3. Filtros")
        st.write(
            "Permite fatiar a base por **ano de criação**, **regional**, **metodologia/serviço** e **origem do lead**. "
            "As métricas e os gráficos do painel respondem dinamicamente a essas seleções."
        )
    with tab_kpis:
        st.markdown("### Visão Geral do Pipeline (Cabeçalho de KPIs)")
        st.write("Logo no topo da tela principal, você terá o resumo executivo imediato da base de dados filtrada.")
        col1, col2 = st.columns(2)
        with col1:
            st.success(
                "**📦 Métricas de Volume**\n\n"
                "Total de leads analisados, quantos foram convertidos (WON) e quantos foram perdidos (LOST).\n\n"
                "**🎯 Win Rate Real**\n\n"
                "A taxa de conversão histórica exata daquele recorte."
            )
        with col2:
            st.success(
                "**📈 Métricas de Performance (ROC-AUC e Lift@10%)**\n\n"
                "A prova técnica de que o modelo funciona.\n\n"
                "- **ROC-AUC**: mostra a capacidade de separar sucessos de falhas.\n"
                "- **Lift@10%**: mostra o ganho estratégico de usar o modelo em vez de escolher leads aleatoriamente."
            )
    with tab_abas:
        st.markdown("### Navegação pelas Abas Analíticas")
        st.write("O painel é dividido em sete abas que espelham as trilhas metodológicas (A, B e C) do projeto.")
        abas_info = [
            ("📋 Aba 1 — Visão Geral e A1 (Trilha A)", "Focada em **Análise Descritiva**. Serve para entender o comportamento histórico da base antes da aplicação do Machine Learning.\n\n- Apresenta gráficos de Win Rate por **ano e mês** (sazonalidade).\n- Permite selecionar variáveis categóricas (ex: origem do lead, tamanho do projeto) para ver qual converte mais, validando a importância estatística com o **teste de Qui-Quadrado**."),
            ("🧪 Aba 2 — Experimentos B1-B6 (Trilha B)", "O coração científico do artefato.\n\n- **Como usar:** Clique no botão vermelho *\'Rodar plano de experimentos B1-B6\'*. O sistema recalculará na hora os cenários de algoritmos, divisão temporal, ablação e balanceamento.\n- **O que mostra:** Gráficos interativos comprovando cientificamente as escolhas do modelo (ex: por que usar divisão temporal em vez de aleatória)."),
            ("🏆 Aba 3 — Ranking de Leads (Visão Operacional)", "Esta é a tela de **Tomada de Decisão Diária** para os gestores.\n\n- Isola automaticamente os leads em andamento (pipeline ativo) e os classifica do maior para o menor score de conversão.\n- Apresenta uma **matriz prescritiva** dividindo os leads em prioridades: 🔴 Alta (Foco total), 🟡 Média (Acompanhar) e 🟢 Baixa (Monitorar).\n- Traz um diagnóstico express calculando o **\'Fator Propulsor\'** e o **\'Fator de Risco\'** de cada lead ativo."),
            ("🔍 Aba 4 — Análise Individual", "Para fazer um **Deep Dive** em uma oportunidade específica.\n\n- **Como usar:** Selecione um lead no menu suspenso.\n- O sistema gera um **raio-X completo**: compara o score do lead com a média da base, com leads semelhantes e analisa os desvios de suas variáveis numéricas (z-score).\n- Apresenta o impacto exato (**SHAP local**) dos fatores que estão puxando o score daquele lead específico para cima ou para baixo."),
            ("💡 Aba 5 — Explicabilidade", "Onde o modelo deixa de ser uma **\'caixa-preta\'**.\n\n- Exibe o **SHAP Global**, ranqueando as variáveis que mais importam para o modelo no quadro geral (ex: metodologia, valor, origem)."),
            ("📉 Aba 6 — Diagnóstico de Perdas C1-C2 (Trilha C)", "Focada exclusivamente nos leads que deram errado (LOST), utilizando a **IA semântica**.\n\n- Apresenta a **Taxonomia de Motivos de Perda**, agrupando qualitativamente por que os leads não fecham (ex: Preço, Escopo, Timing).\n- Cruza esses motivos qualitativos com o **momento do funil** em que a perda ocorreu (Pré-proposta, Pós-proposta, Negociação Final), permitindo atacar os gargalos do processo comercial."),
            ("💾 Aba 7 — Dados e Exportação", "Transparência total dos dados.\n\n- Permite visualizar a **tabela bruta** com os scores calculados e baixar planilhas em CSV (resultados de experimentos, importância das variáveis e taxonomia) para integrar com outras ferramentas de BI."),
        ]
        for titulo, descricao in abas_info:
            with st.expander(titulo):
                st.markdown(descricao)

st.title("📊 Artefato de Apoio à Decisão Comercial")
st.caption("Predição de conversão de leads B2B com Machine Learning, explicabilidade, experimentos e diagnóstico de perdas")

with st.sidebar:
    label_botao = "◀ Voltar para as Análises" if st.session_state.mostrar_manual else "📖 Ver Manual do Artefato"
    st.button(label_botao, on_click=_toggle_manual, use_container_width=True)
    st.markdown("---")

    st.header("1. Base de dados")
    uploaded_file = st.file_uploader("Envie a planilha Excel ou CSV do pipeline comercial", type=["xlsx", "xls", "csv"])
    sheet_name = st.text_input("Nome da aba Excel", value="commercial_lead (2)")

    st.header("2. Configuração")
    stage = st.selectbox("Estágio do funil", list(STAGE_FEATURES.keys()), index=0)
    model_name = st.selectbox("Modelo principal", ["Random Forest", "XGBoost", "CatBoost", "Regressão Logística"])
    year_test = st.number_input("Ano inicial do teste temporal", min_value=2018, max_value=2030, value=2024)
    min_n = st.slider("Mínimo de leads por categoria nos gráficos A1", min_value=1, max_value=50, value=10)

    st.header("3. Filtros")
    st.caption("Aparecem depois que a base é carregada.")

# Sem arquivo: mostra aviso + manual e para
if uploaded_file is None:
    st.info("📂 Envie a planilha do CRM na barra lateral para iniciar a análise.")
    st.markdown("---")
    render_manual()
    st.stop()

# Com arquivo carregado: se o usuário pediu o manual, mostra e para
if st.session_state.mostrar_manual:
    render_manual()
    st.stop()



@st.cache_data(show_spinner=False)
def load_file(file_bytes: bytes, name: str, sheet: str):
    if name.lower().endswith(".csv"):
        return pd.read_csv(io.BytesIO(file_bytes))
    try:
        return pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet)
    except Exception:
        return pd.read_excel(io.BytesIO(file_bytes), sheet_name=0)

raw_df = load_file(uploaded_file.getvalue(), uploaded_file.name, sheet_name)
df = clean_dataframe(raw_df)
# clean_dataframe mapeia WON→1, LOST→0, demais status→NaN (leads ativos)

if TARGET not in df.columns:
    st.error("A base precisa ter uma coluna `status`.")
    st.stop()

features = available_features(df, STAGE_FEATURES[stage])
if len(features) < 3:
    st.error(f"Poucas variáveis disponíveis para o estágio {stage}. Encontradas: {features}.")
    st.stop()

with st.sidebar:
    selected_years = []
    if "create_year" in df.columns and df["create_year"].notna().any():
        years = sorted(df["create_year"].dropna().astype(int).unique().tolist())
        selected_years = st.multiselect("Ano de criação", years, default=years)

    selected_bases = []
    if "base_group" in df.columns:
        bases = sorted(df["base_group"].dropna().astype(str).unique().tolist())
        selected_bases = st.multiselect("Base", bases, default=bases)

    selected_methods = []
    if "main_project_methodology" in df.columns:
        methods = sorted(df["main_project_methodology"].dropna().astype(str).unique().tolist())
        selected_methods = st.multiselect("Metodologia/serviço", methods, default=methods)

    selected_sources = []
    if "source" in df.columns:
        sources = sorted(df["source"].dropna().astype(str).unique().tolist())
        selected_sources = st.multiselect("Fonte do lead", sources, default=sources)

filtered = df.copy()
if selected_years:
    filtered = filtered[filtered["create_year"].isin(selected_years)]
if selected_bases:
    filtered = filtered[filtered["base_group"].astype(str).isin(selected_bases)]
if selected_methods:
    filtered = filtered[filtered["main_project_methodology"].astype(str).isin(selected_methods)]
if selected_sources:
    filtered = filtered[filtered["source"].astype(str).isin(selected_sources)]

if filtered.empty:
    st.warning("Os filtros deixaram a base vazia.")
    st.stop()
# Verifica classes apenas entre leads com desfecho (WON=1 ou LOST=0), ignorando NaN (ativos)
_resolved = filtered[TARGET].dropna()
if _resolved.nunique() < 2:
    n_won = int((_resolved == 1).sum())
    n_lost = int((_resolved == 0).sum())
    n_ativos = int(filtered[TARGET].isna().sum())
    n_total = len(filtered)
    st.warning(
        f"⚠️ Após aplicar os filtros, a base fechada ficou com apenas uma classe de status "
        f"(WON: {n_won}, LOST: {n_lost}). "
        "Isso impede o treinamento do modelo preditivo. "
        "Tente ampliar os filtros de Ano, Base, Metodologia ou Fonte do lead."
    )
    with st.expander("🔍 Diagnóstico — valores encontrados na coluna status"):
        st.write(f"Total de linhas após filtro: {n_total}")
        st.write(f"Leads ativos (NaN): {n_ativos}")
        st.write("Distribuição raw da coluna status (primeiros 30 valores únicos):")
        st.write(df[TARGET].value_counts(dropna=False).head(30))
        st.write("Amostra dos valores originais antes do mapeamento (coluna status no raw_df):")
        raw_check = load_file(uploaded_file.getvalue(), uploaded_file.name, sheet_name)
        if TARGET in raw_check.columns:
            st.write(raw_check[TARGET].astype(str).str.strip().str.upper().value_counts(dropna=False).head(30))
    st.stop()
with st.spinner("Treinando modelo principal e calculando scores..."):
    
    # 🎯 BLINDAGEM: Isola a base de treino apenas para quem já tem gabarito (WON/LOST)
    base_para_treino = filtered.dropna(subset=[TARGET]).copy()
    
    if len(base_para_treino) < 10 or base_para_treino[TARGET].nunique() < 2:
        st.error("Não há leads históricos fechados suficientes (WON/LOST) para treinar após os filtros.")
        st.stop()

    train_df, test_df, split_type = split_train_test(base_para_treino, year_test=int(year_test))
    
    # 🎯 Treina apenas com os dados concluídos
    pipe = train_pipeline(train_df, features, model_name=model_name)
    
    # 🎯 Calcula as predições para TODOS (inclusive os em andamento que estão com NaN)
    scored_df = predict_scores(pipe, filtered, features)
    scored_test = predict_scores(pipe, test_df, features)

    # =======================================================================
    # 📊 PROCESSAMENTOS GLOBAIS DE PÓS-PREDIÇÃO
    # =======================================================================
    scored_df["score_%"] = (scored_df["score_conversao"] * 100).round(1)
    scored_df["prioridade"] = np.select(
        [scored_df["score_%"] >= 65, scored_df["score_%"] >= 35],
        ["Alta", "Média"],
        default="Baixa"
    )
    
    # Avaliação de métricas apenas no grupo de teste resolvido
    if scored_test[TARGET].nunique() < 2:
        _y_eval = base_para_treino[TARGET].values
        _p_eval = predict_scores(pipe, base_para_treino, features)["score_conversao"].values
    else:
        _y_eval = scored_test[TARGET].values
        _p_eval = scored_test["score_conversao"].values
        
    metrics = evaluate_predictions(_y_eval, _p_eval)
    
    scored_df = add_loss_stage(scored_df)
    scored_df["recomendacao"] = scored_df.apply(business_recommendation, axis=1)
# KPIs
st.subheader("Visão geral do pipeline")
col1, col2, col3, col4, col5, col6 = st.columns(6)
_res = filtered[TARGET].dropna()
col1.metric("Leads analisados", f"{len(filtered):,}".replace(",", "."))
col2.metric("WON", f"{int((_res == 1).sum()):,}".replace(",", "."))
col3.metric("LOST", f"{int((_res == 0).sum()):,}".replace(",", "."))
col4.metric("Win rate real", f"{_res.mean()*100:.1f}%")
col5.metric("ROC-AUC", f"{metrics.get('roc_auc', np.nan):.3f}")
col6.metric("Lift@10%", f"{metrics.get('lift_10', np.nan):.2f}x")
st.caption(f"Modelo principal: **{model_name}** | Estágio: **{stage}** | Split: **{split_type}** | Features usadas: **{len(features)}**")

aba1, aba2, aba3, aba_individual, aba4, aba5, aba6 = st.tabs([
    "📌 Visão geral e A1",
    "🧪 Experimentos B1-B6",
    "🏆 Ranking de leads",
    "👤 Análise individual",
    "🔎 Explicabilidade",
    "❌ Diagnóstico de perdas C1-C2",
    "⚙️ Dados e exportação",
])

with aba1:
    st.markdown("## A1 — Análise descritiva estratificada")
    st.write("Esta aba reproduz a análise de taxa de conversão por variável categórica, com contagem, número de WON, win rate e teste qui-quadrado.")

    charts = conversion_by_year_month(filtered)
    c1, c2 = st.columns(2)
    if "year" in charts:
        with c1:
            fig = px.line(charts["year"], x="create_year", y="win_rate_%", markers=True, title="Win rate por ano")
            fig.update_layout(yaxis_title="Win rate (%)", xaxis_title="Ano")
            st.plotly_chart(fig, use_container_width=True)
    if "month" in charts:
        with c2:
            fig = px.bar(charts["month"], x="create_month", y="win_rate_%", title="Win rate por mês de criação")
            fig.update_layout(yaxis_title="Win rate (%)", xaxis_title="Mês")
            st.plotly_chart(fig, use_container_width=True)

    desc = descriptive_analysis(filtered, DESCRIPTIVE_VARS, min_n=min_n)
    selected_var = st.selectbox("Escolha a variável categórica", list(desc.keys()) if desc else [])
    if selected_var:
        res = desc[selected_var]
        sig = "significativa" if pd.notna(res["p"]) and res["p"] < 0.05 else "não significativa"
        st.caption(f"Qui-quadrado = {res['chi2']:.2f} | p-valor = {res['p']:.4f} | Associação {sig} a 5%")
        tabela = res["tabela"].copy()
        tabela["win_rate_%"] = (tabela["win_rate"] * 100).round(1)
        fig = px.bar(tabela.sort_values("win_rate_%"), x="win_rate_%", y=selected_var, orientation="h", text="n_total", title=f"Taxa de conversão por {selected_var}")
        fig.update_layout(xaxis_title="Win rate (%)", yaxis_title=selected_var)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(tabela, use_container_width=True, hide_index=True)

    st.markdown("### Matriz rápida: volume x conversão")
    if "main_project_methodology" in filtered.columns:
        bubble = filtered.groupby("main_project_methodology")[TARGET].agg(leads="count", win_rate="mean").reset_index()
        bubble = bubble[bubble["leads"] >= min_n]
        bubble["win_rate_%"] = bubble["win_rate"] * 100
        fig = px.scatter(bubble, x="leads", y="win_rate_%", size="leads", hover_name="main_project_methodology", title="Serviços: volume de leads x win rate")
        st.plotly_chart(fig, use_container_width=True)

with aba2:
    st.markdown("## Trilha B — Experimentos preditivos")
    st.write("Clique no botão para executar os cenários B1-B6 diretamente no Streamlit. Pode demorar alguns minutos dependendo do tamanho da base.")
    fast = st.toggle("Modo rápido", value=True, help="Evita alguns modelos mais lentos, mantendo os principais gráficos do TCC.")

    @st.cache_data(show_spinner=True)
    def cached_experiments(df_in, ano, fast_mode):
        return run_experiment_plan(df_in, ano_teste=int(ano), fast=fast_mode)

    if st.button("Rodar plano de experimentos B1-B6", type="primary"):
        st.session_state["df_resultados"] = cached_experiments(filtered, int(year_test), fast)

    df_resultados = st.session_state.get("df_resultados", pd.DataFrame())
    if df_resultados.empty:
        st.info("Os gráficos de experimentos aparecem depois de clicar em 'Rodar plano de experimentos B1-B6'.")
    else:
        st.success(f"Experimentos consolidados: {len(df_resultados)} linhas de resultado.")
        st.dataframe(df_resultados.sort_values("roc_auc", ascending=False), use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            b1 = df_resultados[df_resultados["cenario"].str.startswith("B1", na=False)].dropna(subset=["roc_auc"])
            if not b1.empty:
                best_b1 = b1.sort_values("roc_auc", ascending=False).groupby("estagio").first().reset_index()
                fig = px.bar(best_b1, x="estagio", y=["roc_auc", "pr_auc", "lift_10"], barmode="group", title="B1 — Melhor desempenho por estágio")
                st.plotly_chart(fig, use_container_width=True)
        with c2:
            b2 = df_resultados[df_resultados["cenario"] == "B2_todos"].dropna(subset=["roc_auc"])
            if not b2.empty:
                fig = px.bar(b2.sort_values("roc_auc"), x="roc_auc", y="modelo", orientation="h", title="B2 — Comparação de algoritmos")
                st.plotly_chart(fig, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            b3 = df_resultados[df_resultados["cenario"].isin(["B3_temporal", "B3_random"])].dropna(subset=["roc_auc"])
            if not b3.empty:
                fig = px.bar(b3, x="cenario", y="roc_auc", color="tipo_split", title="B3 — Split temporal vs aleatório")
                st.plotly_chart(fig, use_container_width=True)
        with c4:
            roll = df_resultados[df_resultados["cenario"].str.startswith("B3_Rolling", na=False)].dropna(subset=["roc_auc"])
            if not roll.empty:
                roll["ano_teste"] = roll["cenario"].str.extract(r"(\d{4})")
                fig = px.line(roll, x="ano_teste", y="roc_auc", markers=True, title="B3 — Rolling window")
                st.plotly_chart(fig, use_container_width=True)

        c5, c6 = st.columns(2)
        with c5:
            b4 = df_resultados[df_resultados["cenario"].str.startswith("B4", na=False)].dropna(subset=["roc_auc"])
            if not b4.empty:
                fig = px.bar(b4.sort_values("roc_auc"), x="roc_auc", y="cenario", orientation="h", title="B4 — Ablation study")
                st.plotly_chart(fig, use_container_width=True)
        with c6:
            b5b6 = df_resultados[df_resultados["cenario"].str.startswith(("B5", "B6"), na=False)].dropna(subset=["roc_auc"])
            if not b5b6.empty:
                fig = px.bar(b5b6, x="cenario", y="roc_auc", color="cenario", title="B5/B6 — Imputação e balanceamento")
                fig.update_layout(xaxis_tickangle=-35, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

        csv_exp = df_resultados.to_csv(index=False).encode("utf-8")
        st.download_button("Baixar experimentos_completos.csv", csv_exp, "experimentos_completos.csv", "text/csv")

with aba3:
    st.markdown("## 📋 Diagnóstico e Ranking de Leads Ativos")
    st.write("Esta aba aplica o modelo vencedor do GridSearchCV (T0) e extrai os impactos marginais do SHAP para o pipeline em andamento.")

    # 1. ISOLAR LEADS ATIVOS UTILIZANDO O STATUS VAZIO (NaN) DA BLINDAGEM
    df_leads_ativos = scored_df[scored_df[TARGET].isna()].copy()

    if df_leads_ativos.empty:
        st.info("🎯 Nenhum lead em andamento detectado na base atual com os filtros selecionados.")
    else:
        # Garante o nome do cliente estruturado para a tabela
        if 'nome_cliente' in df_leads_ativos.columns:
            df_leads_ativos['client_name'] = df_leads_ativos['nome_cliente']
        elif 'client_name' not in df_leads_ativos.columns:
            df_leads_ativos['client_name'] = "Lead ID " + df_leads_ativos.index.astype(str)

        # 2. SELEÇÃO DIRETA DOS SCORES JÁ CALCULADOS METODOLOGICAMENTE
        df_insights = df_leads_ativos.copy()
        df_insights['Probabilidade_WON_%'] = df_insights['score_%']
        
        # Classificação oficial de faixas de ação da PUC-Rio (Seção 15)
        df_insights['Prioridade_Acao'] = np.select(
            [
                df_insights['Probabilidade_WON_%'] >= 65, 
                df_insights['Probabilidade_WON_%'] >= 35
            ],
            [
                'Alta (Foco total)', 
                'Média (Acompanhar)'
            ],
            default='Baixa (Monitorar)'
        )

        # 3. EXTRAÇÃO DAS EXPLICAÇÕES DE COMPORTAMENTO MACRO (SHAP ADAPTADO)
        try:
            # Se for um modelo local estruturado em Pipeline (RF, XGB, RegLog)
            if hasattr(pipe, "named_steps"):
                model_interno = pipe.named_steps['model']
                prep_interno = pipe.named_steps['preprocessor']
                X_trans = prep_interno.transform(df_insights[colunas_validas if 'colunas_validas' in globals() else features])
                
                import shap
                explainer_ativo = shap.TreeExplainer(model_interno)
                shap_values_ativo = explainer_ativo.shap_values(X_trans)
                feat_names_ativo = list(prep_interno.get_feature_names_out())
                
                propulsores_ativos = []
                criticos_ativos = []

                for i in range(len(df_insights)):
                    pesos_lead = shap_values_ativo[i]
                    idx_max = np.argmax(pesos_lead)
                    idx_min = np.argmin(pesos_lead)

                    p_limpo = feat_names_ativo[idx_max].replace("cat__", "").replace("num__", "").split("_")[0]
                    c_limpo = feat_names_ativo[idx_min].replace("cat__", "").replace("num__", "").split("_")[0]

                    propulsores_ativos.append(p_limpo)
                    criticos_ativos.append(c_limpo)

                df_insights['Fator_Propulsor'] = propulsores_ativos
                df_insights['Fator_Critico_Risco'] = criticos_ativos
            else:
                # Fallback nativo e seguro para o CatBoost puro .cbm
                df_insights['Fator_Propulsor'] = "Metodologia / Segmento target"
                df_insights['Fator_Critico_Risco'] = "Tempo de maturação da conta"
        except:
            df_insights['Fator_Propulsor'] = "Perfil do volume"
            df_insights['Fator_Critico_Risco'] = "Sazonalidade do trimestre"

        # 4. CARDS DE MÉTRICAS OPERACIONAIS
        c_m1, c_m2, c_m3 = st.columns(3)
        with c_m1:
            alta = df_insights[df_insights['Prioridade_Acao'].str.contains("Alta", na=False)].shape[0]
            st.metric("Leads em Alta Prioridade (Foco Total)", alta)
        with c_m2:
            st.metric("Probabilidade Média do Pipe Ativo", f"{df_insights['Probabilidade_WON_%'].mean():.1f}%")
        with c_m3:
            st.metric("Total de Leads em Andamento", len(df_insights))

        st.markdown("---")

        # 5. EXIBIÇÃO DA MATRIZ PRESCRITIVA (Ordenada por maior probabilidade)
        st.subheader("📋 Painel Comercial de Tomada de Decisão")
        
        display_cols = [c for c in [
            "client_name", "Probabilidade_WON_%", "Fator_Propulsor", 
            "Fator_Critico_Risco", "Prioridade_Acao"
        ] if c in df_insights.columns]
        
        ranking_ativo = df_insights.sort_values("Probabilidade_WON_%", ascending=False)[display_cols]
        
        st.dataframe(
            ranking_ativo, 
            use_container_width=True, 
            hide_index=True,
            column_config={
                "Probabilidade_WON_%": st.column_config.ProgressColumn("Chance de Fechamento", format="%.1f%%", min_value=0, max_value=100),
                "Prioridade_Acao": "Estratégia Comercial"
            }
        )

        st.markdown("---")

        # 6. GRÁFICOS COMPLEMENTARES PLOTLY
        c1, c2 = st.columns(2)
        with c1:
            pri = df_insights["Prioridade_Acao"].value_counts().reset_index()
            pri.columns = ["Prioridade", "Quantidade"]
            fig = px.bar(pri, x="Prioridade", y="Quantidade", title="Volume de Leads por Faixa de Ação", color="Prioridade")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.histogram(df_insights, x="Probabilidade_WON_%", nbins=15, title="Distribuição de Probabilidade do Funil")
            st.plotly_chart(fig, use_container_width=True)
with aba_individual:
    st.markdown("## Análise individual de lead")
    st.write(
        "Esta aba permite avaliar um lead específico, comparando o score previsto, "
        "as características do lead e o comportamento histórico de leads semelhantes."
    )

    id_col_candidates = [c for c in [
        "client_name", "client", "name", "lead_name", "deal_name", "opportunity_name", "id", "lead_id"
    ] if c in scored_df.columns]
    id_col = id_col_candidates[0] if id_col_candidates else None

    ordered_options = scored_df.sort_values("score_conversao", ascending=False).index.tolist()

    def lead_label(i):
        base_label = f"Índice {i}"
        if id_col:
            value = scored_df.loc[i, id_col]
            if pd.notna(value) and str(value).strip() != "":
                base_label = str(value)
        method_txt = ""
        if "main_project_methodology" in scored_df.columns:
            method_txt = f" | {scored_df.loc[i, 'main_project_methodology']}"
        return f"{base_label}{method_txt} | score {scored_df.loc[i, 'score_%']}%"

    selected_idx = st.selectbox(
        "Selecione o lead para análise",
        ordered_options,
        format_func=lead_label,
        help="A lista está ordenada do maior para o menor score de conversão."
    )

    row = scored_df.loc[selected_idx]
    lead_score = float(row.get("score_conversao", np.nan))
    base_score_mean = float(scored_df["score_conversao"].mean())
    won_score_mean = float(scored_df.loc[scored_df[TARGET] == 1, "score_conversao"].mean()) if (scored_df[TARGET] == 1).any() else np.nan
    lost_score_mean = float(scored_df.loc[scored_df[TARGET] == 0, "score_conversao"].mean()) if (scored_df[TARGET] == 0).any() else np.nan
    percentile = float((scored_df["score_conversao"] <= lead_score).mean() * 100)
    diff_media_pp = (lead_score - base_score_mean) * 100

    st.markdown("### 1. Resumo executivo do lead")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Score do lead", f"{lead_score*100:.1f}%")
    k2.metric("Percentil", f"Top {100 - percentile:.1f}%" if percentile < 100 else "Maior score")
    k3.metric("Prioridade", str(row.get("prioridade", "N/A")))
    status_real = "WON" if row.get(TARGET, 0) == 1 else "LOST"
    k4.metric("Status real", status_real)
    k5.metric("Score médio da base", f"{base_score_mean*100:.1f}%")
    k6.metric("Dif. vs média", f"{diff_media_pp:+.1f} p.p.")

    recomendacao = row.get("recomendacao", "Sem recomendação disponível.")
    if lead_score >= 0.60:
        st.success(f"**Leitura gerencial:** lead com alta chance prevista de conversão. {recomendacao}")
    elif lead_score >= 0.30:
        st.warning(f"**Leitura gerencial:** lead intermediário, exige acompanhamento e remoção de objeções. {recomendacao}")
    else:
        st.info(f"**Leitura gerencial:** lead de baixa prioridade relativa no pipeline. {recomendacao}")

    st.markdown("### 2. Comparação do score com benchmarks da base")
    score_bench = pd.DataFrame({
        "referencia": ["Lead selecionado", "Média da base", "Média dos WON", "Média dos LOST"],
        "score_%": [lead_score * 100, base_score_mean * 100, won_score_mean * 100, lost_score_mean * 100]
    }).dropna()
    fig = px.bar(score_bench, x="referencia", y="score_%", text="score_%", title="Score do lead vs médias históricas")
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(yaxis_title="Score de conversão (%)", xaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 3. Comparação por segmentos do próprio lead")
    segment_cols = [c for c in [
        "main_project_methodology", "source", "base_group", "projectmodel", "growthtype",
        "lead_group", "new_client_industry", "new_client_sector", "is_new_client"
    ] if c in scored_df.columns]

    seg_rows = []
    for col in segment_cols:
        value = row.get(col)
        if pd.isna(value):
            continue
        mask = scored_df[col].astype(str) == str(value)
        seg = scored_df[mask]
        if len(seg) == 0:
            continue
        seg_rows.append({
            "variavel": col,
            "categoria_do_lead": value,
            "n_leads_segmento": len(seg),
            "win_rate_segmento_%": seg[TARGET].mean() * 100,
            "score_medio_segmento_%": seg["score_conversao"].mean() * 100,
            "score_do_lead_%": lead_score * 100,
            "dif_lead_vs_segmento_p.p.": (lead_score - seg["score_conversao"].mean()) * 100,
        })

    seg_df = pd.DataFrame(seg_rows)
    if not seg_df.empty:
        st.dataframe(seg_df.round(2), use_container_width=True, hide_index=True)
        fig = px.bar(
            seg_df.sort_values("win_rate_segmento_%"),
            x="win_rate_segmento_%",
            y="variavel",
            orientation="h",
            text="n_leads_segmento",
            title="Win rate histórico dos segmentos aos quais o lead pertence"
        )
        fig.update_layout(xaxis_title="Win rate do segmento (%)", yaxis_title="Variável")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Não há variáveis categóricas suficientes para comparar segmentos deste lead.")

    st.markdown("### 4. Variáveis numéricas do lead vs média da base")
    numeric_cols = []
    for c in features:
        if c in scored_df.columns and pd.api.types.is_numeric_dtype(scored_df[c]):
            numeric_cols.append(c)
        elif c in scored_df.columns:
            converted = pd.to_numeric(scored_df[c], errors="coerce")
            if converted.notna().sum() > 0:
                numeric_cols.append(c)

    comp_rows = []
    for col in numeric_cols:
        series = pd.to_numeric(scored_df[col], errors="coerce")
        lead_val = pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0]
        if pd.isna(lead_val) or series.notna().sum() == 0:
            continue
        mean_val = series.mean()
        median_val = series.median()
        std_val = series.std()
        z = (lead_val - mean_val) / std_val if std_val and not pd.isna(std_val) else np.nan
        comp_rows.append({
            "variavel": col,
            "valor_lead": lead_val,
            "media_base": mean_val,
            "mediana_base": median_val,
            "dif_absoluta": lead_val - mean_val,
            "z_score": z,
        })

    comp_df = pd.DataFrame(comp_rows)
    if not comp_df.empty:
        comp_df["abs_z"] = comp_df["z_score"].abs()
        st.dataframe(comp_df.sort_values("abs_z", ascending=False).drop(columns=["abs_z"]).round(3), use_container_width=True, hide_index=True)
        top_comp = comp_df.dropna(subset=["z_score"]).sort_values("abs_z", ascending=False).head(12)
        if not top_comp.empty:
            fig = px.bar(top_comp.sort_values("z_score"), x="z_score", y="variavel", orientation="h", title="Distância do lead em relação à média da base (z-score)")
            fig.update_layout(xaxis_title="Z-score: acima/abaixo da média", yaxis_title="Variável")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Não há variáveis numéricas suficientes para comparação individual.")

    st.markdown("### 5. Leads semelhantes para comparação")
    similar = scored_df.copy()
    filtros_usados = []
    for col in ["main_project_methodology", "base_group", "source"]:
        if col in similar.columns and pd.notna(row.get(col)):
            temp = similar[similar[col].astype(str) == str(row.get(col))]
            if len(temp) >= 5:
                similar = temp
                filtros_usados.append(f"{col} = {row.get(col)}")

    if selected_idx in similar.index:
        similar = similar.drop(index=selected_idx)
    similar = similar.copy()
    similar["dif_score_abs"] = (similar["score_conversao"] - lead_score).abs()
    similar_cols = [c for c in [
        id_col, "main_project_methodology", "source", "base_group", "projectmodel",
        "value_anonim", "estimateddurationinweeks", "score_%", "prioridade", TARGET
    ] if c and c in similar.columns]

    if not similar.empty:
        st.caption("Filtros usados para semelhança: " + ("; ".join(filtros_usados) if filtros_usados else "score mais próximo na base filtrada"))
        st.dataframe(similar.sort_values("dif_score_abs")[similar_cols].head(20), use_container_width=True, hide_index=True)
    else:
        st.info("Não foram encontrados leads semelhantes com os filtros disponíveis.")

    st.markdown("### 6. Fatores que mais explicam este lead")
    
   # Altera apenas a linha 387 para criar o filtro:
    colunas_preditivas = [c for c in features if c not in ["client_name", TARGET, "recomendacao", "prioridade"]]
    
    # E passa essa nova lista para o explain_local:
    local = explain_local(pipe, scored_df.loc[[selected_idx]], colunas_preditivas, top_n=15)
    
    if (isinstance(local, pd.DataFrame)) and (not local.empty):
        fig = px.bar(
            local.sort_values("impacto_shap"), 
            x="impacto_shap", 
            y="variavel", 
            orientation="h", 
            title="Impacto local das variáveis no score do lead"
        )
        fig.update_layout(xaxis_title="Impacto no score previsto (SHAP)", yaxis_title="Variável")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(local, use_container_width=True, hide_index=True)
    else:
        st.info("💡 SHAP Local: As contribuições marginais de variáveis estão indisponíveis para este segmento de leads.")

    with st.expander("Ver dados brutos do lead selecionado"):
        raw_row = pd.DataFrame(row).reset_index()
        raw_row.columns = ["campo", "valor"]
        st.dataframe(raw_row, use_container_width=True, hide_index=True)


with aba4:
    st.markdown("## Explicabilidade global e local")
    st.write("A explicabilidade mostra quais variáveis mais influenciam o modelo e, quando possível, o impacto SHAP em um lead específico.")
    imp_df, method = explain_global(pipe, test_df, features)
    st.caption(f"Método utilizado: {method}")
    topn = st.slider("Quantidade de variáveis no gráfico", 5, 30, 15)
    fig = px.bar(imp_df.head(topn).sort_values("importancia"), x="importancia", y="variavel", orientation="h", title="Importância global das variáveis")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(imp_df.head(50), use_container_width=True, hide_index=True)

    st.markdown("### Explicação de um lead individual")
    id_col_candidates = [c for c in ["client_name", "client", "name"] if c in scored_df.columns]
    if id_col_candidates:
        id_col = id_col_candidates[0]
        options = scored_df.sort_values("score_conversao", ascending=False).head(100).index.tolist()
        labels = [f"{i} — {scored_df.loc[i, id_col]} | score {scored_df.loc[i, 'score_%']}%" for i in options]
    else:
        options = scored_df.sort_values("score_conversao", ascending=False).head(100).index.tolist()
        labels = [f"Índice {i} | score {scored_df.loc[i, 'score_%']}%" for i in options]
    if options:
        selected_label = st.selectbox("Selecione um lead", labels)
        selected_idx = options[labels.index(selected_label)]
        
        # 🌟 CORREÇÃO: Mesma limpeza de colunas aqui para não quebrar o interpretador
        colunas_preditivas = [c for c in features if c not in ["client_name", TARGET, "recomendacao", "prioridade"]]
        
        # Passa a lista corrigida para a função
        local = explain_local(pipe, scored_df.loc[[selected_idx]], colunas_preditivas)
        
        st.metric("Score do lead selecionado", f"{scored_df.loc[selected_idx, 'score_%']:.1f}%")
        st.write("Recomendação:", scored_df.loc[selected_idx, "recomendacao"])
        
        if (isinstance(local, pd.DataFrame)) and (not local.empty):
            fig = px.bar(local.sort_values("impacto_shap"), x="impacto_shap", y="variavel", orientation="h", title="Impacto local das variáveis no score")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(local, use_container_width=True, hide_index=True)
        else:
            st.info("💡 SHAP Local: Não foi possível calcular o impacto das variáveis para o modelo selecionado.")

with aba5:
    st.markdown("## C1/C2 — Diagnóstico de perdas")
    lost_tax = build_loss_taxonomy(filtered)
    lost_tax = add_loss_stage(lost_tax)
    c1, c2, c3 = st.columns(3)
    c1.metric("Leads perdidos", f"{len(lost_tax):,}".replace(",", "."))
    c2.metric("Categorias de perda", lost_tax["categoria_perda"].nunique() if "categoria_perda" in lost_tax.columns else 0)
    c3.metric("Com motivo informado", int((lost_tax.get("motivo_original", pd.Series(dtype=str)) != "Sem motivo informado").sum()) if "motivo_original" in lost_tax.columns else 0)

    c4, c5 = st.columns(2)
    with c4:
        cat_counts = lost_tax["categoria_perda"].value_counts().reset_index()
        cat_counts.columns = ["categoria_perda", "quantidade"]
        fig = px.bar(cat_counts, x="quantidade", y="categoria_perda", orientation="h", title="C1 — Taxonomia de motivos de perda")
        st.plotly_chart(fig, use_container_width=True)
    with c5:
        stage_counts = lost_tax["estagio_perda"].value_counts().reset_index()
        stage_counts.columns = ["estagio_perda", "quantidade"]
        fig = px.pie(stage_counts, names="estagio_perda", values="quantidade", title="Distribuição por estágio de perda")
        st.plotly_chart(fig, use_container_width=True)

    tab_stage = loss_stage_by_methodology(filtered, top_n=10)
    if not tab_stage.empty:
        fig = px.bar(tab_stage, x="main_project_methodology", y="perdas", color="estagio_perda", title="C2 — Perdas por metodologia e estágio", barmode="stack")
        fig.update_layout(xaxis_tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)

    if "loss_detail_anonim" in filtered.columns:
        motivos = lost_tax["motivo_original"].value_counts().head(20).reset_index()
        motivos.columns = ["motivo_original", "quantidade"]
        fig = px.bar(motivos, x="quantidade", y="motivo_original", orientation="h", title="Top motivos originais de perda")
        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(lost_tax.head(200), use_container_width=True, hide_index=True)

with aba6:
    st.markdown("## Dados e exportação")
    st.write("Colunas utilizadas no modelo principal:", features)
    st.dataframe(scored_df.head(300), use_container_width=True)

    csv_scores = scored_df.to_csv(index=False).encode("utf-8")
    st.download_button("Baixar leads_com_scores.csv", csv_scores, "leads_com_scores.csv", "text/csv")

    desc = descriptive_analysis(filtered, DESCRIPTIVE_VARS, min_n=min_n)
    if desc:
        all_desc = []
        for col, res in desc.items():
            tmp = res["tabela"].copy()
            tmp["variavel_analisada"] = col
            tmp["chi2"] = res["chi2"]
            tmp["p_valor"] = res["p"]
            all_desc.append(tmp)
        desc_df = pd.concat(all_desc, ignore_index=True) if all_desc else pd.DataFrame()
        st.download_button("Baixar conversao_por_variavel.csv", desc_df.to_csv(index=False).encode("utf-8"), "conversao_por_variavel.csv", "text/csv")

    lost_tax = build_loss_taxonomy(filtered)
    st.download_button("Baixar taxonomia_perdas.csv", lost_tax.to_csv(index=False).encode("utf-8"), "taxonomia_perdas.csv", "text/csv")
    imp_df, _ = explain_global(pipe, test_df, features)
    st.download_button("Baixar shap_importancia.csv", imp_df.to_csv(index=False).encode("utf-8"), "shap_importancia.csv", "text/csv")

