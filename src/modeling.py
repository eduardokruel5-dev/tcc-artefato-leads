import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from catboost import CatBoostClassifier
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    log_loss, precision_score, recall_score, roc_auc_score, accuracy_score,
)
from sklearn.pipeline import Pipeline

from .config import TARGET, SEED, STAGE_FEATURES, FEATURES_T0
from .data_prep import make_preprocessor, available_features, impute_dataframe, split_temporal, split_random


def get_model(model_name: str, class_weight=None, **kwargs):
    if model_name in ["Random Forest", "random_forest"]:
        return RandomForestClassifier(
            n_estimators=kwargs.get("n_estimators", 250),
            max_depth=kwargs.get("max_depth", 10),
            min_samples_leaf=kwargs.get("min_samples_leaf", 5),
            random_state=SEED,
            n_jobs=-1,
            class_weight=class_weight,
        )
    if model_name in ["XGBoost", "xgboost"]:
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=kwargs.get("n_estimators", 180),
            max_depth=kwargs.get("max_depth", 4),
            learning_rate=kwargs.get("learning_rate", 0.07),
            subsample=kwargs.get("subsample", 0.85),
            colsample_bytree=kwargs.get("colsample_bytree", 0.85),
            random_state=SEED,
            eval_metric="logloss",
        )
    if model_name in ["Regressão Logística", "logistic_l2"]:
        return LogisticRegression(max_iter=1200, solver="lbfgs", class_weight=class_weight, random_state=SEED)
    if model_name in ["SVM", "svm"]:
        return SVC(probability=True, class_weight=class_weight, random_state=SEED)
    if model_name in ["KNN", "knn"]:
        return KNeighborsClassifier(n_neighbors=5)
    if model_name in ["Naive Bayes", "naive_bayes"]:
        return GaussianNB()
    if model_name in ["CatBoost", "catboost"]:
        return CatBoostClassifier(iterations=kwargs.get("iterations", 100),
                                   depth=kwargs.get("depth", 6),
                                   learning_rate=kwargs.get("learning_rate", 0.1),
                                   random_state=SEED,
                                   verbose=False)
    return get_model("Random Forest", class_weight=class_weight, **kwargs)


def train_pipeline(train_df: pd.DataFrame, features: list[str], model_name: str = "Random Forest", class_weight="balanced"):
    preprocessor = make_preprocessor(features)
    model = get_model(model_name, class_weight=class_weight)
    pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
    pipe.fit(train_df[features], train_df[TARGET])
    return pipe


def predict_scores(pipe: Pipeline, df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = df.copy()
    proba = pipe.predict_proba(df[features])[:, 1]
    out["score_conversao"] = proba
    out["score_%"] = (proba * 100).round(1)
    out["prioridade"] = pd.cut(proba, bins=[-0.01, 0.30, 0.60, 1.01], labels=["Baixa", "Média", "Alta"]).astype(str)
    return out


def calculate_metrics(y_true, y_prob) -> dict:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= 0.5).astype(int)
    m = {}
    m["roc_auc"] = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else np.nan
    m["pr_auc"] = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else np.nan
    try:
        m["log_loss"] = log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6))
    except Exception:
        m["log_loss"] = np.nan
    m["brier"] = brier_score_loss(y_true, y_prob) if len(y_true) else np.nan
    m["precision"] = precision_score(y_true, y_pred, zero_division=0)
    m["recall"] = recall_score(y_true, y_pred, zero_division=0)
    m["f1"] = f1_score(y_true, y_pred, zero_division=0)
    m["accuracy"] = accuracy_score(y_true, y_pred)
    base_rate = y_true.mean() if len(y_true) else np.nan
    for pct in [10, 20, 30]:
        k = max(int(len(y_true) * pct / 100), 1)
        idx = np.argsort(-y_prob)[:k]
        top_rate = y_true[idx].mean() if len(idx) else np.nan
        m[f"prec@{pct}%"] = top_rate
        m[f"lift_{pct}"] = top_rate / base_rate if base_rate and not np.isnan(base_rate) else np.nan
    try:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        m.update({"TP": tp, "FP": fp, "TN": tn, "FN": fn})
    except Exception:
        pass
    return m


def evaluate_predictions(y_true, y_prob) -> dict:
    """
    Retorna métricas com chaves em snake_case consistentes com o restante do código.
    app.py acessa: metrics.get('roc_auc') e metrics.get('lift_10').
    """
    m = calculate_metrics(y_true, y_prob)
    return {
        # Chaves minúsculas — usadas diretamente pelo app.py
        "roc_auc":   m.get("roc_auc"),
        "pr_auc":    m.get("pr_auc"),
        "brier":     m.get("brier"),
        "precision": m.get("precision"),
        "recall":    m.get("recall"),
        "f1":        m.get("f1"),
        "lift_10":   m.get("lift_10"),
        "lift_20":   m.get("lift_20"),
        "lift_30":   m.get("lift_30"),
        "prec_10":   m.get("prec@10%"),
        "accuracy":  m.get("accuracy"),
        "TP": m.get("TP"), "FP": m.get("FP"), "TN": m.get("TN"), "FN": m.get("FN"),
    }


def get_feature_names(pipe: Pipeline) -> list[str]:
    try:
        return list(pipe.named_steps["preprocessor"].get_feature_names_out())
    except Exception:
        return []


def explain_global(pipe: Pipeline, df: pd.DataFrame, features: list[str], max_rows: int = 500):
    sample = df[features].head(max_rows)
    x_trans = pipe.named_steps["preprocessor"].transform(sample)
    model = pipe.named_steps["model"]
    feat_names = get_feature_names(pipe)
    try:
       
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(x_trans)
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        shap_values = np.asarray(shap_values)
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1] if shap_values.shape[2] > 1 else shap_values[:, :, 0]
        imp = np.abs(shap_values).mean(axis=0).ravel()
        method = "SHAP médio absoluto"
    except Exception:
        imp = np.asarray(getattr(model, "feature_importances_", np.zeros(x_trans.shape[1]))).ravel()
        method = "Importância nativa do modelo"
    if not feat_names:
        feat_names = [f"feature_{i}" for i in range(len(imp))]
    min_len = min(len(feat_names), len(imp))
    return pd.DataFrame({"variavel": feat_names[:min_len], "importancia": imp[:min_len]}).sort_values("importancia", ascending=False).reset_index(drop=True), method

def explain_local(pipe, row_df, features, top_n: int = 12):
    """
    Gera a explicabilidade local (SHAP) mapeando os tipos de modelos por string,
    garantindo compatibilidade universal com Random Forest, XGBoost e CatBoost.
    """
    import numpy as np
    import pandas as pd
    
    try:
        # 1. Isolamento das etapas do pipeline nativo
        x_trans = pipe.named_steps["preprocessor"].transform(row_df[features])
        model = pipe.named_steps["model"]
        feat_names = get_feature_names(pipe)
        
        # 2. CAPTURA DO NOME DA CLASSE VIA STRING (Blinda contra erros de isinstance)
        class_name = model.__class__.__name__.lower()
        
        # Lista de modelos que possuem suporte oficial ao TreeExplainer do SHAP
        modelos_aceitos = ["randomforestclassifier", "xgbclassifier", "catboostclassifier", "catboost"]
        
        if not any(m in class_name for m in modelos_aceitos):
            return pd.DataFrame(columns=["variavel", "impacto_shap", "abs_impacto"])
            
        import shap
        # 3. Inicialização do explicador universal do SHAP
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(x_trans)
        
        # 4. NORMALIZAÇÃO ROBUSTA DE DIMENSÕES DA MATRIZ SHAP
        # Se for uma lista (formato padrão do RandomForest), extrai a classe 1 (WON)
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
            
        shap_values = np.asarray(shap_values)
        
        # Se for um array 3D (comum em algumas versões específicas de XGBoost)
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1] if shap_values.shape[2] > 1 else shap_values[:, :, 0]
            
        # Tratamento seguro para matrizes 2D (CatBoost e novas versões do XGBoost)
        if shap_values.ndim == 2:
            vals = shap_values[0].ravel()
        else:
            vals = shap_values.ravel()
            
        # 5. Alinhamento de fôrma para evitar estouro de índices na interface
        min_len = min(len(feat_names), len(vals))
        
        df_shap = pd.DataFrame({
            "variavel": feat_names[:min_len], 
            "impacto_shap": vals[:min_len]
        })
        
        return (df_shap
                .assign(abs_impacto=lambda d: d["impacto_shap"].abs())
                .sort_values("abs_impacto", ascending=False)
                .head(top_n))
                
    except Exception as e:
        # Se houver um erro real de cálculo, ele avisa discretamente no console do VS Code
        import streamlit as st
        st.sidebar.caption(f"Nota SHAP local: {str(e).split('_')[0]}")
        return pd.DataFrame(columns=["variavel", "impacto_shap", "abs_impacto"])

def apply_balanceamento(X, y, estrategia: str):
    if estrategia == "smote":
        try:
            from imblearn.over_sampling import SMOTE
            return SMOTE(random_state=SEED, k_neighbors=min(5, max(1, int(y.sum()) - 1))).fit_resample(X, y)
        except Exception:
            return X, y
    if estrategia == "undersampling":
        try:
            from imblearn.under_sampling import RandomUnderSampler
            return RandomUnderSampler(random_state=SEED).fit_resample(X, y)
        except Exception:
            return X, y
    return X, y


def executar_experimento(df: pd.DataFrame, nome_exp: str, estagio="T0", modelos_nomes=None, tipo_split="temporal", imputacao="missing_cat", balanceamento="none", ablation=None, ano_val=2023, ano_teste=2024):
    if modelos_nomes is None:
        modelos_nomes = ["XGBoost"]
    features = list(STAGE_FEATURES.get(estagio, FEATURES_T0))
    if ablation == "no_likelihood":
        features = [f for f in features if f != "likelihood"]
    elif ablation == "t0_strict":
        features = list(FEATURES_T0)
    features = available_features(df, features)
    if len(features) < 2 or TARGET not in df.columns or df[TARGET].nunique() < 2:
        return pd.DataFrame()
    cols = list(dict.fromkeys(features + [TARGET, "create_year"]))
    cols = [c for c in cols if c in df.columns]
    df_exp = impute_dataframe(df[cols].copy(), imputacao)
    if tipo_split == "random":
        treino, teste = split_random(df_exp)
    else:
        treino, _, teste = split_temporal(df_exp, ano_teste=ano_teste, ano_val=ano_val)
    if len(treino) == 0 or len(teste) == 0 or treino[TARGET].nunique() < 2 or teste[TARGET].nunique() < 2:
        return pd.DataFrame()

    results = []
    for nome_modelo in modelos_nomes:
        try:
            prep = make_preprocessor(features)
            X_train = prep.fit_transform(treino[features])
            X_test = prep.transform(teste[features])
            y_train = treino[TARGET].values
            y_test = teste[TARGET].values
            X_fit, y_fit = apply_balanceamento(X_train, y_train, balanceamento)
            cw = "balanced" if balanceamento == "class_weight" and nome_modelo not in ["KNN", "knn", "Naive Bayes", "naive_bayes"] else None
            model = get_model(nome_modelo, class_weight=cw)
            model.fit(X_fit, y_fit)
            y_prob = model.predict_proba(X_test)[:, 1]
            met = calculate_metrics(y_test, y_prob)
            met.update({"cenario": nome_exp, "estagio": estagio, "modelo": nome_modelo, "imputacao": imputacao, "balanceamento": balanceamento, "tipo_split": tipo_split, "n_treino": len(treino), "n_teste": len(teste)})
            results.append(met)
        except Exception as e:
            results.append({"cenario": nome_exp, "estagio": estagio, "modelo": nome_modelo, "erro": str(e)})
    return pd.DataFrame(results)


def run_experiment_plan(df: pd.DataFrame, ano_teste=2024, fast=True):
    todos = []
    base_models = ["Regressão Logística", "Random Forest", "XGBoost", "KNN", "Naive Bayes"]
    if not fast:
        base_models.append("SVM")
    # B1
    for estagio in ["T0", "T1", "T2", "T3"]:
        todos.append(executar_experimento(df, f"B1_{estagio}", estagio=estagio, modelos_nomes=["Regressão Logística", "Random Forest", "XGBoost"], ano_teste=ano_teste))
    # B2
    todos.append(executar_experimento(df, "B2_todos", estagio="T0", modelos_nomes=base_models, ano_teste=ano_teste))
    # B3
    for split in ["temporal", "random"]:
        todos.append(executar_experimento(df, f"B3_{split}", estagio="T0", modelos_nomes=["XGBoost"], tipo_split=split, ano_teste=ano_teste))
    # B3 rolling window
    for ano_v, ano_t in [(2021, 2022), (2022, 2023), (2023, 2024)]:
        todos.append(executar_experimento(df, f"B3_Rolling_{ano_t}", estagio="T0", modelos_nomes=["XGBoost"], ano_val=ano_v, ano_teste=ano_t))
    # B4
    for ablation, nome in [(None, "completo"), ("no_likelihood", "sem_likelihood"), ("t0_strict", "apenas_T0")]:
        todos.append(executar_experimento(df, f"B4_{nome}", estagio="T3", modelos_nomes=["XGBoost"], ablation=ablation, ano_teste=ano_teste))
    # B5
    for imp in ["simple", "missing_cat", "drop_high"]:
        todos.append(executar_experimento(df, f"B5_{imp}", estagio="T0", modelos_nomes=["XGBoost"], imputacao=imp, ano_teste=ano_teste))
    # B6
    for bal in ["none", "class_weight", "smote", "undersampling"]:
        todos.append(executar_experimento(df, f"B6_{bal}", estagio="T0", modelos_nomes=["XGBoost"], balanceamento=bal, ano_teste=ano_teste))
    out = pd.concat([r for r in todos if r is not None and not r.empty], ignore_index=True) if todos else pd.DataFrame()
    return out

def extrair_insights_leads_ativos(model, preprocessor, df_ativo, features, explainer_shap):
    """
    Gera scores de conversão e extrai insights puros (Fator Propulsor/Risco) 
    baseado no SHAP para os leads em andamento.
    """
    if df_ativo.empty:
        return pd.DataFrame()
        
    df_ativo = df_ativo.copy()
    
    # 1. Alinha colunas e processa os dados ativos
    X_ativo = df_ativo[features]
    X_trans = preprocessor.transform(X_ativo)
    
    # Obter os nomes das colunas após o One-Hot Encoding
    try:
        colunas_transformadas = preprocessor.get_feature_names_out()
    except:
        colunas_transformadas = [f"f_{i}" for i in range(X_trans.shape[1])]
        
    # 2. Calcula as probabilidades de WON (classe 1)
    if hasattr(model, "predict_proba"):
        preds_proba = model.predict_proba(X_trans)[:, 1]
    else:
        # Fallback para modelos que usam predict direto ou abordagens lineares
        preds_proba = model.predict(X_trans)
        
    df_ativo['Probabilidade_WON_%'] = (preds_proba * 100).round(1)
    
    # 3. Extração dos valores SHAP para identificar causas de ganho/perda
    try:
        shap_values = explainer_shap(X_trans)
        # Se for um array de 3 dimensões ou lista (classificação binária), pega a classe 1
        if isinstance(shap_values, list) or len(shap_values.shape) == 3:
            shap_matrix = shap_values[1].values if isinstance(shap_values, list) else shap_values[:, :, 1].values
        else:
            shap_matrix = shap_values.values
            
        fatores_propulsores = []
        fatores_risco = []
        
        # Varre linha por linha (cada lead) para extrair o maior e o menor impacto SHAP
        for i in range(len(df_ativo)):
            votos_lead = shap_matrix[i]
            
            idx_max = np.argmax(votos_lead)
            idx_min = np.argmin(votos_lead)
            
            # Se o maior impacto for positivo, ele alavanca o WON. Caso contrário, neutro.
            propulsor = colunas_transformadas[idx_max] if votos_lead[idx_max] > 0 else "Nenhum fator expressivo"
            # Se o menor impacto for negativo, ele puxa para o LOST. Caso contrário, neutro.
            risco = colunas_transformadas[idx_min] if votos_lead[idx_min] < 0 else "Nenhum risco expressivo"
            
            fatores_propulsores.append(propulsor)
            fatores_risco.append(risco)
            
        df_ativo['Fator_Propulsor'] = fatores_propulsores
        df_ativo['Fator_Critico_Risco'] = fatores_risco
    except Exception as e:
        # Fallback caso o SHAP falhe por incompatibilidade de tipo no pipeline rápido
        df_ativo['Fator_Propulsor'] = "Não calculado (SHAP indisponível)"
        df_ativo['Fator_Critico_Risco'] = "Não calculado (SHAP indisponível)"

    # 4. Regra de Negócio para Matriz de Prioridade
    def definir_prioridade(prob):
        if prob >= 70: return "🔥 ALTA - Fechamento Imediato"
        elif prob >= 40: return "⚡ MÉDIA - Nutrição & Avanço"
        else: return "🧊 BAIXA - Monitoramento"
        
    df_ativo['Prioridade_Acao'] = df_ativo['Probabilidade_WON_%'].apply(definir_prioridade)
    
    return df_ativo