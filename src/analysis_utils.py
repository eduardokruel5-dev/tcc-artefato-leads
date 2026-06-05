import re
import numpy as np
import pandas as pd
from scipy import stats

from .config import TARGET, DESCRIPTIVE_VARS


def descriptive_analysis(df: pd.DataFrame, variables=None, min_n: int = 10):
    variables = variables or DESCRIPTIVE_VARS
    results = {}
    for col in variables:
        if col not in df.columns or TARGET not in df.columns:
            continue
        work = df[[col, TARGET]].copy()
        work[col] = work[col].fillna("MISSING").astype(str)
        grp = (
            work.groupby(col)[TARGET]
            .agg(n_total="count", n_won="sum", win_rate="mean")
            .reset_index()
            .sort_values("win_rate", ascending=False)
        )
        grp = grp[grp["n_total"] >= min_n]
        try:
            table = pd.crosstab(work[col], work[TARGET])
            chi2, p, _, _ = stats.chi2_contingency(table)
        except Exception:
            chi2, p = np.nan, np.nan
        results[col] = {"tabela": grp, "chi2": chi2, "p": p}
    return results


def conversion_by_year_month(df: pd.DataFrame):
    charts = {}
    if "create_year" in df.columns:
        y = df.groupby("create_year", dropna=True)[TARGET].agg(leads="count", won="sum", win_rate="mean").reset_index()
        y["win_rate_%"] = y["win_rate"] * 100
        charts["year"] = y
    if "create_month" in df.columns:
        m = df.groupby("create_month", dropna=True)[TARGET].agg(leads="count", won="sum", win_rate="mean").reset_index()
        m["win_rate_%"] = m["win_rate"] * 100
        charts["month"] = m
    return charts


def classify_loss_reason(text):
    if pd.isna(text) or str(text).strip() == "":
        return "Sem motivo informado"
    s = str(text).lower()
    financeiro = ["preço", "preco", "valor", "budget", "orçamento", "orcamento", "caro", "concorr", "compet", "fee", "custo"]
    interno = ["intern", "decisão", "decisao", "prioridade", "cancel", "posterg", "adiad", "cliente desist", "sem retorno"]
    tecnico = ["escopo", "técnic", "tecnic", "fit", "solução", "solucao", "prazo", "capacidade", "complex"]
    comercial = ["engaj", "relacion", "contato", "reuni", "follow", "proposta", "negocia", "comercial"]
    if any(k in s for k in financeiro):
        return "Financeiro/Concorrência"
    if any(k in s for k in tecnico):
        return "Técnico/Escopo"
    if any(k in s for k in comercial):
        return "Comercial/Engajamento"
    if any(k in s for k in interno):
        return "Interno/Decisão"
    return "Outros/Não classificado"


def build_loss_taxonomy(df: pd.DataFrame):
    lost = df[df[TARGET] == 0].copy() if TARGET in df.columns else df.copy()
    text_col = "loss_detail_anonim" if "loss_detail_anonim" in lost.columns else None
    if text_col:
        lost["categoria_perda"] = lost[text_col].apply(classify_loss_reason)
        lost["motivo_original"] = lost[text_col].fillna("Sem motivo informado").astype(str)
    else:
        lost["categoria_perda"] = "Sem loss_detail_anonim"
        lost["motivo_original"] = "Coluna não encontrada"
    return lost


def add_loss_stage(df: pd.DataFrame):
    out = df.copy()
    if TARGET in out.columns:
        mask = out[TARGET] == 0
    else:
        mask = pd.Series(True, index=out.index)
    stage = pd.Series("Não perdido", index=out.index, dtype="object")
    has_prop = out["proposalsendingdate"].notna() if "proposalsendingdate" in out.columns else pd.Series(False, index=out.index)
    if "proposalsendingdate_exists" in out.columns:
        has_prop = has_prop | (pd.to_numeric(out["proposalsendingdate_exists"], errors="coerce").fillna(0) > 0)
    has_po = pd.Series(False, index=out.index)
    if "has_purchase_order" in out.columns:
        has_po = pd.to_numeric(out["has_purchase_order"], errors="coerce").fillna(0) > 0
    stage[mask & ~has_prop] = "Pré-proposta"
    stage[mask & has_prop & ~has_po] = "Pós-proposta"
    stage[mask & has_prop & has_po] = "Negociação Final"
    out["estagio_perda"] = stage
    return out


def loss_stage_by_methodology(df: pd.DataFrame, top_n: int = 10):
    work = add_loss_stage(df)
    lost = work[work[TARGET] == 0].copy() if TARGET in work.columns else work.copy()
    if "main_project_methodology" not in lost.columns:
        return pd.DataFrame()
    top_methods = lost["main_project_methodology"].fillna("MISSING").astype(str).value_counts().head(top_n).index
    lost["main_project_methodology"] = lost["main_project_methodology"].fillna("MISSING").astype(str)
    tab = lost[lost["main_project_methodology"].isin(top_methods)].groupby(["main_project_methodology", "estagio_perda"]).size().reset_index(name="perdas")
    return tab


def business_recommendation(row):
    score = row.get("score_conversao", np.nan)
    stage = row.get("estagio_perda", "")
    if pd.isna(score):
        return "Sem score suficiente para recomendação."
    if score >= 0.60:
        return "Priorizar contato comercial e acelerar próximos passos."
    if score >= 0.30:
        return "Manter acompanhamento, revisar proposta e remover objeções."
    return "Baixa prioridade: qualificar melhor antes de investir esforço comercial."
