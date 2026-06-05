import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.model_selection import train_test_split

from .config import TARGET, CATEGORICAL, NUMERIC, AUSTRALIA_VALUES, HIGH_MISSING_VARS, SEED


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Padroniza a base do CRM para o dashboard e cria variáveis temporais/auxiliares."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    rename_map = {
        "Value Anonim": "value_anonim",
        "commercial_lead.status": "status",
        "loss detail anonim": "loss_detail_anonim",
        "Loss Detail Anonim": "loss_detail_anonim",
    }
    for old, new in rename_map.items():
        if old in df.columns and new not in df.columns:
            df = df.rename(columns={old: new})

    if TARGET in df.columns:
        if not pd.api.types.is_numeric_dtype(df[TARGET]):
            # Coluna ainda é string: mapeia WON→1, LOST→0
            # Leads ativos (outros status) ficam como NaN — NÃO usar fillna(0)
            df[TARGET] = (
                df[TARGET].astype(str).str.strip().str.upper()
                .map({"WON": 1, "LOST": 0})
                # sem .fillna(0) — NaN = lead ativo/em andamento
            )
        else:
            # Coluna já é numérica: preserva valores, converte para float
            # Float permite NaN (leads ativos). Não usar fillna(0) nem astype(int).
            df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    for col in ["createdat", "demanddate", "proposalsendingdate", "closedat", "viableprojectstart"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    if "createdat" in df.columns:
        df["create_year"] = df["createdat"].dt.year
        df["create_month"] = df["createdat"].dt.month

    for col in ["base", "base_group", "allocation_group"]:
        if col in df.columns:
            df = df[~df[col].isin(AUSTRALIA_VALUES)]

    if "proposalsendingdate" in df.columns and "proposalsendingdate_exists" not in df.columns:
        df["proposalsendingdate_exists"] = df["proposalsendingdate"].notna().astype(int)
    if "viableprojectstart" in df.columns and "viableprojectstart_exists" not in df.columns:
        df["viableprojectstart_exists"] = df["viableprojectstart"].notna().astype(int)
    if "has_purchase_order" in df.columns:
        if not pd.api.types.is_numeric_dtype(df["has_purchase_order"]):
            df["has_purchase_order"] = df["has_purchase_order"].astype(str).str.lower().isin(["1", "true", "yes", "sim", "y"]).astype(int)

    def days_between(end_col, start_col, new_col):
        if new_col not in df.columns and end_col in df.columns and start_col in df.columns:
            df[new_col] = (pd.to_datetime(df[end_col], errors="coerce") - pd.to_datetime(df[start_col], errors="coerce")).dt.days

    days_between("proposalsendingdate", "createdat", "tempo_criacao_proposta")
    days_between("demanddate", "createdat", "days_demand_to_create")

    if "days_since_proposal" not in df.columns and "proposalsendingdate" in df.columns:
        reference = pd.Timestamp.today().normalize()
        if "closedat" in df.columns:
            end = df["closedat"].fillna(reference)
        else:
            end = reference
        df["days_since_proposal"] = (pd.to_datetime(end, errors="coerce") - df["proposalsendingdate"]).dt.days

    return df.reset_index(drop=True)


def available_features(df: pd.DataFrame, features: list[str]) -> list[str]:
    return [f for f in features if f in df.columns]


def impute_dataframe(df: pd.DataFrame, estrategia: str = "missing_cat") -> pd.DataFrame:
    df = df.copy()
    if estrategia == "drop_high":
        df = df.drop(columns=[c for c in HIGH_MISSING_VARS if c in df.columns], errors="ignore")

    cat = [c for c in CATEGORICAL if c in df.columns]
    num = [c for c in NUMERIC if c in df.columns]

    for c in cat:
        if estrategia == "simple":
            moda = df[c].mode(dropna=True)
            df[c] = df[c].fillna(moda.iloc[0] if len(moda) else "UNKNOWN")
        else:
            df[c] = df[c].fillna("MISSING")

    for c in num:
        median = df[c].median() if pd.api.types.is_numeric_dtype(df[c]) else pd.to_numeric(df[c], errors="coerce").median()
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0 if pd.isna(median) else median)

    return df


def _to_numeric_array(X):
    """Converte qualquer coluna numérica para número de forma segura.

    Isso evita erro quando a planilha traz algum valor textual em uma coluna
    que deveria ser numérica. Valores não conversíveis viram NaN e são tratados
    pelo SimpleImputer logo em seguida.
    """
    return pd.DataFrame(X).apply(pd.to_numeric, errors="coerce").to_numpy()


def _to_string_array(X):
    """Converte categóricas para texto antes do OneHotEncoder.

    Isso evita o erro: Cannot use constant strategy with non-numeric data...
    quando existem textos como EXISTING_ACCOUNT, True/False, números e vazios
    misturados na mesma coluna.
    """
    frame = pd.DataFrame(X).astype("object")
    frame = frame.where(pd.notna(frame), "MISSING")
    return frame.astype(str).to_numpy()


def make_preprocessor(features: list[str]) -> ColumnTransformer:
    # Mantém a lógica metodológica do TCC: variáveis numéricas vão para scaler,
    # e todo o restante entra como categórica. Isso deixa o app mais robusto
    # para planilhas com tipos mistos ou pequenas diferenças de preenchimento.
    num = [f for f in features if f in NUMERIC]
    cat = [f for f in features if f not in num]

    numeric_pipe = Pipeline([
        ("to_numeric", FunctionTransformer(_to_numeric_array, validate=False)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("to_string", FunctionTransformer(_to_string_array, validate=False)),
        ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", max_categories=15, sparse_output=False)),
    ])

    transformers = []
    if num:
        transformers.append(("num", numeric_pipe, num))
    if cat:
        transformers.append(("cat", categorical_pipe, cat))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def split_temporal(df: pd.DataFrame, ano_teste: int = 2024, ano_val: int = 2023):
    if "create_year" not in df.columns or df["create_year"].isna().all():
        return split_random(df)
    treino = df[df["create_year"] < ano_val].copy()
    val = df[df["create_year"] == ano_val].copy()
    teste = df[df["create_year"] >= ano_teste].copy()
    if len(treino) == 0 or len(teste) == 0 or treino[TARGET].dropna().nunique() < 2 or teste[TARGET].dropna().nunique() < 2:
        tr, te = split_random(df)
        return tr, pd.DataFrame(columns=df.columns), te
    return treino, val, teste


def split_random(df: pd.DataFrame, test_size: float = 0.2):
    if df[TARGET].dropna().nunique() < 2 or len(df) < 10:
        return df.copy(), df.copy()
    try:
        train, test = train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=SEED)
    except Exception:
        train, test = train_test_split(df, test_size=test_size, random_state=SEED)
    return train.copy(), test.copy()


def split_train_test(df: pd.DataFrame, year_test: int = 2024):
    if "create_year" in df.columns and df["create_year"].notna().any():
        train = df[df["create_year"] < year_test].copy()
        test = df[df["create_year"] >= year_test].copy()
        if len(train) > 0 and len(test) > 0 and train[TARGET].dropna().nunique() == 2 and test[TARGET].dropna().nunique() == 2:
            return train, test, "Temporal"
    train, test = split_random(df)
    return train, test, "Aleatório (fallback)"
