TARGET = "status"
SEED = 42

FEATURES_T0 = [
    "source", "main_project_methodology", "projectmodel", "base_group",
    "is_new_client", "value_anonim", "estimatedfte", "estimated_fte_fulltime",
    "estimated_fte_parttime", "estimated_fte_qa", "estimateddurationinweeks",
    "growthtype", "lead_group", "new_client_industry", "new_client_sector",
    "create_month", "create_year",
]
FEATURES_T1_EXTRA = ["viableprojectstart_exists", "days_demand_to_create"]
FEATURES_T2_EXTRA = ["tempo_criacao_proposta", "proposalsendingdate_exists", "has_purchase_order"]
FEATURES_T3_EXTRA = ["likelihood", "days_since_proposal"]

STAGE_FEATURES = {
    "T0": FEATURES_T0,
    "T1": FEATURES_T0 + FEATURES_T1_EXTRA,
    "T2": FEATURES_T0 + FEATURES_T1_EXTRA + FEATURES_T2_EXTRA,
    "T3": FEATURES_T0 + FEATURES_T1_EXTRA + FEATURES_T2_EXTRA + FEATURES_T3_EXTRA,
}

BLACKLIST = [
    "closedat", "tempo_total", "tempo_proposta_fechamento", "statusupdatedat",
    "loss_detail_anonim",
]

CATEGORICAL = [
    "source", "main_project_methodology", "projectmodel", "base_group",
    "growthtype", "lead_group", "new_client_industry", "new_client_sector",
    "is_new_client", "has_purchase_order", "viableprojectstart_exists",
    "proposalsendingdate_exists",
]
NUMERIC = [
    "value_anonim", "estimatedfte", "estimated_fte_fulltime",
    "estimated_fte_parttime", "estimated_fte_qa", "estimateddurationinweeks",
    "likelihood", "tempo_criacao_proposta", "days_demand_to_create",
    "days_since_proposal", "create_month", "create_year",
]
HIGH_MISSING_VARS = ["projecttheme", "allocation_group", "sec_project_methodology"]
AUSTRALIA_VALUES = ["AUS_WA", "WA", "Australia"]

DESCRIPTIVE_VARS = [
    "main_project_methodology", "source", "growthtype", "lead_group",
    "is_new_client", "base_group", "projectmodel",
]
