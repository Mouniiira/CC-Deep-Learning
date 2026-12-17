import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder, TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from sklearn.utils.class_weight import compute_class_weight

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

# ==============================================================================
# 1. CONFIGURATION PAGE & THEME BLEU (CSS PERSONNALISÉ)
# ==============================================================================
st.set_page_config(
    page_title="Classification Type d'Habitation",
    page_icon="🔷",
    layout="wide",
    initial_sidebar_state="expanded",
)

BLUE_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* Fond global dégradé bleu clair */
    .stApp {
        background: linear-gradient(160deg, #eff6ff 0%, #dbeafe 45%, #f0f9ff 100%);
        color: #0f172a;
    }

    /* Sidebar bleu profond */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0c4a6e 0%, #0369a1 52%, #1d4ed8 100%);
        border-right: 2px solid #38bdf8;
    }

    [data-testid="stSidebar"] * {
        color: #f0f9ff !important;
    }

    [data-testid="stSidebar"] .stRadio > label,
    [data-testid="stSidebar"] .stSlider > label,
    [data-testid="stSidebar"] .stSelectbox > label,
    [data-testid="stSidebar"] .stMultiSelect > label {
        color: #bae6fd !important;
        font-weight: 600;
    }

    /* Bannière héro bleue */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #0369a1 52%, #2563eb 100%);
        border: 1px solid #60a5fa;
        border-radius: 18px;
        padding: 1.6rem 2rem;
        color: #ffffff;
        box-shadow: 0 12px 28px rgba(29, 78, 216, 0.22);
        margin-bottom: 1.25rem;
    }

    .hero-banner h1 {
        color: #ffffff !important;
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }

    .hero-banner p {
        color: #dbeafe !important;
        margin: 0;
        font-size: 0.98rem;
    }

    /* Cartes d'information bleues */
    .blue-card {
        background: rgba(255, 255, 255, 0.90);
        border: 1px solid #93c5fd;
        border-left: 5px solid #2563eb;
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        box-shadow: 0 6px 18px rgba(30, 64, 175, 0.08);
        margin-bottom: 1rem;
    }

    .blue-card h3, .blue-card h4 {
        color: #1e3a8a !important;
        margin-top: 0;
    }

    /* Cartes KPI / métriques */
    [data-testid="stMetric"] {
        background: linear-gradient(180deg, #ffffff 0%, #eff6ff 100%);
        border: 1px solid #93c5fd;
        border-top: 4px solid #0284c7;
        border-radius: 14px;
        padding: 0.85rem 1rem;
        box-shadow: 0 4px 14px rgba(2, 132, 199, 0.10);
    }

    [data-testid="stMetricLabel"] {
        color: #0369a1 !important;
        font-weight: 700;
    }

    [data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-weight: 800;
    }

    /* Barre d'onglets bleue */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #dbeafe !important;
        padding: 6px;
        border-radius: 12px;
        border: 1px solid #93c5fd;
    }

    /* Onglets non sélectionnés : texte noir */
    .stTabs [data-baseweb="tab"],
    .stTabs [data-baseweb="tab"] *,
    .stTabs button[role="tab"],
    .stTabs button[role="tab"] * {
        color: #000000 !important;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 9px;
        padding: 8px 16px;
        font-weight: 600;
        font-colour: #000000;
        background-color: transparent;
    }

    /* Survol des onglets non sélectionnés : texte bleu foncé */
    .stTabs [data-baseweb="tab"]:not([aria-selected="true"]):hover,
    .stTabs [data-baseweb="tab"][aria-selected="false"]:hover,
    .stTabs button[role="tab"]:not([aria-selected="true"]):hover {
        background-color: #93c5fd !important;
        color: #000000 !important;
    }

    .stTabs [data-baseweb="tab"]:not([aria-selected="true"]):hover *,
    .stTabs [data-baseweb="tab"][aria-selected="false"]:hover *,
    .stTabs button[role="tab"]:not([aria-selected="true"]):hover * {
        color: #1e3a8a !important;
    }

    /* Onglet actif */
    .stTabs [aria-selected="true"],
    .stTabs button[role="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #0284c7 0%, #1d4ed8 100%) !important;
        color: #1e3a8a !important;
        box-shadow: 0 4px 10px rgba(29, 78, 216, 0.25);
    }

    .stTabs [aria-selected="true"] *,
    .stTabs button[role="tab"][aria-selected="true"] * {
        color: #ffffff !important;
    }

    /* Boutons bleus */
    .stButton > button, .stDownloadButton > button {
        background: linear-gradient(135deg, #0284c7 0%, #1d4ed8 100%);
        color: #ffffff !important;
        border: none;
        border-radius: 10px;
        font-weight: 700;
        padding: 0.55rem 1.15rem;
        box-shadow: 0 5px 14px rgba(29, 78, 216, 0.25);
        transition: transform 0.12s ease, box-shadow 0.12s ease;
    }

    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 18px rgba(29, 78, 216, 0.35);
        background: linear-gradient(135deg, #0369a1 0%, #1e40af 100%);
    }

    /* DataFrames et expanders */
    [data-testid="stDataFrame"] {
        border: 1px solid #93c5fd;
        border-radius: 12px;
        overflow: hidden;
    }

    div[data-testid="stExpander"] {
        background-color: rgba(255, 255, 255, 0.85);
        border: 1px solid #93c5fd;
        border-radius: 12px;
    }
</style>
"""
st.markdown(BLUE_CSS, unsafe_allow_html=True)

sns.set_theme(style="whitegrid")
plt.rcParams["axes.edgecolor"] = "#93c5fd"
plt.rcParams["axes.linewidth"] = 0.9

TARGET_COL = "type_habitation"
JOURS_MAP = {
    "Lundi": 0, "Mardi": 1, "Mercredi": 2, "Jeudi": 3,
    "Vendredi": 4, "Samedi": 5, "Dimanche": 6
}
JOURS_ORDER = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]


# ==============================================================================
# 2. REPRODUCTIBILITÉ, PRÉTRAITEMENT & ARCHITECTURE PYTORCH
# ==============================================================================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@st.cache_data(show_spinner=False)
def load_dataset(csv_path: str = "conso.csv", uploaded_bytes: bytes | None = None) -> pd.DataFrame:
    if uploaded_bytes is not None:
        from io import BytesIO
        return pd.read_csv(BytesIO(uploaded_bytes))
    return pd.read_csv(csv_path)


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    X_feat = data.copy()

    for col in X_feat.columns:
        X_feat[f"{col}_isna"] = X_feat[col].isna().astype(np.float32)

    if "heure" in X_feat.columns:
        heure_rad = 2.0 * np.pi * X_feat["heure"] / 24.0
        X_feat["heure_sin"] = np.sin(heure_rad)
        X_feat["heure_cos"] = np.cos(heure_rad)
        X_feat["heures_bureau"] = ((X_feat["heure"] >= 8) & (X_feat["heure"] <= 18)).astype(float)
        X_feat.loc[X_feat["heure"].isna(), "heures_bureau"] = np.nan

    if "jour_semaine" in X_feat.columns:
        jour_num = X_feat["jour_semaine"].map(JOURS_MAP)
        jour_rad = 2.0 * np.pi * jour_num / 7.0
        X_feat["jour_sin"] = np.sin(jour_rad)
        X_feat["jour_cos"] = np.cos(jour_rad)
        X_feat["est_weekend"] = jour_num.isin([5, 6]).astype(float)
        X_feat.loc[jour_num.isna(), "est_weekend"] = np.nan
        X_feat["jour_semaine"] = X_feat["jour_semaine"].fillna("Inconnu").astype(str)

    if "consommation (kW)" in X_feat.columns and "nombre_personnes" in X_feat.columns:
        denom = X_feat["nombre_personnes"].replace(0, np.nan)
        X_feat["conso_par_personne"] = X_feat["consommation (kW)"] / denom

    if "consommation (kW)" in X_feat.columns:
        X_feat["log_conso"] = np.log1p(np.clip(X_feat["consommation (kW)"], a_min=0, a_max=None))

    if "temperature (°C)" in X_feat.columns and "humidite (%)" in X_feat.columns:
        X_feat["temp_x_humidite"] = X_feat["temperature (°C)"] * (X_feat["humidite (%)"] / 100.0)
        X_feat["ecart_temp_confort"] = np.abs(X_feat["temperature (°C)"] - 20.0)

    if "temperature (°C)" in X_feat.columns and "vitesse_vent (km/h)" in X_feat.columns:
        X_feat["temp_x_vent"] = X_feat["temperature (°C)"] * X_feat["vitesse_vent (km/h)"]

    return X_feat


def build_preprocessor(numeric_features: list[str], categorical_features: list[str], seed: int = 42) -> ColumnTransformer:
    num_pipeline = Pipeline(steps=[
        ("imputer", IterativeImputer(max_iter=15, random_state=seed)),
        ("scaler", StandardScaler())
    ])
    cat_target_pipeline = Pipeline(steps=[
        ("target_enc", TargetEncoder(cv=5, smooth="auto", random_state=seed)),
        ("scaler", StandardScaler())
    ])
    cat_ohe_pipeline = Pipeline(steps=[
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    transformers = []
    if len(numeric_features) > 0:
        transformers.append(("num", num_pipeline, numeric_features))
    if len(categorical_features) > 0:
        transformers.append(("cat_te", cat_target_pipeline, categorical_features))
        transformers.append(("cat_ohe", cat_ohe_pipeline, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")


class TabularResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.45):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(x + self.block(x))


class TabularHabitationClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 64, dropout: float = 0.45):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.res_block1 = TabularResBlock(hidden_dim, dropout=dropout)
        self.res_block2 = TabularResBlock(hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, max(16, hidden_dim // 2)),
            nn.BatchNorm1d(max(16, hidden_dim // 2)),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(max(16, hidden_dim // 2), num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        h = self.input_layer(x)
        h = self.res_block1(h)
        h = self.res_block2(h)
        return self.head(h)


def train_single_model(
    X_tr, y_tr, X_va, y_va,
    num_classes: int,
    hidden_dim: int = 64,
    dropout: float = 0.45,
    lr: float = 0.0003,
    weight_decay: float = 0.02,
    batch_size: int = 32,
    epochs: int = 150,
    patience: int = 30,
    label_smoothing: float = 0.05,
    seed: int = 42,
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long))
    val_ds = TensorDataset(torch.tensor(X_va, dtype=torch.float32), torch.tensor(y_va, dtype=torch.long))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    classes_weights = compute_class_weight(class_weight="balanced", classes=np.unique(y_tr), y=y_tr)
    weight_tensor = torch.tensor(classes_weights, dtype=torch.float32).to(device)

    model = TabularHabitationClassifier(
        input_dim=X_tr.shape[1],
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=8)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0

    for _ in range(1, epochs + 1):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for xb, yb in train_loader:
            if xb.size(0) == 1:
                continue
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            tr_loss += loss.item() * xb.size(0)
            tr_correct += (logits.argmax(dim=1) == yb).sum().item()
            tr_total += xb.size(0)

        tr_loss /= max(tr_total, 1)
        tr_acc = tr_correct / max(tr_total, 1)

        model.eval()
        va_loss, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                va_loss += loss.item() * xb.size(0)
                va_correct += (logits.argmax(dim=1) == yb).sum().item()
                va_total += xb.size(0)

        va_loss /= max(va_total, 1)
        va_acc = va_correct / max(va_total, 1)
        scheduler.step(va_loss)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_val_acc = va_acc
            no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, history, best_val_loss, best_val_acc


def run_full_pipeline(df_raw: pd.DataFrame, cfg: dict, epochs: int, patience: int, n_splits: int = 5, seed: int = 42):
    set_seed(seed)
    df_clean = df_raw.dropna(subset=[TARGET_COL]).reset_index(drop=True)

    le = LabelEncoder()
    y_all = le.fit_transform(df_clean[TARGET_COL])
    class_names = list(le.classes_)
    num_classes = len(class_names)

    X_raw = df_clean.drop(columns=[TARGET_COL])
    X_eng = engineer_features(X_raw)

    cat_cols = ["jour_semaine"] if "jour_semaine" in X_eng.columns else []
    num_cols = [c for c in X_eng.columns if c not in cat_cols]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X_eng, y_all, test_size=0.30, random_state=seed, stratify=y_all
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=seed, stratify=y_temp
    )

    prep_single = build_preprocessor(num_cols, cat_cols, seed=seed)
    X_train_proc = prep_single.fit_transform(X_train, y_train).astype(np.float32)
    X_val_proc = prep_single.transform(X_val).astype(np.float32)
    X_test_proc = prep_single.transform(X_test).astype(np.float32)

    single_model, single_hist, single_val_loss, single_val_acc = train_single_model(
        X_train_proc, y_train, X_val_proc, y_val,
        num_classes=num_classes,
        hidden_dim=cfg["hidden_dim"],
        dropout=cfg["dropout"],
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
        batch_size=cfg["batch_size"],
        epochs=epochs,
        patience=patience,
        seed=seed,
    )

    baselines_rows = []
    for b_name, clf in [
        ("RandomForest", RandomForestClassifier(n_estimators=200, max_depth=6, random_state=seed)),
        ("ExtraTrees", ExtraTreesClassifier(n_estimators=200, max_depth=6, random_state=seed)),
        ("GradientBoosting", GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=seed)),
    ]:
        clf.fit(X_train_proc, y_train)
        v_proba = clf.predict_proba(X_val_proc)
        v_pred = clf.predict(X_val_proc)
        t_proba = clf.predict_proba(X_test_proc)
        t_pred = clf.predict(X_test_proc)
        baselines_rows.append({
            "Modèle": b_name,
            "Val Accuracy": round(float(accuracy_score(y_val, v_pred)), 4),
            "Val F1-Macro": round(float(f1_score(y_val, v_pred, average="macro")), 4),
            "Val Log-Loss": round(float(log_loss(y_val, v_proba)), 4),
            "Test Accuracy": round(float(accuracy_score(y_test, t_pred)), 4),
            "Test Log-Loss": round(float(log_loss(y_test, t_proba)), 4),
        })

    X_full = pd.concat([X_train, X_val], axis=0).reset_index(drop=True)
    y_full = np.concatenate([y_train, y_val], axis=0)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_probs = np.zeros((len(X_full), num_classes), dtype=np.float32)
    test_probs_folds = np.zeros((n_splits, len(X_test), num_classes), dtype=np.float32)
    fold_metrics = []
    fold_models = []
    fold_preps = []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_full, y_full), start=1):
        X_tr_f, y_tr_f = X_full.iloc[tr_idx], y_full[tr_idx]
        X_va_f, y_va_f = X_full.iloc[va_idx], y_full[va_idx]

        prep_f = build_preprocessor(num_cols, cat_cols, seed=seed + fold)
        X_tr_p = prep_f.fit_transform(X_tr_f, y_tr_f).astype(np.float32)
        X_va_p = prep_f.transform(X_va_f).astype(np.float32)
        X_te_p = prep_f.transform(X_test).astype(np.float32)

        m_f, _, v_loss_f, v_acc_f = train_single_model(
            X_tr_p, y_tr_f, X_va_p, y_va_f,
            num_classes=num_classes,
            hidden_dim=cfg["hidden_dim"],
            dropout=cfg["dropout"],
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"],
            batch_size=cfg["batch_size"],
            epochs=epochs,
            patience=patience,
            seed=seed + fold,
        )

        m_f.eval()
        with torch.no_grad():
            va_p = F.softmax(m_f(torch.tensor(X_va_p, dtype=torch.float32).to(device)), dim=1).cpu().numpy()
            te_p = F.softmax(m_f(torch.tensor(X_te_p, dtype=torch.float32).to(device)), dim=1).cpu().numpy()

        oof_probs[va_idx] = va_p
        test_probs_folds[fold - 1] = te_p
        fold_metrics.append({
            "Fold": f"Fold {fold}/{n_splits}",
            "Val Loss": round(float(v_loss_f), 4),
            "Val Accuracy": round(float(v_acc_f), 4),
            "Val F1-Macro": round(float(f1_score(y_va_f, va_p.argmax(axis=1), average="macro")), 4),
        })
        fold_models.append(m_f)
        fold_preps.append(prep_f)

    oof_preds = oof_probs.argmax(axis=1)
    oof_acc = float(accuracy_score(y_full, oof_preds))
    oof_f1 = float(f1_score(y_full, oof_preds, average="macro"))
    oof_loss = float(log_loss(y_full, oof_probs))

    ensemble_test_probs = test_probs_folds.mean(axis=0)
    ensemble_test_preds = ensemble_test_probs.argmax(axis=1)

    test_summary = {
        "Accuracy": round(float(accuracy_score(y_test, ensemble_test_preds)), 4),
        "F1-Macro": round(float(f1_score(y_test, ensemble_test_preds, average="macro")), 4),
        "F1-Weighted": round(float(f1_score(y_test, ensemble_test_preds, average="weighted")), 4),
        "ROC-AUC (OvR)": round(float(roc_auc_score(y_test, ensemble_test_probs, multi_class="ovr", average="macro")), 4),
        "Log-Loss": round(float(log_loss(y_test, ensemble_test_probs)), 4),
    }

    return {
        "df_clean": df_clean,
        "X_eng": X_eng,
        "class_names": class_names,
        "le": le,
        "single_hist": single_hist,
        "single_val_loss": single_val_loss,
        "single_val_acc": single_val_acc,
        "baselines_df": pd.DataFrame(baselines_rows),
        "fold_metrics_df": pd.DataFrame(fold_metrics),
        "oof_acc": oof_acc,
        "oof_f1": oof_f1,
        "oof_loss": oof_loss,
        "y_test": y_test,
        "ensemble_test_probs": ensemble_test_probs,
        "ensemble_test_preds": ensemble_test_preds,
        "test_summary": test_summary,
        "fold_models": fold_models,
        "fold_preps": fold_preps,
        "device": str(device),
    }


# ==============================================================================
# 3. EN-TÊTE & SIDEBAR DE CONTRÔLE
# ==============================================================================
st.markdown(
    """
    <div class="hero-banner">
        <h1>🔷 Classification Multi-Classe du Type d'Habitation</h1>
        <p>Exploration interactive, contrôle qualité des données, Feature Engineering & Ensemble Deep Learning PyTorch (5-Fold Soft Voting) sur <code>conso.csv</code></p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 🌊 Source des Données")
    uploaded_file = st.file_uploader("Charger un fichier CSV (optionnel)", type=["csv"])
    uploaded_bytes = uploaded_file.getvalue() if uploaded_file is not None else None

    st.markdown("---")
    st.markdown("### ⚙️ Hyperparamètres PyTorch")
    hidden_dim = st.select_slider("Dimension cachée (`hidden_dim`)", options=[32, 64, 128, 256], value=64)
    dropout = st.slider("Taux de Dropout", min_value=0.0, max_value=0.65, value=0.45, step=0.05)
    lr = st.select_slider("Learning Rate (`lr`)", options=[0.0001, 0.0003, 0.0005, 0.001], value=0.0003)
    weight_decay = st.select_slider("Weight Decay (L2)", options=[0.0001, 0.001, 0.005, 0.01, 0.02, 0.05], value=0.02)
    batch_size = st.select_slider("Taille de batch (`batch_size`)", options=[16, 32, 64], value=32)

    st.markdown("---")
    st.markdown("### 🔁 Entraînement & Validation")
    epochs = st.slider("Époques max", min_value=20, max_value=250, value=150, step=10)
    patience = st.slider("Patience Early Stopping", min_value=5, max_value=50, value=30, step=5)
    n_splits = st.slider("Nombre de plis (StratifiedKFold)", min_value=3, max_value=10, value=5, step=1)
    run_train_btn = st.button("🚀 Lancer / Recalculer l'Ensemble PyTorch", use_container_width=True)

df_raw = load_dataset(csv_path="conso.csv", uploaded_bytes=uploaded_bytes)

if "pipeline_results" not in st.session_state or run_train_btn:
    with st.spinner("Entraînement des modèles baselines et de l'ensemble PyTorch en cours..."):
        cfg_active = {
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
        }
        st.session_state["pipeline_results"] = run_full_pipeline(
            df_raw=df_raw,
            cfg=cfg_active,
            epochs=epochs,
            patience=patience,
            n_splits=n_splits,
            seed=42,
        )
        st.session_state["active_cfg"] = cfg_active

res = st.session_state["pipeline_results"]
df_clean = res["df_clean"]
class_names = res["class_names"]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Lignes Brutes", f"{len(df_raw):,}")
k2.metric("Lignes Exploitables", f"{len(df_clean):,}", delta=f"-{len(df_raw) - len(df_clean)} cible NaN")
k3.metric("OOF Accuracy (5-Fold)", f"{res['oof_acc']:.4f}", delta=f"{res['oof_acc'] - (1/len(class_names)):+.4f} vs hasard")
k4.metric("OOF F1-Macro", f"{res['oof_f1']:.4f}")
k5.metric("Test Accuracy (Ensemble)", f"{res['test_summary']['Accuracy']:.4f}", delta=f"AUC: {res['test_summary']['ROC-AUC (OvR)']:.4f}")


# ==============================================================================
# 4. ONGLETS : VÉRIFICATION, VISUALISATION, MODÈLES & PRÉDICTION
# ==============================================================================

tab_verify, tab_viz, tab_dl, tab_predict = st.tabs([
    "🔍 1. Vérification & Audit des Données",
    "📊 2. Visualisations Exploratoires Multi-Angles",
    "🧠 3. Modèles, 5-Fold CV & Diagnostic",
    "🎯 4. Simulateur & Prédiction Temps Réel",
])

with tab_verify:
    st.markdown('<div class="blue-card"><h3>Contrôle Qualité, Valeurs Manquantes, Doublons & Aberrations</h3><p>Inspectez la structure, les types, les valeurs manquantes, les doublons, la distribution des catégories et les valeurs extrêmes (IQR).</p></div>', unsafe_allow_html=True)

    c_filt1, c_filt2, c_filt3 = st.columns(3)
    selected_classes = c_filt1.multiselect(
        "Filtrer par type d'habitation",
        options=sorted(df_raw[TARGET_COL].dropna().unique().tolist()) + ["[Cible Manquante]"],
        default=sorted(df_raw[TARGET_COL].dropna().unique().tolist()) + ["[Cible Manquante]"],
    )
    selected_days = c_filt2.multiselect(
        "Filtrer par jour de la semaine",
        options=JOURS_ORDER + ["[Jour Manquant]"],
        default=JOURS_ORDER + ["[Jour Manquant]"],
    )
    n_rows_preview = c_filt3.slider("Lignes affichées dans l'aperçu", min_value=10, max_value=200, value=30, step=10)

    df_view = df_raw.copy()
    df_view["_target_tag"] = df_view[TARGET_COL].fillna("[Cible Manquante]")
    df_view["_day_tag"] = df_view["jour_semaine"].fillna("[Jour Manquant]")
    df_filtered = df_view[
        df_view["_target_tag"].isin(selected_classes) & df_view["_day_tag"].isin(selected_days)
    ].drop(columns=["_target_tag", "_day_tag"])

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Lignes Filtrées", f"{len(df_filtered):,}")
    col_b.metric("Doublons Exacts", f"{int(df_filtered.duplicated().sum()):,}")
    col_c.metric("Cellules Manquantes", f"{int(df_filtered.isna().sum().sum()):,}")
    col_d.metric("Taux Global de NaN", f"{df_filtered.isna().mean().mean() * 100:.2f}%")

    st.subheader("1.1 Audit par Colonne (Type, Valeurs Manquantes, Uniques, Min / Médiane / Max)")
    num_cols_all = df_raw.select_dtypes(include=[np.number]).columns.tolist()
    audit_rows = []
    for col in df_raw.columns:
        s = df_filtered[col]
        row = {
            "Colonne": col,
            "Dtype": str(s.dtype),
            "Non-Nuls": int(s.notna().sum()),
            "Manquants": int(s.isna().sum()),
            "% Manquant": round(float(s.isna().mean() * 100), 2),
            "Valeurs Uniques": int(s.nunique(dropna=True)),
        }
        if col in num_cols_all:
            row["Min"] = round(float(s.min()), 4) if s.notna().any() else np.nan
            row["Médiane"] = round(float(s.median()), 4) if s.notna().any() else np.nan
            row["Moyenne"] = round(float(s.mean()), 4) if s.notna().any() else np.nan
            row["Max"] = round(float(s.max()), 4) if s.notna().any() else np.nan
        else:
            top_val = s.mode(dropna=True)
            row["Min"] = str(top_val.iloc[0]) if len(top_val) > 0 else "-"
            row["Médiane"] = "-"
            row["Moyenne"] = "-"
            row["Max"] = "-"
        audit_rows.append(row)
    st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)

    st.subheader("1.2 Vérification des Valeurs Atypiques (Méthode IQR) & Complétude")
    col_iqr, col_miss = st.columns([1.2, 1])

    with col_iqr:
        outlier_rows = []
        for col in num_cols_all:
            s_num = df_filtered[col].dropna()
            if len(s_num) > 0:
                q1 = s_num.quantile(0.25)
                q3 = s_num.quantile(0.75)
                iqr = q3 - q1
                low_b = q1 - 1.5 * iqr
                high_b = q3 + 1.5 * iqr
                n_out = int(((s_num < low_b) | (s_num > high_b)).sum())
                outlier_rows.append({
                    "Variable": col,
                    "Q1": round(float(q1), 2),
                    "Q3": round(float(q3), 2),
                    "IQR": round(float(iqr), 2),
                    "Borne Basse": round(float(low_b), 2),
                    "Borne Haute": round(float(high_b), 2),
                    "Outliers (IQR)": n_out,
                })
        st.dataframe(pd.DataFrame(outlier_rows), use_container_width=True, hide_index=True)

    with col_miss:
        fig_m, ax_m = plt.subplots(figsize=(6.5, 4.2))
        missing_pct = (df_filtered.isna().mean() * 100).sort_values(ascending=True)
        bars = ax_m.barh(missing_pct.index, missing_pct.values, color="#0284c7", edgecolor="#1e3a8a")
        ax_m.set_title("Pourcentage de valeurs manquantes par colonne", color="#1e3a8a", fontweight="bold")
        ax_m.set_xlabel("% de valeurs manquantes")
        ax_m.set_xlim(0, max(25, float(missing_pct.max()) * 1.18))
        for bar, val in zip(bars, missing_pct.values):
            ax_m.text(val + 0.4, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5, color="#0f172a")
        plt.tight_layout()
        st.pyplot(fig_m)
        plt.close(fig_m)

    st.subheader("1.3 Tableaux Croisés Catégoriels & Aperçu Filtré")
    ct_col1, ct_col2 = st.columns(2)
    with ct_col1:
        st.caption("Répartition `jour_semaine` × `type_habitation` (effectifs)")
        ct_counts = pd.crosstab(
            df_filtered["jour_semaine"].fillna("Manquant"),
            df_filtered[TARGET_COL].fillna("Manquant"),
            margins=True,
        )
        st.dataframe(ct_counts, use_container_width=True)
    with ct_col2:
        st.caption("Répartition `nombre_personnes` × `type_habitation` (proportions par ligne)")
        ct_prop = pd.crosstab(
            df_filtered["nombre_personnes"].astype(str).fillna("Manquant"),
            df_filtered[TARGET_COL].fillna("Manquant"),
            normalize="index",
        ).round(3)
        st.dataframe(ct_prop, use_container_width=True)

    st.caption(f"Aperçu interactif ({min(n_rows_preview, len(df_filtered))} premières lignes)")
    st.dataframe(df_filtered.head(n_rows_preview), use_container_width=True)

    csv_export = df_filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Télécharger la sélection filtrée (CSV)",
        data=csv_export,
        file_name="conso_filtre_bleu.csv",
        mime="text/csv",
    )

with tab_viz:
    st.markdown('<div class="blue-card"><h3>Exploration Visuelle des Distributions, Corrélations & Cycles Temporels</h3><p>Comparez les distributions (Boxplot + Stripplot, Densité KDE), corrélations, nuages de points et profils horaires/journaliers en nuances de bleu.</p></div>', unsafe_allow_html=True)

    num_features_viz = [
        "temperature (°C)", "humidite (%)", "vitesse_vent (km/h)",
        "heure", "nombre_personnes", "consommation (kW)"
    ]
    chosen_num = st.selectbox("Variable numérique principale à analyser", options=num_features_viz, index=5)

    v1, v2 = st.columns(2)

    with v1:
        fig_box, ax_box = plt.subplots(figsize=(6.8, 4.4))
        sns.boxplot(
            data=df_clean, x=TARGET_COL, y=chosen_num,
            palette=["#38bdf8", "#0284c7", "#1e3a8a"], ax=ax_box
        )
        sns.stripplot(
            data=df_clean.sample(min(220, len(df_clean)), random_state=42),
            x=TARGET_COL, y=chosen_num, color="#0f172a", alpha=0.28, size=2.5, ax=ax_box
        )
        ax_box.set_title(f"Boxplot de '{chosen_num}' par type d'habitation", color="#1e3a8a", fontweight="bold")
        ax_box.set_xlabel("")
        plt.tight_layout()
        st.pyplot(fig_box)
        plt.close(fig_box)

    with v2:
        fig_kde, ax_kde = plt.subplots(figsize=(6.8, 4.4))
        kde_colors = {"Appartement": "#38bdf8", "Bureau": "#0284c7", "Maison": "#1e3a8a"}
        for cls_lbl in sorted(df_clean[TARGET_COL].unique()):
            sub = df_clean[df_clean[TARGET_COL] == cls_lbl][chosen_num].dropna()
            if len(sub) > 1:
                sns.kdeplot(
                    data=sub, fill=True, alpha=0.32, linewidth=2.2,
                    color=kde_colors.get(cls_lbl, "#2563eb"), label=cls_lbl, ax=ax_kde
                )
        ax_kde.set_title(f"Densité (KDE) de '{chosen_num}' par classe", color="#1e3a8a", fontweight="bold")
        ax_kde.legend(title="Type d'habitation")
        plt.tight_layout()
        st.pyplot(fig_kde)
        plt.close(fig_kde)

    v3, v4 = st.columns(2)

    with v3:
        fig_hm, ax_hm = plt.subplots(figsize=(6.8, 4.8))
        corr_df = df_clean[num_features_viz].corr()
        cmap_blue = sns.light_palette("#1d4ed8", as_cmap=True)
        sns.heatmap(corr_df, annot=True, fmt=".2f", cmap=cmap_blue, square=True, linewidths=0.5, ax=ax_hm)
        ax_hm.set_title("Matrice de corrélation linéaire (nuances de bleu)", color="#1e3a8a", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig_hm)
        plt.close(fig_hm)

    with v4:
        fig_sc, ax_sc = plt.subplots(figsize=(6.8, 4.8))
        sns.scatterplot(
            data=df_clean,
            x="temperature (°C)",
            y="consommation (kW)",
            hue=TARGET_COL,
            size="nombre_personnes",
            sizes=(25, 130),
            alpha=0.72,
            palette=["#0ea5e9", "#1d4ed8", "#0c4a6e"],
            ax=ax_sc,
        )
        ax_sc.set_title("Température vs Consommation (kW) selon taille & classe", color="#1e3a8a", fontweight="bold")
        ax_sc.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0, fontsize=8)
        plt.tight_layout()
        st.pyplot(fig_sc)
        plt.close(fig_sc)

    st.subheader("2.2 Profils Temporels (Heure de la Journée & Jour de la Semaine)")
    t1, t2 = st.columns(2)

    with t1:
        fig_hr, ax_hr = plt.subplots(figsize=(6.8, 4.2))
        hr_df = df_clean.dropna(subset=["heure"]).groupby(["heure", TARGET_COL])[chosen_num].mean().reset_index()
        sns.lineplot(
            data=hr_df, x="heure", y=chosen_num, hue=TARGET_COL,
            marker="o", markersize=4, linewidth=2.0,
            palette=["#38bdf8", "#0284c7", "#1e3a8a"], ax=ax_hr
        )
        ax_hr.set_title(f"Moyenne horaire de '{chosen_num}' par classe", color="#1e3a8a", fontweight="bold")
        ax_hr.set_xticks(range(0, 24, 2))
        plt.tight_layout()
        st.pyplot(fig_hr)
        plt.close(fig_hr)

    with t2:
        fig_dy, ax_dy = plt.subplots(figsize=(6.8, 4.2))
        dy_df = df_clean.dropna(subset=["jour_semaine"]).groupby(["jour_semaine", TARGET_COL])[chosen_num].mean().reset_index()
        dy_df["jour_semaine"] = pd.Categorical(dy_df["jour_semaine"], categories=JOURS_ORDER, ordered=True)
        dy_df = dy_df.sort_values("jour_semaine")
        sns.barplot(
            data=dy_df, x="jour_semaine", y=chosen_num, hue=TARGET_COL,
            palette=["#38bdf8", "#0284c7", "#1e3a8a"], ax=ax_dy
        )
        ax_dy.set_title(f"Moyenne journalière de '{chosen_num}' par classe", color="#1e3a8a", fontweight="bold")
        ax_dy.set_xlabel("")
        plt.xticks(rotation=25)
        plt.tight_layout()
        st.pyplot(fig_dy)
        plt.close(fig_dy)

with tab_dl:
    st.markdown(
        '<div class="blue-card"><h3>Courbes d\'Apprentissage, Validation Croisée Stratifiée & Comparaison Baselines</h3>'
        '<p>Visualisez le comportement du réseau <code>TabularHabitationClassifier</code>, les scores par pli, l\'ensemble 5-Fold (Soft Voting) et les modèles d\'arbres de référence.</p></div>',
        unsafe_allow_html=True,
    )

    c_train, c_mat = st.columns(2)

    with c_train:
        hist = res["single_hist"]
        fig_l, ax_l = plt.subplots(figsize=(6.8, 4.2))
        ax_l.plot(hist["train_loss"], label="Train Loss", color="#1d4ed8", linewidth=2.2)
        ax_l.plot(hist["val_loss"], label="Validation Loss", color="#0ea5e9", linewidth=2.2, linestyle="--")
        ax_l.axhline(np.log(len(class_names)), color="#0c4a6e", linestyle=":", linewidth=1.3, label=f"Hasard ln({len(class_names)})={np.log(len(class_names)):.3f}")
        ax_l.set_title("Évolution de la Loss (Split Initial)", color="#1e3a8a", fontweight="bold")
        ax_l.set_xlabel("Époque")
        ax_l.set_ylabel("Loss")
        ax_l.legend()
        plt.tight_layout()
        st.pyplot(fig_l)
        plt.close(fig_l)

    with c_mat:
        fig_a, ax_a = plt.subplots(figsize=(6.8, 4.2))
        ax_a.plot(hist["train_acc"], label="Train Accuracy", color="#1d4ed8", linewidth=2.2)
        ax_a.plot(hist["val_acc"], label="Validation Accuracy", color="#0ea5e9", linewidth=2.2, linestyle="--")
        ax_a.axhline(1 / len(class_names), color="#0c4a6e", linestyle=":", linewidth=1.3, label=f"Hasard 1/{len(class_names)}={1/len(class_names):.3f}")
        ax_a.set_title("Évolution de l'Accuracy (Split Initial)", color="#1e3a8a", fontweight="bold")
        ax_a.set_xlabel("Époque")
        ax_a.set_ylabel("Accuracy")
        ax_a.legend()
        plt.tight_layout()
        st.pyplot(fig_a)
        plt.close(fig_a)

    st.subheader("3.1 Détails du 5-Fold Stratified CV & Matrice de Confusion (Ensemble Soft Voting sur Test)")
    f_col1, f_col2 = st.columns([1.15, 1])

    with f_col1:
        st.dataframe(res["fold_metrics_df"], use_container_width=True, hide_index=True)
        st.markdown("**Métriques Globales — Ensemble 5-Fold (Soft Voting) sur Jeu de Test :**")
        st.dataframe(pd.DataFrame([res["test_summary"]]), use_container_width=True, hide_index=True)

        st.markdown("**Comparaison avec des modèles tabulaires classiques (Arbres) :**")
        st.dataframe(res["baselines_df"], use_container_width=True, hide_index=True)

    with f_col2:
        cm = confusion_matrix(res["y_test"], res["ensemble_test_preds"])
        fig_cm, ax_cm = plt.subplots(figsize=(5.8, 4.5))
        sns.heatmap(
            cm, annot=True, fmt="d",
            cmap=sns.light_palette("#1d4ed8", as_cmap=True),
            xticklabels=class_names, yticklabels=class_names,
            linewidths=0.6, ax=ax_cm
        )
        ax_cm.set_title("Matrice de Confusion — Jeu de Test (Ensemble)", color="#1e3a8a", fontweight="bold")
        ax_cm.set_xlabel("Classe Prédite")
        ax_cm.set_ylabel("Classe Réelle")
        plt.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    with st.expander("Voir le rapport de classification détaillé (Précision, Rappel, F1-Score par classe)"):
        rep_dict = classification_report(
            res["y_test"], res["ensemble_test_preds"],
            target_names=class_names, output_dict=True, zero_division=0
        )
        st.dataframe(pd.DataFrame(rep_dict).transpose().round(4), use_container_width=True)

    st.info(
        f"**Synthèse diagnostique :** L'ensemble 5-Fold (`Soft Voting`) obtient **OOF Accuracy = {res['oof_acc']:.4f}**, "
        f"**OOF F1-Macro = {res['oof_f1']:.4f}** et **OOF Log-Loss = {res['oof_loss']:.4f}**, un niveau proche de la référence "
        f"aléatoire à 3 classes (`~0.3333` d'accuracy et `~1.0986` de loss) ainsi que des modèles d'arbres (`RandomForest`, "
        f"`ExtraTrees`, `GradientBoosting`). Cela reflète la faible séparabilité des classes dans `conso.csv` (valeurs manquantes "
        f"et chevauchement des distributions entre `Appartement`, `Bureau` et `Maison`)."
    )

with tab_predict:
    st.markdown('<div class="blue-card"><h3>Simulateur d\'Observation & Prédiction par l\'Ensemble 5-Fold</h3><p>Ajustez les paramètres météo, temporels et énergétiques pour estimer les probabilités de chaque type d\'habitation.</p></div>', unsafe_allow_html=True)

    p1, p2, p3 = st.columns(3)
    with p1:
        in_temp = st.slider("Température (°C)", min_value=-15.0, max_value=45.0, value=18.5, step=0.5)
        in_hum = st.slider("Humidité (%)", min_value=5.0, max_value=100.0, value=55.0, step=1.0)
        in_wind = st.slider("Vitesse du vent (km/h)", min_value=0.0, max_value=80.0, value=12.0, step=0.5)
    with p2:
        in_jour = st.selectbox("Jour de la semaine", options=JOURS_ORDER, index=1)
        in_heure = st.slider("Heure de la journée (0–23)", min_value=0, max_value=23, value=14, step=1)
        in_pers = st.slider("Nombre de personnes", min_value=1, max_value=10, value=4, step=1)
    with p3:
        in_conso = st.slider("Consommation (kW)", min_value=0.1, max_value=20.0, value=6.5, step=0.1)

    obs_df = pd.DataFrame([{
        "temperature (°C)": in_temp,
        "humidite (%)": in_hum,
        "vitesse_vent (km/h)": in_wind,
        "jour_semaine": in_jour,
        "heure": float(in_heure),
        "nombre_personnes": float(in_pers),
        "consommation (kW)": in_conso,
    }])

    obs_eng = engineer_features(obs_df)
    probs_folds = []
    device_obj = torch.device(res["device"])
    for prep_m, mdl_m in zip(res["fold_preps"], res["fold_models"]):
        x_proc = prep_m.transform(obs_eng).astype(np.float32)
        mdl_m.eval()
        with torch.no_grad():
            logits = mdl_m(torch.tensor(x_proc, dtype=torch.float32).to(device_obj))
            probs_folds.append(F.softmax(logits, dim=1).cpu().numpy()[0])

    avg_p = np.mean(probs_folds, axis=0)
    pred_idx = int(np.argmax(avg_p))
    pred_label = class_names[pred_idx]

    r1, r2 = st.columns([1, 1.3])
    with r1:
        st.markdown(
            f"""
            <div class="blue-card">
                <h4>Classe Prédite (Soft Voting)</h4>
                <h2 style="color:#1d4ed8; margin:0.2rem 0;">🔷 {pred_label}</h2>
                <p style="margin-bottom:0;">Confiance maximale estimée : <strong>{avg_p[pred_idx]*100:.2f}%</strong></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        proba_table = pd.DataFrame({
            "Classe": class_names,
            "Probabilité": np.round(avg_p, 4),
            "Pourcentage (%)": np.round(avg_p * 100, 2),
        })
        st.dataframe(proba_table, use_container_width=True, hide_index=True)

    with r2:
        fig_pr, ax_pr = plt.subplots(figsize=(6.4, 3.8))
        bar_cols = ["#1e3a8a", "#0284c7", "#38bdf8"][:len(class_names)]
        bars_p = ax_pr.bar(class_names, avg_p * 100, color=bar_cols, edgecolor="#0f172a")
        ax_pr.set_title("Distribution des probabilités prédites (%)", color="#1e3a8a", fontweight="bold")
        ax_pr.set_ylabel("Probabilité (%)")
        ax_pr.set_ylim(0, max(50.0, float(np.max(avg_p * 100)) * 1.2))
        for b, val in zip(bars_p, avg_p * 100):
            ax_pr.text(b.get_x() + b.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", fontweight="bold", color="#0f172a")
        plt.tight_layout()
        st.pyplot(fig_pr)
        plt.close(fig_pr)