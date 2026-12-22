import io
import os
import re
import gzip
import zipfile
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib

st.set_page_config(page_title="Stokta Tükenme Riski Tahmin Paneli", page_icon="📦", layout="wide", initial_sidebar_state="expanded")

# --- Özel CSS (Temiz StokAI Analitik Paneli Tasarımı) ---
st.markdown("""
<style>
    .stApp { background-color: #f8fafc; }
    .block-container { padding-top: 4rem; padding-bottom: 2rem; max-width: 1400px; }
    .top-header {
        display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
        background: #ffffff; padding: 14px 20px; border-radius: 14px;
        border: 1px solid #e2e8f0; margin-bottom: 16px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .brand-wrap { display: flex; align-items: center; gap: 12px; }
    .brand-icon {
        width: 40px; height: 40px; border-radius: 10px; background: #0284c7;
        color: white; display: flex; align-items: center; justify-content: center;
        font-size: 20px; font-weight: bold;
    }
    .brand-title { font-size: 19px; font-weight: 700; color: #0f172a; margin: 0; line-height: 1.2; }
    .brand-sub { font-size: 12.5px; color: #64748b; margin: 0; }
    .badge-row { display: flex; flex-wrap: wrap; gap: 8px; }
    .pill {
        font-size: 12px; font-weight: 600; padding: 5px 12px; border-radius: 999px;
        border: 1px solid #e2e8f0; background: #f8fafc; color: #334155;
    }
    .pill-blue { background: #eff6ff; border-color: #bae6fd; color: #0369a1; }
    .pill-green { background: #ecfdf5; border-color: #a7f3d0; color: #047857; }
    .card {
        background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px;
        padding: 18px 20px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        margin-bottom: 14px;
    }
    .mini-kpi {
        background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;
        padding: 12px 14px;
    }
    .mini-kpi-label { font-size: 12px; color: #64748b; margin-bottom: 4px; }
    .mini-kpi-val { font-size: 20px; font-weight: 700; color: #0f172a; }
    .alert-high {
        background: #fef2f2; border: 1px solid #fecaca; color: #991b1b;
        border-radius: 10px; padding: 12px 16px; font-size: 13.5px; margin-top: 14px;
    }
    .alert-med {
        background: #fffbeb; border: 1px solid #fde68a; color: #92400e;
        border-radius: 10px; padding: 12px 16px; font-size: 13.5px; margin-top: 14px;
    }
    .alert-low {
        background: #ecfdf5; border: 1px solid #a7f3d0; color: #065f46;
        border-radius: 10px; padding: 12px 16px; font-size: 13.5px; margin-top: 14px;
    }
    .risk-badge {
        font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 999px;
        display: inline-block;
    }
    .risk-high { background: #fee2e2; color: #dc2626; }
    .risk-med { background: #fef3c7; color: #d97706; }
    .risk-low { background: #dcfce7; color: #16a34a; }
    div.stButton > button {
        border-radius: 10px; font-weight: 600; border: 1px solid #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)


DATA_PATH = "inventory_management.csv"
DATA_PATHS = [DATA_PATH, "data/inventory_management.csv", "inventory_management.zip"]
MODEL_PATH = "models/xgboost_clean.pkl"


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, f"Model dosyası yok: {MODEL_PATH}"
    try:
        return joblib.load(MODEL_PATH), None
    except Exception as e:
        return None, f"Model yüklenemedi: {e}"


def model_features(model):
    names = getattr(model, "feature_names_in_", None)
    if names is None and hasattr(model, "get_booster"):
        names = model.get_booster().feature_names
    return [str(n) for n in names] if names is not None else []


@st.cache_data(show_spinner="CSV okunuyor...")
def load_data(source):
    if isinstance(source, str):
        with open(source, "rb") as f:
            raw = f.read()
    else:
        raw = source.getvalue()
    if raw.startswith(b"version https://git-lfs"):
        raise ValueError("CSV bir Git LFS işaretçisi; gerçek veri indirilmemiş (git lfs pull).")

    # zip / gzip / Excel dosyası .csv adıyla kaydedilmiş olabilir
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    df = None
    if raw[:2] == b"PK":
        archive = zipfile.ZipFile(io.BytesIO(raw))
        inner = next((n for n in archive.namelist() if n.lower().endswith(".csv")), None)
        if inner:
            raw = archive.read(inner)
        else:
            df = pd.read_excel(io.BytesIO(raw))

    if df is None:
        encoding = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            text = raw.decode("cp1254", errors="replace")
        lines = text.splitlines()
        header = lines[0] if lines else ""
        sep = max([",", ";", "\t", "|"], key=header.count)
        if header.count(sep) == 0 or len(lines) < 2:
            raise ValueError(f"Dosya bir tablo değil. Boyut: {len(raw):,} bayt, "
                             f"{len(lines)} satır. İlk 200 karakter: {text[:200]!r}")
        df = pd.read_csv(io.StringIO(text), sep=sep, low_memory=False)

    missing = [c for c in ("Store_ID", "Product_ID", "Opening_Inventory_Units") if c not in df.columns]
    date_col = next((c for c in df.columns if c.lower() in ("date", "record_date", "transaction_date")), None)
    if date_col is None:
        missing.append("Date")
    if missing:
        raise ValueError(f"Eksik sütunlar: {missing}. Dosyadaki sütunlar: {list(df.columns)}")

    df["_date"] = pd.to_datetime(df[date_col], format="mixed", errors="coerce")
    df = df.dropna(subset=["_date"])
    return df.sort_values(["Store_ID", "Product_ID", "_date"], kind="stable").reset_index(drop=True)


@st.cache_data(show_spinner="Özellikler hazırlanıyor...")
def build_features(df, features):
    """Not defterindeki (Cell 3 ve 6B) özellik mühendisliğinin aynısı."""
    out = df.copy()
    keys = ["Store_ID", "Product_ID"]
    lags = [
        ("sales_lag_1", "Actual_Sales_Units", 1),
        ("sales_lag_7", "Actual_Sales_Units", 7),
        ("stock_lag_1", "Closing_Inventory_Units", 1),
        ("stockout_lag_1", "Out_Of_Stock_Flag", 1),
    ]
    for name, src, n in lags:
        if src in out.columns:
            out[name] = out.groupby(keys)[src].shift(n)
    if "Actual_Sales_Units" in out.columns:
        sales = out.groupby(keys)["Actual_Sales_Units"]
        out["sales_roll_mean_7"] = sales.transform(lambda x: x.shift(1).rolling(7).mean())
        out["sales_roll_std_7"] = sales.transform(lambda x: x.shift(1).rolling(7).std())
    out["day_of_week"] = out["_date"].dt.dayofweek
    out["is_weekend"] = out["day_of_week"].isin([5, 6]).astype(int)
    out["month"] = out["_date"].dt.month

    missing = [f for f in features if f not in out.columns]
    if missing:
        return None, missing
    X = out[features].copy()
    for col in X.select_dtypes(include=["object", "category", "bool", "string"]).columns:
        X[col] = X[col].astype(str).where(X[col].notna())
    return X, []


def predict(model, X):
    return model.predict_proba(X)[:, 1]


def risk_level(p):
    if p >= 70:
        return "YÜKSEK RİSK", "#ef4444"
    if p >= 35:
        return "ORTA RİSK", "#f59e0b"
    return "DÜŞÜK RİSK", "#10b981"


st.title("📦 Stokta Tükenme Riski Tahmin Paneli")

with st.sidebar:
    st.header("Veri")
    uploaded = st.file_uploader("inventory_management.csv", type=["csv"])

source = uploaded if uploaded is not None else next((p for p in DATA_PATHS if os.path.exists(p) and os.path.getsize(p) > 100), None)
if source is None:
    st.error(f"Gerçek veri bulunamadı. `{DATA_PATH}` ekleyin veya soldan CSV yükleyin. Örnek veri gösterilmez.")
    st.stop()
try:
    df = load_data(source)
except Exception as e:
    st.error(f"CSV yüklenemedi: {e}")
    st.stop()

model, model_err = load_model()
X = None
if model is None:
    st.error(model_err)
else:
    features = model_features(model)
    if not features:
        st.error("Modelde özellik adları yok; eğitimde DataFrame ile fit edilmeli.")
    else:
        X, missing = build_features(df, features)
        if missing:
            st.error(f"Tahmin yapılamıyor, CSV'de bu özellikler için sütun eksik: {missing}")

can_predict = X is not None
if can_predict:
    try:
        predict(model, X.dropna().tail(1))
    except Exception as e:
        st.error(f"Model bu verilerle tahmin üretemedi: {e}")
        can_predict = False

st.caption(f"{len(df):,} gerçek kayıt · {df['_date'].min():%d.%m.%Y} – {df['_date'].max():%d.%m.%Y}")
if df.duplicated(["Store_ID", "Product_ID", "_date"]).any():
    st.warning("Aynı mağaza, ürün ve tarih için birden fazla satır var (parti bazlı olabilir). "
               "Gecikme özellikleri ve grafikler eğitimdekinden farklı olabilir.")
name_col = "Product_Name" if "Product_Name" in df.columns else "Product_ID"
tab1, tab2 = st.tabs(["1. Ürün Risk Durumu", "2. Model Eğitim Sonuçları"])

with tab1:
    last = df["_date"].max()
    latest = df[df["_date"] == last]
    table = pd.DataFrame({
        "Mağaza": latest["Store_ID"],
        "Ürün": latest[name_col],
        "Stok (adet)": latest["Opening_Inventory_Units"],
    })
    table["Risk (%)"] = np.nan
    table["Durum"] = "Hesaplanamadı"
    if can_predict:
        usable = X.loc[latest.index].dropna()
        if len(usable):
            risk = predict(model, usable) * 100
            table.loc[usable.index, "Risk (%)"] = risk.round(1)
            table.loc[usable.index, "Durum"] = [risk_level(p)[0] for p in risk]

    st.subheader(f"{last:%d.%m.%Y} tarihli ürün durumu")
    store = st.selectbox("Mağaza", ["Tümü"] + sorted(table["Mağaza"].astype(str).unique()))
    if store != "Tümü":
        table = table[table["Mağaza"].astype(str) == store]

    counts = table["Durum"].value_counts()
    k = st.columns(3)
    k[0].metric("🔴 Yüksek risk", int(counts.get("YÜKSEK RİSK", 0)))
    k[1].metric("🟠 Orta risk", int(counts.get("ORTA RİSK", 0)))
    k[2].metric("🟢 Düşük risk", int(counts.get("DÜŞÜK RİSK", 0)))

    icons = {"YÜKSEK RİSK": "🔴 ", "ORTA RİSK": "🟠 ", "DÜŞÜK RİSK": "🟢 "}
    table = table.sort_values("Risk (%)", ascending=False)
    table["Durum"] = table["Durum"].map(lambda d: icons.get(d, "⚪ ") + d)
    st.dataframe(table, use_container_width=True, hide_index=True)
    if (table["Risk (%)"].isna()).any():
        st.caption("⚪ Hesaplanamadı: geçmiş veya son kullanma tarihi bilgisi eksik ürünler.")

with tab2:
    results = [
        ("Stokta tükenme tahmini: model karşılaştırması", "outputs/07_clean_model_comparison.csv"),
        ("En önemli özellikler", "outputs/08_clean_feature_importance.png"),
        ("Satış tahmini: model karşılaştırması", "outputs/09_regression_comparison.csv"),
        ("Gerçek ve tahmin edilen satış", "outputs/10_actual_vs_predicted_sales.png"),
    ]
    for title, path in results:
        if os.path.exists(path):
            st.subheader(title)
            if path.endswith(".csv"):
                st.dataframe(pd.read_csv(path), use_container_width=True, hide_index=True)
            else:
                st.image(path)
