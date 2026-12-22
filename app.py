import io
import os
import re
import gzip
import zipfile
import glob
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib

st.set_page_config(page_title="Stokta Tükenme Riski Tahmin Paneli", page_icon="📦", layout="wide")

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


DATA_PATH = "data/inventory_management.csv"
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

    df["_date"] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=["_date"])
    return df.sort_values(["Store_ID", "Product_ID", "_date"], kind="stable").reset_index(drop=True)


# Model özellik adındaki kısaltma -> CSV sütunu (VARSAYIM: eğitim kodunuzla karşılaştırın)
ALIASES = {
    "stock": ["Opening_Inventory_Units"],
    "inventory": ["Opening_Inventory_Units"],
    "demand": ["Effective_Demand_Units"],
    "sales": ["Units_Sold", "Sales_Units"],
}


def source_column(df, base):
    if base in df.columns:
        return base
    return next((c for c in ALIASES.get(base.lower(), []) if c in df.columns), None)


@st.cache_data(show_spinner="Özellikler hazırlanıyor...")
def build_features(df, features):
    """Model sütunlarını gerçek veriden üretir. Üretilemeyen sütun 0 ile DOLDURULMAZ."""
    keys = [df["Store_ID"], df["Product_ID"]]
    date_parts = {
        "month": df["_date"].dt.month,
        "day": df["_date"].dt.day,
        "dayofweek": df["_date"].dt.dayofweek,
        "day_of_week": df["_date"].dt.dayofweek,
        "year": df["_date"].dt.year,
        "quarter": df["_date"].dt.quarter,
        "is_weekend": (df["_date"].dt.dayofweek >= 5).astype(int),
    }
    cols, unresolved, assumed = {}, [], []
    for name in features:
        lag = re.fullmatch(r"(.+?)_lag_?(\d+)", name, re.I)
        roll = re.fullmatch(r"(.+?)_(?:rolling|roll|ma)(?:_mean)?_?(\d+)(?:d|_mean)?", name, re.I)
        if name in df.columns:
            cols[name] = df[name]
            continue
        if name.lower() in date_parts:
            cols[name] = date_parts[name.lower()]
            continue
        match = lag or roll
        src = source_column(df, match.group(1)) if match else None
        if src:
            n = int(match.group(2))
            grouped = df.groupby(keys)[src]
            if lag:
                cols[name] = grouped.shift(n)
                assumed.append(f"{name} = {src}, {n} kayıt önce")
            else:
                cols[name] = grouped.transform(lambda s: s.shift(1).rolling(n, min_periods=1).mean())
                assumed.append(f"{name} = önceki {n} kaydın {src} ortalaması")
            continue
        # one-hot sütunları, örn. Product_ID_PROD_057
        base = next((c for c in sorted(df.columns, key=len, reverse=True) if name.startswith(c + "_")), None)
        if base and df[base].dtype.kind not in "if":
            cols[name] = (df[base].astype(str) == name[len(base) + 1:]).astype(int)
            continue
        unresolved.append(name)
    return pd.DataFrame(cols, index=df.index), unresolved, assumed


def predict(model, X):
    return model.predict_proba(X)[:, 1]


def risk_level(p):
    if p >= 70:
        return "YÜKSEK RİSK", "#ef4444"
    if p >= 35:
        return "ORTA RİSK", "#f59e0b"
    return "DÜŞÜK RİSK", "#10b981"


def number(row, col):
    v = pd.to_numeric(row.get(col), errors="coerce")
    return None if pd.isna(v) else float(v)

def gauge_svg(prob, color, level):
    r = 52
    circ = 2 * np.pi * r
    arc = circ * 0.72
    offset = arc * (1 - prob / 100.0)
    badge_bg = "#fee2e2" if prob >= 70 else ("#fef3c7" if prob >= 35 else "#dcfce7")
    return f"""
    <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;">
      <svg width="150" height="125" viewBox="0 0 140 120">
        <circle cx="70" cy="70" r="{r}" fill="none" stroke="#e2e8f0" stroke-width="13"
                stroke-linecap="round" stroke-dasharray="{arc:.1f} {circ:.1f}"
                transform="rotate(140 70 70)" />
        <circle cx="70" cy="70" r="{r}" fill="none" stroke="{color}" stroke-width="13"
                stroke-linecap="round" stroke-dasharray="{arc - offset:.1f} {circ:.1f}"
                transform="rotate(140 70 70)" />
        <text x="70" y="68" text-anchor="middle" font-size="28" font-weight="800" fill="#0f172a">{prob}%</text>
        <text x="70" y="86" text-anchor="middle" font-size="8.5" font-weight="700" fill="#64748b">TÜKENME RİSKİ</text>
      </svg>
      <div style="background:{badge_bg};color:{color};font-size:11px;font-weight:700;padding:4px 12px;border-radius:999px;margin-top:-6px;">
        ● {level}
      </div>
    </div>
    """


st.title("📦 Stokta Tükenme Riski Tahmin Paneli")

with st.sidebar:
    st.header("Veri")
    uploaded = st.file_uploader("inventory_management.csv", type=["csv"])

source = uploaded if uploaded is not None else (DATA_PATH if os.path.exists(DATA_PATH) else None)
if source is None:
    st.error(f"Gerçek veri bulunamadı. `{DATA_PATH}` ekleyin veya soldan CSV yükleyin. Örnek veri gösterilmez.")
    st.stop()
try:
    df = load_data(source)
except Exception as e:
    st.error(f"CSV yüklenemedi: {e}")
    st.stop()

model, model_err = load_model()
X, unresolved, assumed = None, [], []
if model is None:
    st.error(model_err)
else:
    features = model_features(model)
    if not features:
        st.error("Modelde özellik adları yok; eğitimde DataFrame ile fit edilmeli.")
    else:
        X, unresolved, assumed = build_features(df, features)
        if unresolved:
            st.error("Tahmin yapılmıyor: modelin şu sütunları CSV'den üretilemedi (eğitim kodundaki "
                     f"özellik mühendisliği gerekli): {unresolved}")
            X = None

can_predict = X is not None
if can_predict:
    try:
        predict(model, X.tail(1))
    except Exception as e:
        st.error(f"Model bu verilerle tahmin üretemedi: {e}")
        can_predict = False

st.caption(f"{len(df):,} gerçek kayıt · {df['_date'].min():%d.%m.%Y} – {df['_date'].max():%d.%m.%Y}")
if df.duplicated(["Store_ID", "Product_ID", "_date"]).any():
    st.warning("Aynı mağaza, ürün ve tarih için birden fazla satır var (parti bazlı olabilir). "
               "Gecikme özellikleri ve grafikler eğitimdekinden farklı olabilir.")
if assumed:
    with st.expander("Varsayımla hesaplanan özellikler: eğitim kodunuzla karşılaştırın"):
        st.write(assumed)

target = next((c for c in df.columns if "stockout" in c.lower() and set(df[c].dropna().unique()) <= {0, 1}), None)
name_col = "Product_Name" if "Product_Name" in df.columns else "Product_ID"
demand_col = next((c for c in ("Effective_Demand_Units", "Baseline_Demand_Units") if c in df.columns), None)

tab1, tab2, tab3 = st.tabs(["1. Ürün Risk Tahmini", "2. Tüm Ürünler", "3. Model Sonuçları"])

with tab1:
    c1, c2, c3 = st.columns(3)
    store = c1.selectbox("Mağaza", sorted(df["Store_ID"].astype(str).unique()))
    in_store = df[df["Store_ID"].astype(str) == store]
    labels = in_store.drop_duplicates("Product_ID", keep="last").set_index("Product_ID")[name_col].to_dict()
    pid = c2.selectbox("Ürün", list(labels), format_func=lambda p: f"{labels[p]} ({p})")
    history = in_store[in_store["Product_ID"] == pid]
    dates = list(history["_date"].dt.date.unique())
    day = c3.selectbox("Tarih", dates[::-1])
    history = history[history["_date"].dt.date <= day]
    idx = history.index[-1]
    row = df.loc[idx]

    stock = number(row, "Opening_Inventory_Units")
    # seçilen günden ÖNCEKİ 7 kaydın ortalaması (gün sonu bilgisi kullanılmaz)
    avg = history[demand_col].iloc[:-1].tail(7).mean() if demand_col else np.nan
    lead = number(row, "Lead_Time_Days")
    rop = number(row, "Reorder_Point")

    left, right = st.columns([2, 7])
    with left:
        if can_predict:
            p = int(round(float(predict(model, X.loc[[idx]])[0]) * 100))
            level, color = risk_level(p)
            st.html(gauge_svg(p, color, level))
        else:
            st.info("Model tahmini yok")
    with right:
        st.subheader(f"{labels[pid]} · {day:%d.%m.%Y}")
        k = st.columns(4)
        k[0].metric("Açılış stoku", "—" if stock is None else f"{stock:,.0f}")
        k[1].metric("Ort. günlük talep (önceki 7 kayıt)", "—" if pd.isna(avg) else f"{avg:,.1f}")
        k[2].metric("Stok kaç gün yeter", "—" if stock is None or not avg > 0 else f"{stock / avg:,.1f}")
        order = None
        if None not in (stock, lead, rop) and not pd.isna(avg):
            order = max(0, round(rop + avg * lead - stock))
        k[3].metric("Önerilen sipariş (kural)", "—" if order is None else f"{order:,}",
                    help="ROP + ortalama talep × tedarik süresi − açılış stoku. Model çıktısı değildir.")
        if target and not pd.isna(row[target]):
            st.write(f"**Verideki gerçek sonuç ({target}):** {'Tükendi' if row[target] == 1 else 'Tükenmedi'}")

    recent = history.tail(60)
    fig = go.Figure()
    for col, label in [("Opening_Inventory_Units", "Açılış stoku"), (demand_col, "Talep"), ("Reorder_Point", "ROP")]:
        if col and col in recent.columns:
            fig.add_trace(go.Scatter(x=recent["_date"], y=recent[col], name=label, mode="lines"))
    fig.update_layout(title="Gerçek geçmiş (son 60 kayıt)", height=360, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)

    if can_predict:
        with st.expander("Senaryo dene (varsayımsal değerler)"):
            editable = [c for c in ("Opening_Inventory_Units", "Effective_Demand_Units",
                                    "Baseline_Demand_Units", "Received_Inventory_Units") if c in X.columns]
            scenario = X.loc[[idx]].copy()
            for col in editable:
                base = number(row, col) or 0.0
                scenario[col] = st.number_input(col, min_value=0.0, value=base, key=f"{store}_{pid}_{day}_{col}")
            st.metric("Senaryo riski", f"%{predict(model, scenario)[0] * 100:.0f}")

with tab2:
    latest = df[df["_date"] == df["_date"].max()]
    st.subheader(f"Son tarih: {df['_date'].max():%d.%m.%Y}")
    table = latest[list(dict.fromkeys(["Store_ID", "Product_ID", name_col, "Opening_Inventory_Units"]))].copy()
    if can_predict:
        table["Risk (%)"] = (predict(model, X.loc[latest.index]) * 100).round(1)
        table = table.sort_values("Risk (%)", ascending=False)
    st.dataframe(table, use_container_width=True, hide_index=True)

with tab3:
    files = sorted(glob.glob("outputs/*.csv") + glob.glob("outputs/*.png"))
    if not files:
        st.info("outputs/ klasöründe dosya bulunamadı.")
    for path in files:
        st.subheader(os.path.basename(path))
        if path.endswith(".csv"):
            st.dataframe(pd.read_csv(path), use_container_width=True, hide_index=True)
        else:
            st.image(path)
