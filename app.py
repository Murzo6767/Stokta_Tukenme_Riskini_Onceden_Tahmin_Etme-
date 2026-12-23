import io
import os
import re
import gzip
import zipfile
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

st.set_page_config(page_title="Stokta Tükenme Riski Tahmin Paneli", page_icon="📦", layout="wide", initial_sidebar_state="collapsed")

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


@st.cache_resource(show_spinner="CSV okunuyor...", max_entries=1)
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


@st.cache_resource(show_spinner="Özellikler hazırlanıyor...", max_entries=1)
def build_features(_df, features, data_id):
    # Not defterindeki (Cell 3 ve 6B) özellik mühendisliğinin aynısı
    df = _df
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


def scorable(X):
    # Son kullanma tarihi boş olabilir (XGBoost boş değeri kabul eder); diğer alanlar dolu olmalı
    return X.drop(columns=["Days_To_Expiry", "Standard_Shelf_Life_Days"], errors="ignore").notna().all(axis=1)


@st.cache_resource(show_spinner="Kontrol ediliyor...", max_entries=1)
def check_non_expiry(_model, _X, _flag, data_id):
    """Son kullanma tarihi olmayan kayıtlarda tahmin ile gerçek sonucu karşılaştırır."""
    rows = _X[_X["Days_To_Expiry"].isna() & scorable(_X)]
    if rows.empty:
        return None
    predicted = predict(_model, rows) >= 0.5
    actual = _flag.loc[rows.index] == 1
    caught = predicted[actual.to_numpy()].mean() if actual.any() else None
    return len(rows), float((predicted == actual.to_numpy()).mean()), caught


LEVELS_EN = {"YÜKSEK RİSK": "HIGH RISK", "ORTA RİSK": "MEDIUM RISK", "DÜŞÜK RİSK": "LOW RISK"}


def risk_level(p):
    if p >= 70:
        return "YÜKSEK RİSK", "#ef4444"
    if p >= 35:
        return "ORTA RİSK", "#f59e0b"
    return "DÜŞÜK RİSK", "#10b981"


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

_, lang_col = st.columns([8, 2])
english = lang_col.radio("Dil / Language", ["Türkçe", "English"], horizontal=True,
                         key="lang", label_visibility="collapsed") == "English"


def T(tr, en):
    return en if english else tr


st.markdown(f"""
<div class="top-header">
  <div class="brand-wrap">
    <div class="brand-icon">📦</div>
    <div>
      <p class="brand-title">{T("Stokta Tükenme Riski Tahmin Paneli", "Stockout Risk Prediction Dashboard")}</p>
      <p class="brand-sub">{T("XGBoost ile aynı gün stokta tükenme tespiti", "Same-day stockout detection with XGBoost")}</p>
    </div>
  </div>
  <div class="badge-row">
    <span class="pill">● {T("Veri Seti: <strong>100 Bin Satır</strong>", "Dataset: <strong>100K Rows</strong>")}</span>
    <span class="pill pill-blue">● {T("En İyi Model", "Best Model")}: <strong>XGBoost F1 0.9859</strong></span>
    <span class="pill pill-green">● ROC-AUC: <strong>1.0000</strong></span>
  </div>
</div>
""", unsafe_allow_html=True)

source = next((p for p in DATA_PATHS if os.path.exists(p) and os.path.getsize(p) > 100), None)
if source is None:
    st.error(f"Gerçek veri bulunamadı. `{DATA_PATH}` ekleyin / Data file not found.")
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
        X, missing = build_features(df, features, getattr(source, "file_id", str(source)))
        if missing:
            st.error(f"Tahmin yapılamıyor, CSV'de bu özellikler için sütun eksik: {missing}")

can_predict = X is not None
if can_predict:
    try:
        predict(model, X.dropna().tail(1))
    except Exception as e:
        st.error(f"Model bu verilerle tahmin üretemedi: {e}")
        can_predict = False

st.caption(f"{len(df):,} {T('gerçek kayıt', 'real records')} · {df['_date'].min():%d.%m.%Y} – {df['_date'].max():%d.%m.%Y}")
if df.duplicated(["Store_ID", "Product_ID", "_date"]).any():
    st.warning("Aynı mağaza, ürün ve tarih için birden fazla satır var (parti bazlı olabilir). "
               "Gecikme özellikleri ve grafikler eğitimdekinden farklı olabilir.")
name_col = "Product_Name" if "Product_Name" in df.columns else "Product_ID"
tab1, tab2, tab3, tab4 = st.tabs([
    T("1. Ürün Risk Tahmini", "1. Product Risk"),
    T("2. Model Karşılaştırması", "2. Model Comparison"),
    T("3. Veri Seti ve Sızıntı", "3. Data and Leakage"),
    T("4. Sistem Genel Bakış", "4. System Overview"),
])

with tab1:
    last = df["_date"].max()
    latest = df[df["_date"] == last]
    risks = pd.Series(np.nan, index=latest.index)
    if can_predict:
        usable = X.loc[latest.index][scorable(X.loc[latest.index])]
        if len(usable):
            risks.loc[usable.index] = predict(model, usable) * 100

    left, right = st.columns([3, 8], gap="large")
    with left:
        store = st.selectbox(T("Mağaza", "Store"), sorted(latest["Store_ID"].astype(str).unique()), key="store")
        search = st.text_input(T("Ürün ara", "Search product"), placeholder=T("Ürün adı...", "Product name..."), key="search")
        items = latest[latest["Store_ID"].astype(str) == store]
        items = items[items[name_col].astype(str).str.contains(search, case=False, regex=False)]
        if items.empty:
            st.info(T("Eşleşen ürün bulunamadı.", "No matching product."))
        ids = list(items["Product_ID"])
        if ids and st.session_state.get("pid") not in ids:
            st.session_state["pid"] = ids[0]
        with st.container(height=520):
            for i, item in items.sort_values(name_col, key=lambda s: s.str.lower()).iterrows():
                p = risks[i]
                icon = "⚪" if pd.isna(p) else {"YÜKSEK RİSK": "🔴", "ORTA RİSK": "🟠", "DÜŞÜK RİSK": "🟢"}[risk_level(p)[0]]
                st.button(
                    f"{icon} {item[name_col]}",
                    key=f"item_{store}_{item['Product_ID']}",
                    use_container_width=True,
                    type="primary" if st.session_state.get("pid") == item["Product_ID"] else "secondary",
                    on_click=st.session_state.__setitem__,
                    args=("pid", item["Product_ID"]),
                )

    with right:
        chosen = items[items["Product_ID"] == st.session_state.get("pid")]
        if len(chosen):
            i = chosen.index[0]
            item = chosen.iloc[0]
            key = f"{store}_{item['Product_ID']}"

            def value(col, default=0):
                v = pd.to_numeric(item.get(col), errors="coerce")
                return default if pd.isna(v) else int(round(float(v)))

            has_expiry = not pd.isna(item.get("Days_To_Expiry"))
            card = st.container(border=True)
            controls, chart = st.columns([4, 6], gap="medium")

            with controls:
                with st.container(border=True):
                    st.markdown(T("**Envanter Ayarları**", "**Inventory Settings**"))
                    st.caption(T("Başlangıç değerleri verinizden gelir. Değiştirerek senaryo deneyebilirsiniz.", "Starting values come from your data. Change them to try a scenario."))

                    def slider(label, col, low=0, high=100):
                        start = max(value(col), low)
                        return st.slider(label, low, max(high, start), start, key=f"{col}_{key}")

                    stock = slider(T("Mevcut stok (adet)", "Current stock (units)"), "Opening_Inventory_Units", 0, 250)
                    demand = slider(T("Günlük talep (adet)", "Daily demand (units)"), "Effective_Demand_Units", 0, 100)
                    lead = slider(T("Tedarik süresi (gün)", "Delivery lead time (days)"), "Delivery_Lead_Time_Days", 1, 14)
                    expiry = slider(T("Son kullanma süresine kalan (gün)", "Days to expiry"), "Days_To_Expiry", 0, 365) if has_expiry else None
                    promo = st.toggle(T("Aktif kampanya", "Active promotion"), value=bool(value("Promotion_Active")), key=f"promo_{key}")

            days_left = stock / demand if demand > 0 else None
            reorder_point = demand * lead
            order = max(0, demand * (lead + 7) - stock)

            p = risks[i]
            if not pd.isna(p):
                row = X.loc[[i]].copy()
                changes = {"Opening_Inventory_Units": stock, "Effective_Demand_Units": demand,
                           "Delivery_Lead_Time_Days": lead, "Promotion_Active": int(promo)}
                if has_expiry:
                    changes["Days_To_Expiry"] = expiry
                for col, new in changes.items():
                    if col in row.columns:
                        row[col] = new
                p = predict(model, row)[0] * 100

            with card:
                st.subheader(str(item[name_col]))
                st.caption(f"{store} · {item.get('Category', '')} · {last:%d.%m.%Y}")
                gauge, info = st.columns([2, 7])
                with gauge:
                    if pd.isna(p):
                        st.info(T("Risk hesaplanamadı (geçmiş veri eksik).", "Risk could not be calculated (missing history)."))
                    else:
                        level, color = risk_level(p)
                        st.markdown(gauge_svg(int(round(p)), color, T(level, LEVELS_EN[level])).replace("TÜKENME RİSKİ", T("TÜKENME RİSKİ", "STOCKOUT RISK")), unsafe_allow_html=True)
                with info:
                    k = st.columns(3)
                    k[0].metric(T("Tükenmeye kalan süre", "Time until stockout"), "—" if days_left is None else f"{days_left:.1f} {T('gün', 'days')}")
                    k[1].metric(T("Önerilen sipariş", "Suggested order"), f"{order:,} {T('adet', 'units')}",
                                help=T("Kural: talep × (tedarik süresi + 7 gün) − stok. Model çıktısı değildir.", "Rule: demand × (lead time + 7 days) − stock. Not a model output."))
                    k[2].metric(T("Son kullanma süresi", "Expiry"), f"{expiry} {T('gün', 'days')}" if has_expiry else T("Yok", "None"))
                    if not pd.isna(p):
                        if level == "YÜKSEK RİSK":
                            st.error(T("Bu ürün tükenme riski altında.", "This product is at risk of running out."))
                        elif level == "ORTA RİSK":
                            st.warning(T("Bu ürün takip edilmeli.", "This product should be monitored."))
                        else:
                            st.success(T("Bu ürün için tükenme riski düşük.", "Stockout risk for this product is low."))
                if not pd.isna(p) and not has_expiry:
                    note = T("Son kullanma tarihi olmayan ürün: model bu tür ürünlerle eğitilmedi, sonuç daha az güvenilirdir.", "Product without expiry date: the model was not trained on this type, so the result is less reliable.")
                    check = None
                    if "Out_Of_Stock_Flag" in df.columns:
                        check = check_non_expiry(model, X, df["Out_Of_Stock_Flag"], getattr(source, "file_id", str(source)))
                    if check:
                        note += T(f" Geçmiş {check[0]:,} kayıtta doğruluk %{check[1] * 100:.1f}", f" Accuracy on {check[0]:,} past records: {check[1] * 100:.1f}%")
                        if check[2] is not None:
                            note += T(f", gerçek tükenmelerin %{check[2] * 100:.1f}'i yakalandı", f", {check[2] * 100:.1f}% of real stockouts caught")
                        note += "."
                    st.caption(note)

            with chart:
                with st.container(border=True):
                    st.markdown(T("**7 Günlük Tahmini Stok Seviyesi**", "**7-Day Projected Stock Level**"))
                    st.caption(T("Talep sabit kalır ve yeni teslimat gelmezse. Model çıktısı değil, basit hesaptır.", "Assumes constant demand and no new delivery. A simple calculation, not a model output."))
                    days = [T("Bugün", "Today")] + [T(f"{d}. Gün", f"Day {d}") for d in range(1, 8)]
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=days, y=[max(0, stock - demand * d) for d in range(8)],
                                             name=T("Tahmini stok", "Projected stock"), mode="lines+markers", fill="tozeroy"))
                    fig.add_trace(go.Scatter(x=days, y=[reorder_point] * 8, mode="lines",
                                             name=T("Yeniden sipariş noktası (talep × tedarik)", "Reorder point (demand × lead time)"),
                                             line=dict(dash="dash", color="#f59e0b")))
                    fig.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10),
                                      legend=dict(orientation="h", y=1.1))
                    st.plotly_chart(fig, use_container_width=True)

FEATURE_BEFORE = pd.DataFrame([
    {"Özellik": "Active_Batch_Count", "Önem": 0.630, "Tür": "Veri Sızıntısı"},
    {"Özellik": "Applied_Discount_Percent", "Önem": 0.036, "Tür": "Geçerli"},
    {"Özellik": "Effective_Demand_Units", "Önem": 0.018, "Tür": "Geçerli"},
    {"Özellik": "Opening_Inventory_Units", "Önem": 0.014, "Tür": "Geçerli"},
    {"Özellik": "Batch_ID", "Önem": 0.008, "Tür": "Veri Sızıntısı"},
    {"Özellik": "Record_ID", "Önem": 0.007, "Tür": "Veri Sızıntısı"},
    {"Özellik": "Baseline_Demand_Units", "Önem": 0.005, "Tür": "Geçerli"},
])

FEATURE_AFTER = pd.DataFrame([
    {"Özellik": "Opening_Inventory_Units", "Önem": 0.490},
    {"Özellik": "Effective_Demand_Units", "Önem": 0.260},
    {"Özellik": "Baseline_Demand_Units", "Önem": 0.130},
    {"Özellik": "stock_lag_1", "Önem": 0.025},
    {"Özellik": "Received_Inventory_Units", "Önem": 0.008},
    {"Özellik": "Product_ID (PROD_057)", "Önem": 0.007},
    {"Özellik": "Expiring_Today_Units", "Önem": 0.006},
    {"Özellik": "Store_ID (STORE_03)", "Önem": 0.005},
    {"Özellik": "Days_To_Expiry", "Önem": 0.004},
])

# ===================== SEKME 2: MODEL KARŞILAŞTIRMASI =====================
with tab2:
    names = {
        "XGBoost": "XGBoost", "Logistic Regression": "Lojistik Regresyon",
        "Decision Tree": "Karar Ağacı", "Random Forest": "Rastgele Orman",
    }
    metric_names = {
        "Accuracy": T("Doğruluk (Accuracy)", "Accuracy"), "Precision": T("Kesinlik (Precision)", "Precision"),
        "Recall": T("Duyarlılık (Recall)", "Recall"), "F1-Score": T("F1-Skoru", "F1-Score"),
        "ROC-AUC": "ROC-AUC", "Train_Time_Sec": T("Süre (sn)", "Time (s)"), "R2_Score": "R²",
    }

    with st.container(border=True):
        st.subheader(T("Sınıflandırma Modelleri (Veri Sızıntısından Arındırılmış)", "Classification Models (Leakage Columns Removed)"))
        path = "outputs/07_clean_model_comparison.csv"
        if os.path.exists(path):
            results = pd.read_csv(path)
            if not english:
                for en, tr in names.items():
                    results["Model"] = results["Model"].str.replace(en, tr, regex=False)
                results["Model"] = results["Model"].str.replace("(Clean)", "(Temiz)", regex=False)
            results = results.rename(columns=metric_names)
            st.dataframe(results, use_container_width=True, hide_index=True)
            metric, score = T("Metrik", "Metric"), T("Skor", "Score")
            melted = results.melt(
                id_vars="Model",
                value_vars=[metric_names[m] for m in ("Precision", "Recall", "F1-Score", "ROC-AUC")],
                var_name=metric, value_name=score,
            )
            fig = px.bar(melted, x="Model", y=score, color=metric, barmode="group", range_y=[0.7, 1.01],
                         color_discrete_sequence=["#0284c7", "#f59e0b", "#10b981", "#6366f1"])
            fig.update_layout(height=320)
            st.plotly_chart(fig, use_container_width=True)

    with st.container(border=True):
        st.subheader(T("Talep Tahmini Modelleri (Regresyon)", "Demand Forecasting Models (Regression)"))
        path = "outputs/09_regression_comparison.csv"
        if os.path.exists(path):
            st.dataframe(pd.read_csv(path).rename(columns=metric_names), use_container_width=True, hide_index=True)

# ===================== SEKME 3: VERİ SETİ VE SIZINTI =====================
with tab3:
    st.warning(T(
        "**Sızıntı Temizliği:** `Active_Batch_Count` (~%63 önem), `Record_ID`, `Batch_ID` ve `Product_Name` "
        "sütunları çıkarıldı. Temiz model ağırlıklı olarak `Opening_Inventory_Units`, `Effective_Demand_Units`, "
        "`Baseline_Demand_Units` ve `stock_lag_1` özelliklerini kullanıyor.",
        "**Leakage Cleanup:** the columns `Active_Batch_Count` (~63% importance), `Record_ID`, `Batch_ID` and "
        "`Product_Name` were removed. The clean model mainly uses `Opening_Inventory_Units`, "
        "`Effective_Demand_Units`, `Baseline_Demand_Units` and `stock_lag_1`.",
    ))
    labels = {"Özellik": T("Özellik", "Feature"), "Önem": T("Önem", "Importance"), "Tür": T("Tür", "Type")}
    kinds = {"Veri Sızıntısı": T("Veri Sızıntısı", "Data Leakage"), "Geçerli": T("Geçerli", "Valid")}
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader(T("Sızıntı Temizliği Öncesi", "Before Leakage Cleanup"))
            before = FEATURE_BEFORE.assign(Tür=FEATURE_BEFORE["Tür"].map(kinds))
            fb = px.bar(before.sort_values("Önem"), x="Önem", y="Özellik", orientation="h", color="Tür", labels=labels,
                        color_discrete_map={kinds["Veri Sızıntısı"]: "#ef4444", kinds["Geçerli"]: "#64748b"})
            fb.update_layout(height=320)
            st.plotly_chart(fb, use_container_width=True)
    with c2:
        with st.container(border=True):
            st.subheader(T("Sızıntı Temizliği Sonrası (Temiz)", "After Leakage Cleanup (Clean)"))
            fa = px.bar(FEATURE_AFTER.sort_values("Önem"), x="Önem", y="Özellik", orientation="h", labels=labels,
                        color_discrete_sequence=["#10b981"])
            fa.update_layout(height=320)
            st.plotly_chart(fa, use_container_width=True)

# ===================== SEKME 4: SİSTEM GENEL BAKIŞ =====================
with tab4:
    with st.container(border=True):
        st.subheader(T("Uçtan Uca Makine Öğrenmesi Akış Mimarisi", "End-to-End Machine Learning Pipeline"))
        steps = [
            (T("1. Veri Kaynağı", "1. Data Source"),
             T("100.000 satırlık sentetik Süpermarket Envanter ve Talep CSV veri seti",
               "Synthetic supermarket inventory and demand CSV with 100,000 rows")),
            (T("2. Temizlik ve Sızıntı", "2. Cleaning and Leakage"),
             T("Active_Batch_Count, Record_ID, Batch_ID ve Product_Name çıkarıldı",
               "Removed Active_Batch_Count, Record_ID, Batch_ID and Product_Name")),
            (T("3. Özellik Mühendisliği", "3. Feature Engineering"),
             T("1/7 günlük gecikmeler, hareketli ortalamalar, kronolojik %80/%20 ayrım",
               "1 and 7 day lags, rolling averages, chronological 80/20 split")),
            (T("4. Model Eğitimi", "4. Model Training"), "XGBoost: F1 = 0.9859, ROC-AUC = 1.0000"),
            (T("5. StokAI Paneli", "5. StokAI Dashboard"),
             T("Etkileşimli risk göstergesi, kaydırıcılar ve 7 günlük stok tahmini",
               "Interactive risk gauge, sliders and 7-day stock projection")),
        ]
        for col, (title, desc) in zip(st.columns(5), steps):
            col.markdown(f"<div class='mini-kpi' style='min-height:140px;'><strong>{title}</strong><br>"
                         f"<span style='font-size:12px;color:#475569;'>{desc}</span></div>", unsafe_allow_html=True)
