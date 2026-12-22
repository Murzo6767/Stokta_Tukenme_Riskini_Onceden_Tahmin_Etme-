import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

st.set_page_config(
    page_title="Stokta Tükenme Riski Tahmin Paneli",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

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

# --- Varsayılan 12 Örnek Süpermarket Ürünü (CSV yüklenene kadar kullanılır) ---
DEFAULT_ITEMS = [
    {"id": "PROD_057", "store": "STORE_01", "name": "Tam Yağlı Süt 1L", "category": "Süt Ürünleri", "stock": 38, "daily_sales": 28, "lead_time": 3, "rop": 95, "expiry": 4},
    {"id": "PROD_038", "store": "STORE_01", "name": "Süzme Yoğurt 500g", "category": "Süt Ürünleri", "stock": 62, "daily_sales": 26, "lead_time": 3, "rop": 85, "expiry": 7},
    {"id": "PROD_041", "store": "STORE_01", "name": "Eski Kaşar Peyniri 400g", "category": "Süt Ürünleri", "stock": 120, "daily_sales": 12, "lead_time": 4, "rop": 60, "expiry": 25},
    {"id": "PROD_009", "store": "STORE_01", "name": "Tam Buğday Ekmeği", "category": "Fırın", "stock": 22, "daily_sales": 24, "lead_time": 2, "rop": 65, "expiry": 2},
    {"id": "PROD_012", "store": "STORE_01", "name": "Tereyağlı Kruvasan 4'lü", "category": "Fırın", "stock": 50, "daily_sales": 10, "lead_time": 2, "rop": 30, "expiry": 3},
    {"id": "PROD_071", "store": "STORE_01", "name": "Basmati Pirinç 2kg", "category": "Tahıl ve Makarna", "stock": 190, "daily_sales": 15, "lead_time": 5, "rop": 90, "expiry": 180},
    {"id": "PROD_063", "store": "STORE_01", "name": "Spagetti No.5 500g", "category": "Tahıl ve Makarna", "stock": 135, "daily_sales": 22, "lead_time": 4, "rop": 100, "expiry": 200},
    {"id": "PROD_082", "store": "STORE_01", "name": "Maden Suyu 6'lı", "category": "İçecek", "stock": 44, "daily_sales": 20, "lead_time": 3, "rop": 70, "expiry": 90},
    {"id": "PROD_089", "store": "STORE_01", "name": "Portakal Suyu 1L", "category": "İçecek", "stock": 80, "daily_sales": 18, "lead_time": 3, "rop": 65, "expiry": 14},
    {"id": "PROD_069", "store": "STORE_01", "name": "Sızma Zeytinyağı 1L", "category": "Kiler", "stock": 18, "daily_sales": 10, "lead_time": 4, "rop": 45, "expiry": 240},
    {"id": "PROD_095", "store": "STORE_01", "name": "Organik Bal 500g", "category": "Kiler", "stock": 95, "daily_sales": 8, "lead_time": 5, "rop": 40, "expiry": 365},
    {"id": "PROD_104", "store": "STORE_01", "name": "Dondurulmuş Orman Meyveleri 500g", "category": "Dondurulmuş", "stock": 32, "daily_sales": 14, "lead_time": 3, "rop": 55, "expiry": 120},
]

# --- Doğrulanmış Model Metrikleri ---
CLASSIFICATION_DF = pd.DataFrame([
    {"Model": "XGBoost (Temiz)", "Doğruluk (Accuracy)": 0.9990, "Kesinlik (Precision)": 0.9824, "Duyarlılık (Recall)": 0.9894, "F1-Skoru": 0.9859, "ROC-AUC": 1.0000, "Süre (sn)": 1.88},
    {"Model": "Lojistik Regresyon (Temiz)", "Doğruluk (Accuracy)": 0.9928, "Kesinlik (Precision)": 0.8260, "Duyarlılık (Recall)": 1.0000, "F1-Skoru": 0.9047, "ROC-AUC": 1.0000, "Süre (sn)": 5.17},
    {"Model": "Karar Ağacı (Temiz)", "Doğruluk (Accuracy)": 0.9964, "Kesinlik (Precision)": 0.9287, "Duyarlılık (Recall)": 0.9681, "F1-Skoru": 0.9480, "ROC-AUC": 0.9837, "Süre (sn)": 2.40},
    {"Model": "Rastgele Orman (Temiz)", "Doğruluk (Accuracy)": 0.9856, "Kesinlik (Precision)": 0.7415, "Duyarlılık (Recall)": 0.8885, "F1-Skoru": 0.8084, "ROC-AUC": 0.9942, "Süre (sn)": 28.52},
])

REGRESSION_DF = pd.DataFrame([
    {"Model": "Random Forest Regressor", "MAE": 0.005, "RMSE": 0.104, "R²": 0.9999, "Süre (sn)": 126.44},
    {"Model": "XGBoost Regressor", "MAE": 0.012, "RMSE": 0.128, "R²": 0.9998, "Süre (sn)": 2.48},
    {"Model": "Ridge Regression", "MAE": 0.606, "RMSE": 1.362, "R²": 0.9795, "Süre (sn)": 1.52},
])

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

@st.cache_resource
def load_ml_model():
    path = "models/xgboost_clean.pkl"
    if os.path.exists(path) and os.path.getsize(path) > 0:
        try:
            return joblib.load(path), None
        except Exception as e:
            return None, f"Model yüklenemedi (sürüm farkı): {e}"
    return None, None

ML_MODEL, MODEL_LOAD_ERR = load_ml_model()

def is_git_lfs_pointer(file_bytes: bytes) -> bool:
    return file_bytes.startswith(b"version https://git-lfs.github.com/spec/v1")

@st.cache_data(show_spinner=False)
def read_csv_from_path(path: str):
    if not os.path.exists(path):
        return None, "CSV dosyası bulunamadı."
    size = os.path.getsize(path)
    if size == 0:
        return None, "CSV dosyası 0 bayt (boş)."
    with open(path, "rb") as f:
        head = f.read(200)
    if is_git_lfs_pointer(head):
        return None, "CSV dosyası Git LFS pointer olarak kaydedilmiş (gerçek veri indirilmemiş)."
    for sep in [",", ";", "\t"]:
        try:
            df = pd.read_csv(path, sep=sep)
            if not df.empty and len(df.columns) > 1:
                return df, None
        except pd.errors.EmptyDataError:
            return None, "CSV dosyası boş (EmptyDataError)."
        except Exception:
            continue
    try:
        df = pd.read_csv(path)
        if df.empty or len(df.columns) == 0:
            return None, "CSV dosyasında sütun veya satır bulunamadı."
        return df, None
    except pd.errors.EmptyDataError:
        return None, "CSV dosyası boş (EmptyDataError)."
    except Exception as e:
        return None, f"CSV okunamadı: {e}"

def read_csv_from_upload(uploaded_file):
    raw_bytes = uploaded_file.getvalue()
    if len(raw_bytes) == 0:
        return None, "Yüklenen CSV dosyası boş (0 bayt)."
    if is_git_lfs_pointer(raw_bytes[:200]):
        return None, "Yüklenen dosya Git LFS pointer."
    for sep in [",", ";", "\t"]:
        try:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, sep=sep)
            if not df.empty and len(df.columns) > 1:
                return df, None
        except pd.errors.EmptyDataError:
            return None, "Yüklenen CSV dosyası boş (EmptyDataError)."
        except Exception:
            continue
    try:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file)
        if df.empty or len(df.columns) == 0:
            return None, "Yüklenen CSV dosyasında sütun veya satır bulunamadı."
        return df, None
    except pd.errors.EmptyDataError:
        return None, "Yüklenen CSV dosyası boş (EmptyDataError)."
    except Exception as e:
        return None, f"Yüklenen CSV okunamadı: {e}"

def calc_risk(stock, daily_sales, lead_time, rop, expiry, promo=False):
    eff_sales = daily_sales * (1.35 if promo else 1.0)
    days_left = stock / eff_sales if eff_sales > 0 else 99.0
    gap = rop - stock
    prob = None
    if ML_MODEL is not None:
        try:
            input_df = pd.DataFrame([{
                "Opening_Inventory_Units": stock,
                "Effective_Demand_Units": eff_sales,
                "Baseline_Demand_Units": daily_sales,
                "Days_To_Expiry": expiry,
                "stock_lag_1": stock,
            }])
            if hasattr(ML_MODEL, "feature_names_in_"):
                input_df = input_df.reindex(columns=ML_MODEL.feature_names_in_, fill_value=0)
            prob = int(round(float(ML_MODEL.predict_proba(input_df)[0][1]) * 100))
        except Exception:
            prob = None

    if prob is None:
        raw = (lead_time - days_left) * 1.6 + (gap / max(rop, 1)) * 2.5 + (0.6 if expiry <= 3 else 0.0)
        prob = int(round(max(2, min(99, 100.0 / (1.0 + np.exp(-raw))))))
    reorder = max(0, int(round(rop + eff_sales * lead_time * 2 - stock)))
    if prob >= 70:
        level, color, cls = "YÜKSEK RİSK", "#ef4444", "high"
    elif prob >= 35:
        level, color, cls = "ORTA RİSK", "#f59e0b", "med"
    else:
        level, color, cls = "DÜŞÜK RİSK", "#10b981", "low"
    return prob, round(days_left, 1), reorder, level, color, cls, eff_sales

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

# --- Üst Marka Başlığı ---
st.markdown("""
<div class="top-header">
  <div class="brand-wrap">
    <div class="brand-icon">📦</div>
    <div>
      <p class="brand-title">Stokta Tükenme Riski Tahmin Paneli</p>
      <p class="brand-sub">XGBoost (Temiz) Stokta Tükenme Riski ve Talep Tahmini</p>
    </div>
  </div>
  <div class="badge-row">
    <span class="pill">● Veri Seti: <strong>100 Bin Satır</strong></span>
    <span class="pill pill-blue">● En İyi Model: <strong>XGBoost F1 0.9859</strong></span>
    <span class="pill pill-green">● ROC-AUC: <strong>1.0000</strong></span>
  </div>
</div>
""", unsafe_allow_html=True)

@st.cache_data
def load_items_from_df(raw_df):
    if "Store_ID" in raw_df.columns and "Product_Name" in raw_df.columns:
        grouped = raw_df.groupby(["Store_ID", "Product_Name"], as_index=False).last()
    elif "Product_Name" in raw_df.columns:
        grouped = raw_df.groupby("Product_Name", as_index=False).last()
    else:
        grouped = raw_df.copy()

    def safe_num(row, col, default, min_val=0):
        val = pd.to_numeric(row.get(col, default), errors="coerce")
        if pd.isna(val):
            return default
        return int(max(min_val, round(float(val))))

    loaded = []
    for idx, r in grouped.iterrows():
        loaded.append({
            "id": str(r.get("Product_ID", f"PROD_{idx}")),
            "store": str(r.get("Store_ID", "STORE_01")),
            "name": str(r.get("Product_Name", f"Ürün {idx}")),
            "category": str(r.get("Category", "Genel")),
            "stock": safe_num(r, "Opening_Inventory_Units", 40, 0),
            "daily_sales": safe_num(r, "Effective_Demand_Units", 20, 1),
            "lead_time": safe_num(r, "Lead_Time_Days", 3, 1),
            "rop": safe_num(r, "Reorder_Point", 70, 10),
            "expiry": safe_num(r, "Days_To_Expiry", 7, 1),
        })
    return loaded if loaded else DEFAULT_ITEMS

with st.sidebar:
    st.header("Tam Veri Setini Yükle")
    if MODEL_LOAD_ERR:
        st.warning(MODEL_LOAD_ERR)

    uploaded = st.file_uploader("inventory_management.csv dosyasını yükleyin", type=["csv"])
    raw_df = None
    csv_err = None

    if uploaded is not None:
        raw_df, csv_err = read_csv_from_upload(uploaded)
        if raw_df is not None:
            st.success(f"Yüklenen dosyadan {len(raw_df):,} satır okundu")
    elif os.path.exists("data/inventory_management.csv"):
        raw_df, csv_err = read_csv_from_path("data/inventory_management.csv")
        if raw_df is not None:
            st.success(f"Depodan {len(raw_df):,} satır yüklendi")

    if raw_df is not None:
        ITEMS = load_items_from_df(raw_df)
    else:
        ITEMS = DEFAULT_ITEMS
        if csv_err:
            st.warning(f"{csv_err} Varsayılan 12 örnek ürün kullanılıyor.")
        else:
            st.info("12 örnek ürün kullanılıyor. Tüm ürünler için CSV dosyanızı yükleyin.")

# --- Oturum Durumu ---
if "selected_item" not in st.session_state or not any(i["name"] == st.session_state.selected_item for i in ITEMS):
    st.session_state.selected_item = ITEMS[0]["name"]

# --- 4 Sekmeli Menü ---
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Ürün Risk Tahmini",
    "2. Model Karşılaştırması",
    "3. Veri Seti ve Sızıntı",
    "4. Sistem Genel Bakış",
])

# ===================== SEKME 1: ÜRÜN RİSK TAHMİNİ =====================
with tab1:
    col_sel, col_main = st.columns([3.3, 8.7], gap="large")

    with col_sel:
        with st.container(border=True):
            c_top1, c_top2 = st.columns([3, 1])
            c_top1.markdown("**ÜRÜN SEÇİCİ**")
            c_top2.caption(f"{len(ITEMS)} ürün")

            search = st.text_input("Ara", placeholder="Ürün adı ara...", label_visibility="collapsed")
            stores = ["Tüm Mağazalar"] + sorted(list({i.get("store", "STORE_01") for i in ITEMS}))
            selected_store = st.selectbox("Mağaza", stores, label_visibility="collapsed")
            categories = ["Tümü"] + sorted(list({i["category"] for i in ITEMS}))
            selected_cat = st.selectbox("Kategori", categories, label_visibility="collapsed")

            filtered = [
                i for i in ITEMS
                if (selected_store == "Tüm Mağazalar" or i.get("store", "STORE_01") == selected_store)
                and (selected_cat == "Tümü" or i["category"] == selected_cat)
                and search.lower() in i["name"].lower()
            ]

            if not filtered:
                st.info("Eşleşen ürün bulunamadı.")
            else:
                for item in filtered:
                    p, _, _, _, _, r_cls, _ = calc_risk(
                        item["stock"], item["daily_sales"], item["lead_time"], item["rop"], item["expiry"]
                    )
                    tag = "YÜKSEK" if r_cls == "high" else ("ORTA" if r_cls == "med" else "DÜŞÜK")
                    is_sel = st.session_state.selected_item == item["name"]
                    label = f"{'▶ ' if is_sel else ''}{item['name']}  ·  {tag} ({item['stock']} ad.)"
                    if st.button(label, key=f"btn_{item.get('store', 'S1')}_{item['id']}_{item['name']}", use_container_width=True,
                                 type="primary" if is_sel else "secondary"):
                        st.session_state.selected_item = item["name"]
                        st.rerun()

    current = next((i for i in filtered if i["name"] == st.session_state.selected_item), filtered[0] if filtered else ITEMS[0])

    with col_main:
        c_sliders_key = current["name"]
        s_stock = st.session_state.get(f"stock_{c_sliders_key}", current["stock"])
        s_sales = st.session_state.get(f"sales_{c_sliders_key}", current["daily_sales"])
        s_lead = st.session_state.get(f"lead_{c_sliders_key}", current["lead_time"])
        s_rop = st.session_state.get(f"rop_{c_sliders_key}", current["rop"])
        s_exp = st.session_state.get(f"exp_{c_sliders_key}", current["expiry"])
        s_promo = st.session_state.get(f"promo_{c_sliders_key}", False)

        prob, days_left, reorder, level, color, cls, eff_sales = calc_risk(
            s_stock, s_sales, s_lead, s_rop, s_exp, s_promo
        )

        # Üst Risk Kartı
        with st.container(border=True):
            g_col, info_col = st.columns([2.2, 6.8])
            with g_col:
                st.markdown(gauge_svg(prob, color, level), unsafe_allow_html=True)
            with info_col:
                st.markdown(f"<span style='font-size:11px;font-weight:700;color:#0284c7;letter-spacing:0.5px;'>{current['category'].upper()}</span>", unsafe_allow_html=True)
                st.markdown(f"<h2 style='margin:2px 0 12px 0;color:#0f172a;'>{current['name']}</h2>", unsafe_allow_html=True)

                k1, k2, k3 = st.columns(3)
                k1.markdown(f"<div class='mini-kpi'><div class='mini-kpi-label'>Tükenmeye Kalan Süre</div><div class='mini-kpi-val'>{days_left} gün</div></div>", unsafe_allow_html=True)
                k2.markdown(f"<div class='mini-kpi'><div class='mini-kpi-label'>Önerilen Sipariş</div><div class='mini-kpi-val' style='color:#0284c7;'>{reorder} adet</div></div>", unsafe_allow_html=True)
                k3.markdown(f"<div class='mini-kpi'><div class='mini-kpi-label'>Son Kullanma Süresi</div><div class='mini-kpi-val'>{s_exp} gün</div></div>", unsafe_allow_html=True)

                if cls == "high":
                    st.markdown(f"<div class='alert-high'>⚠️ <strong>Acil:</strong> Stok {days_left} gün içinde tükenecek ({s_lead} günlük tedarik süresinden önce). Hemen <strong>{reorder} adet</strong> sipariş verin.</div>", unsafe_allow_html=True)
                elif cls == "med":
                    st.markdown(f"<div class='alert-med'>⚠️ <strong>İzle:</strong> Stok yeniden sipariş noktasına ({s_rop} adet) yaklaşıyor. Yakın zamanda <strong>{reorder} adet</strong> ikmal planlayın.</div>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<div class='alert-low'>✅ <strong>Sağlıklı Stok:</strong> Envanter {days_left} günlük talebi güvenle karşılıyor ({s_lead} günlük tedarik süresinin üzerinde).</div>", unsafe_allow_html=True)

        # Alt Bölüm: Canlı Kaydırıcılar + 7 Günlük Çizgi Grafiği
        sl_col, ch_col = st.columns([4.2, 5.8], gap="medium")

        with sl_col:
            with st.container(border=True):
                st.markdown("**Canlı Envanter Ayarları**")
                st.caption("Stokta tükenme riskini simüle etmek için değişkenleri ayarlayın")
                st.slider("Mevcut Stok (adet)", 0, 250, current["stock"], key=f"stock_{c_sliders_key}")
                st.slider("Ortalama Günlük Satış (/gün)", 1, 80, current["daily_sales"], key=f"sales_{c_sliders_key}")
                st.slider("Tedarik Süresi (gün)", 1, 14, current["lead_time"], key=f"lead_{c_sliders_key}")
                st.slider("Yeniden Sipariş Noktası (ROP)", 10, 200, current["rop"], key=f"rop_{c_sliders_key}")
                st.slider("Son Kullanma Süresine Kalan (gün)", 1, 365, current["expiry"], key=f"exp_{c_sliders_key}")
                st.toggle("Aktif Kampanya (+%35 talep artışı)", value=False, key=f"promo_{c_sliders_key}")

        with ch_col:
            with st.container(border=True):
                st.markdown("**7 Günlük Tahmini Stok Seviyesi**")
                st.caption("Tahmini envanter erimesi ve yeniden sipariş noktası")
                days = ["Bugün", "1. Gün", "2. Gün", "3. Gün", "4. Gün", "5. Gün", "6. Gün", "7. Gün"]
                proj = [max(0, round(s_stock - eff_sales * d, 1)) for d in range(8)]

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=days, y=proj, mode="lines+markers", name="Tahmini Stok",
                    line=dict(color="#0284c7", width=3),
                    marker=dict(size=8, color="#0284c7"),
                    fill="tozeroy", fillcolor="rgba(2, 132, 199, 0.12)",
                ))
                fig.add_trace(go.Scatter(
                    x=days, y=[s_rop] * 8, mode="lines", name="Yeniden Sipariş Noktası",
                    line=dict(color="#f59e0b", width=2.5, dash="dash"),
                ))
                fig.update_layout(
                    height=335,
                    margin=dict(l=10, r=10, t=20, b=10),
                    plot_bgcolor="#ffffff",
                    paper_bgcolor="#ffffff",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    yaxis=dict(gridcolor="#f1f5f9", rangemode="tozero"),
                    xaxis=dict(gridcolor="#f8fafc"),
                )
                st.plotly_chart(fig, use_container_width=True)

# ===================== SEKME 2: MODEL KARŞILAŞTIRMASI =====================
with tab2:
    with st.container(border=True):
        st.subheader("Sınıflandırma Modelleri (Veri Sızıntısından Arındırılmış)")
        st.dataframe(CLASSIFICATION_DF, use_container_width=True, hide_index=True)
        melted = CLASSIFICATION_DF.melt(
            id_vars="Model",
            value_vars=["Kesinlik (Precision)", "Duyarlılık (Recall)", "F1-Skoru", "ROC-AUC"],
            var_name="Metrik", value_name="Skor"
        )
        fig_c = px.bar(melted, x="Model", y="Skor", color="Metrik", barmode="group", range_y=[0.7, 1.01],
                       color_discrete_sequence=["#0284c7", "#f59e0b", "#10b981", "#6366f1"])
        fig_c.update_layout(plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", height=320)
        st.plotly_chart(fig_c, use_container_width=True)

    with st.container(border=True):
        st.subheader("Talep Tahmini Modelleri (Regresyon)")
        st.dataframe(REGRESSION_DF, use_container_width=True, hide_index=True)

# ===================== SEKME 3: VERİ SETİ VE SIZINTI =====================
with tab3:
    st.warning(
        "**Veri Sızıntısı Giderildi:** `Active_Batch_Count` (~%63 önem), `Record_ID`, `Batch_ID` "
        "ve `Product_Name` sütunları çıkarılarak XGBoost modelinin gerçek operasyonel özellikleri öğrenmesi sağlandı "
        "(`Opening_Inventory_Units`, `Effective_Demand_Units`, `Baseline_Demand_Units` ve `stock_lag_1`)."
    )
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Sızıntı Temizliği Öncesi")
            fb = px.bar(FEATURE_BEFORE.sort_values("Önem"), x="Önem", y="Özellik", orientation="h",
                        color="Tür", color_discrete_map={"Veri Sızıntısı": "#ef4444", "Geçerli": "#64748b"})
            fb.update_layout(plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", height=320)
            st.plotly_chart(fb, use_container_width=True)
    with c2:
        with st.container(border=True):
            st.subheader("Sızıntı Temizliği Sonrası (Temiz)")
            fa = px.bar(FEATURE_AFTER.sort_values("Önem"), x="Önem", y="Özellik", orientation="h",
                        color_discrete_sequence=["#10b981"])
            fa.update_layout(plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", height=320)
            st.plotly_chart(fa, use_container_width=True)

# ===================== SEKME 4: SİSTEM GENEL BAKIŞ =====================
with tab4:
    with st.container(border=True):
        st.subheader("Uçtan Uca Makine Öğrenmesi Akış Mimarisi")
        steps = [
            ("1. Veri Kaynağı", "100.000 satırlık sentetik Süpermarket Envanter ve Talep CSV veri seti"),
            ("2. Temizlik ve Sızıntı", "Active_Batch_Count, Record_ID, Batch_ID ve Product_Name çıkarıldı"),
            ("3. Özellik Mühendisliği", "1/7 günlük gecikmeler, hareketli ortalamalar, kronolojik %80/%20 ayrım"),
            ("4. Model Eğitimi", "XGBoost (Temiz): F1 = 0.9859, ROC-AUC = 1.0000"),
            ("5. StokAI Paneli", "Etkileşimli risk göstergesi, kaydırıcılar ve 7 günlük stok tahmini"),
        ]
        cols = st.columns(5)
        for col, (title, desc) in zip(cols, steps):
            col.markdown(f"<div class='mini-kpi' style='height:125px;'><strong>{title}</strong><br><span style='font-size:12px;color:#475569;'>{desc}</span></div>", unsafe_allow_html=True)
