import os
import json
import math
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

st.set_page_config(page_title="Stokta Tükenme Riski Tahmin Paneli", page_icon="📦",
                   layout="wide", initial_sidebar_state="collapsed")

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
MODEL_PATH = "models/forecast_model.pkl"
INFO_PATH = "outputs/forecast_info.json"
KEYS = ["Store_ID", "Product_ID"]
HORIZON = 3
HIGH_RISK = 0.40  # test döneminde bu aralıktaki kayıtların yaklaşık yarısı gerçekten tükendi


@st.cache_resource
def load_model():
    with open(INFO_PATH, encoding="utf-8") as f:
        info = json.load(f)
    return joblib.load(MODEL_PATH), info


@st.cache_resource(show_spinner="CSV...")
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"], format="mixed")
    return df.sort_values(KEYS + ["Date"]).reset_index(drop=True)


# Tahmin_Modeli.ipynb ile birebir aynı özellikler
def make_features(df):
    """df must be sorted by store, product and date, with one row per day."""
    g = df.groupby(KEYS, sort=False)
    X = pd.DataFrame(index=df.index)
    for col in ["Closing_Inventory_Units", "Received_Inventory_Units", "Effective_Demand_Units",
                "Delivery_Lead_Time_Days", "Days_To_Expiry", "Standard_Shelf_Life_Days",
                "Near_Expiry_Units", "Expiring_Today_Units", "Is_Perishable", "Promotion_Active",
                "Base_Price_USD"]:
        X[col] = df[col]
    for w in [3, 7, 14, 28]:
        demand = g["Effective_Demand_Units"].rolling(w, min_periods=w)
        X[f"demand_mean_{w}"] = demand.mean().reset_index(level=[0, 1], drop=True)
        X[f"demand_max_{w}"] = demand.max().reset_index(level=[0, 1], drop=True)
    X["demand_std_14"] = g["Effective_Demand_Units"].rolling(14).std().reset_index(level=[0, 1], drop=True)
    X["stockouts_last_14"] = g["Out_Of_Stock_Flag"].rolling(14).sum().reset_index(level=[0, 1], drop=True)

    # stock already ordered and due within the next HORIZON days (known on day t)
    on_order = pd.Series(0.0, index=df.index)
    for age in range(0, 5):  # longest lead time in the data is 4 days
        qty = g["Reorder_Quantity_Units"].shift(age)
        remaining = g["Delivery_Lead_Time_Days"].shift(age) - age
        on_order += qty.where((remaining >= 1) & (remaining <= HORIZON), 0).fillna(0)
    X["incoming_units"] = on_order
    X["days_of_cover"] = X["Closing_Inventory_Units"] / X["demand_mean_7"].clip(lower=0.1)
    X["days_of_cover_with_orders"] = (X["Closing_Inventory_Units"] + on_order) / X["demand_mean_7"].clip(lower=0.1)
    X["tomorrow_weekday"] = (df["Date"] + pd.Timedelta(days=1)).dt.dayofweek
    X["Category"] = df["Category"]
    return X

@st.cache_resource(show_spinner="...")
def latest_forecasts():
    """Her ürünün son günü için sonraki HORIZON günün tükenme olasılığı."""
    df = load_data()
    model, info = load_model()
    X = make_features(df)
    latest = df[df["Date"] == df["Date"].max()]
    X = X.loc[latest.index]
    risk = pd.Series(model.predict_proba(X[info["features"]])[:, 1], index=latest.index)
    return latest, X, risk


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


try:
    model, info = load_model()
    df = load_data()
    latest, latest_X, risks = latest_forecasts()
except Exception as e:
    st.error(T(f"Yükleme hatası: {e}", f"Loading error: {e}"))
    st.stop()

MEDIUM_RISK = info["threshold"]
comparison = pd.read_csv("outputs/11_forecast_comparison.csv")
chosen_row = comparison[comparison["Model"] == info["model"]].iloc[0]
rule_row = comparison[comparison["Model"].str.startswith("Simple rule")].iloc[0]
by_group = pd.read_csv("outputs/12_forecast_by_group.csv")
last = df["Date"].max()
window = f"{last + pd.Timedelta(days=1):%d.%m} – {last + pd.Timedelta(days=HORIZON):%d.%m.%Y}"


def risk_level(p):
    if p >= HIGH_RISK:
        return T("YÜKSEK RİSK", "HIGH RISK"), "#ef4444", "🔴"
    if p >= MEDIUM_RISK:
        return T("ORTA RİSK", "MEDIUM RISK"), "#f59e0b", "🟠"
    return T("DÜŞÜK RİSK", "LOW RISK"), "#10b981", "🟢"


st.markdown(f"""
<div class="top-header">
  <div class="brand-wrap">
    <div class="brand-icon">📦</div>
    <div>
      <p class="brand-title">{T("Stokta Tükenme Riski Tahmin Paneli", "Stockout Risk Prediction Dashboard")}</p>
      <p class="brand-sub">{T("XGBoost ile 3 gün öncesinden stokta tükenme tahmini", "Forecasting stockouts 3 days ahead with XGBoost")}</p>
    </div>
  </div>
  <div class="badge-row">
    <span class="pill">● {T("Veri Seti: <strong>100 Bin Satır</strong>", "Dataset: <strong>100K Rows</strong>")}</span>
    <span class="pill pill-blue">● {T("Aynı gün tespiti", "Same-day detection")}: <strong>F1 0.9859 · ROC-AUC 1.0000</strong></span>
    <span class="pill pill-green">● {T("3 günlük tahmin", "3-day forecast")}: <strong>PR-AUC {chosen_row["PR-AUC"]:.2f} · ROC-AUC {chosen_row["ROC-AUC"]:.2f}</strong></span>
  </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    T("1. Ürün Risk Tahmini", "1. Product Risk"),
    T("2. Model Karşılaştırması", "2. Model Comparison"),
    T("3. Veri Seti ve Sızıntı", "3. Data and Leakage"),
    T("4. Sistem Genel Bakış", "4. System Overview"),
])

# ===================== SEKME 1 =====================
with tab1:
    left, right = st.columns([3, 8], gap="large")
    with left:
        store = st.selectbox(T("Mağaza", "Store"), sorted(latest["Store_ID"].unique()), key="store")
        search = st.text_input(T("Ürün ara", "Search product"), key="search",
                               placeholder=T("Ürün adı...", "Product name..."))
        items = latest[latest["Store_ID"] == store]
        items = items[items["Product_Name"].str.contains(search, case=False, regex=False)]
        if items.empty:
            st.info(T("Eşleşen ürün bulunamadı.", "No matching product."))
        items = items.sort_values("Product_Name", key=lambda s: s.str.lower())
        ids = list(items["Product_ID"])
        if ids and st.session_state.get("pid") not in ids:
            st.session_state["pid"] = ids[0]
        with st.container(height=620):
            for i in items.index:
                item = items.loc[i]
                st.button(
                    f"{risk_level(risks[i])[2]} {item['Product_Name']}  ·  %{risks[i] * 100:.0f}",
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
            base = latest_X.loc[i]
            has_expiry = not pd.isna(item["Days_To_Expiry"])
            card = st.container(border=True)
            controls, chart = st.columns([4, 6], gap="medium")

            with controls:
                with st.container(border=True):
                    st.markdown(T("**Envanter Ayarları**", "**Inventory Settings**"))
                    st.caption(T("Başlangıç değerleri verinizden gelir. Değiştirerek senaryo deneyebilirsiniz.",
                                 "Starting values come from your data. Change them to try a scenario."))
                    stock0 = int(item["Closing_Inventory_Units"])
                    sales0 = round(float(base["demand_mean_7"]), 1)
                    incoming0 = int(base["incoming_units"])
                    stock = st.slider(T("Gün sonu stok (adet)", "End-of-day stock (units)"), 0, max(250, stock0), stock0, key=f"stock_{key}")
                    sales = st.slider(T("Son 7 gün ort. günlük talep", "Avg daily demand, last 7 days"), 0.0, max(60.0, sales0), sales0, 0.1, key=f"sales_{key}")
                    incoming = st.slider(T("3 gün içinde gelecek sipariş", "Orders arriving within 3 days"), 0, max(200, incoming0), incoming0, key=f"in_{key}")
                    expiry = None
                    if has_expiry:
                        expiry0 = int(item["Days_To_Expiry"])
                        expiry = st.slider(T("Son kullanma süresine kalan (gün)", "Days to expiry"), 0, max(365, expiry0), expiry0, key=f"exp_{key}")
                    promo = st.toggle(T("Bugün kampanya var", "Promotion active today"), value=bool(item["Promotion_Active"]), key=f"promo_{key}")

            # senaryoyu ürünün geçmişine uygulayıp özellikleri yeniden hesapla
            history = df[(df["Store_ID"] == store) & (df["Product_ID"] == item["Product_ID"])].copy()
            if abs(sales - sales0) > 0.05:
                recent = history.index[-28:]
                demand = history["Effective_Demand_Units"].astype(float)
                if sales0 > 0:
                    demand.loc[recent] *= sales / sales0
                else:
                    demand.loc[recent] = sales
                history["Effective_Demand_Units"] = demand
            history.loc[i, "Closing_Inventory_Units"] = stock
            history.loc[i, "Promotion_Active"] = int(promo)
            if has_expiry:
                history.loc[i, "Days_To_Expiry"] = expiry
            row = make_features(history).loc[[i]]
            row["incoming_units"] = incoming
            row["days_of_cover_with_orders"] = (stock + incoming) / max(float(row["demand_mean_7"].iloc[0]), 0.1)
            p = float(model.predict_proba(row[info["features"]])[0, 1])

            level, color, _ = risk_level(p)
            days_left = stock / sales if sales > 0 else None
            lead = int(item["Delivery_Lead_Time_Days"])
            order = max(0, math.ceil(sales * (lead + HORIZON) - stock - incoming))

            with card:
                st.subheader(str(item["Product_Name"]))
                st.caption(f"{store} · {item['Category']} · " + T(f"Tahmin dönemi: {window}", f"Forecast period: {window}"))
                gauge, detail = st.columns([2, 7])
                with gauge:
                    svg = gauge_svg(int(round(p * 100)), color, level)
                    svg = svg.replace("TÜKENME RİSKİ", T("3 GÜNDE RİSK", "3-DAY RISK"))
                    svg = svg.replace("#fee2e2" if p >= 0.70 else ("#fef3c7" if p >= 0.35 else "#dcfce7"),
                                      {"#ef4444": "#fee2e2", "#f59e0b": "#fef3c7", "#10b981": "#dcfce7"}[color])
                    st.markdown(svg, unsafe_allow_html=True)
                with detail:
                    k = st.columns(3)
                    k[0].metric(T("Stok kaç gün yeter", "Days of stock"),
                                "—" if days_left is None else f"{days_left:.1f} {T('gün', 'days')}")
                    k[1].metric(T("Önerilen sipariş", "Suggested order"), f"{order:,} {T('adet', 'units')}",
                                help=T("Kural: talep × (tedarik süresi + 3 gün) − stok − gelecek sipariş. Model çıktısı değildir.",
                                       "Rule: demand × (lead time + 3 days) − stock − incoming orders. Not a model output."))
                    k[2].metric(T("Son kullanma süresi", "Expiry"),
                                f"{expiry} {T('gün', 'days')}" if has_expiry else T("Yok", "None"))
                    message = T(f"Önümüzdeki 3 günde tükenme olasılığı: %{p * 100:.0f}.",
                                f"Chance of running out in the next 3 days: {p * 100:.0f}%.")
                    if p >= HIGH_RISK:
                        st.error(message + T(" Sipariş verin.", " Order now."))
                    elif p >= MEDIUM_RISK:
                        st.warning(message + T(" Takip edin.", " Keep an eye on it."))
                    else:
                        st.success(message)
                if item["Is_Perishable"] == 1:
                    weak = by_group[(by_group["Group"] == "Perishable") & (by_group["Value"] == "yes")].iloc[0]
                    st.caption(T(f"Dikkat: model bozulabilir ürünlerde zayıf; testte gerçek tükenmelerin yalnızca %{weak['Recall'] * 100:.0f}'ini yakaladı.",
                                 f"Caution: the model is weak on perishable products; in testing it caught only {weak['Recall'] * 100:.0f}% of real stockouts."))

            with chart:
                with st.container(border=True):
                    st.markdown(T("**7 Günlük Tahmini Stok Seviyesi**", "**7-Day Projected Stock Level**"))
                    st.caption(T("Talep sabit kalır ve yeni teslimat gelmezse. Model çıktısı değil, basit hesaptır.",
                                 "Assumes constant demand and no new delivery. A simple calculation, not a model output."))
                    days = [T("Bugün", "Today")] + [T(f"{d}. Gün", f"Day {d}") for d in range(1, 8)]
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=days, y=[max(0, stock - sales * d) for d in range(8)],
                                             name=T("Tahmini stok", "Projected stock"), mode="lines+markers", fill="tozeroy"))
                    fig.add_trace(go.Scatter(x=days, y=[sales * lead] * 8, mode="lines",
                                             name=T("Yeniden sipariş noktası (talep × tedarik)", "Reorder point (demand × lead time)"),
                                             line=dict(dash="dash", color="#f59e0b")))
                    fig.update_layout(height=420, margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=1.1))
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

# ===================== SEKME 2 =====================
with tab2:
    columns = {
        "Model": "Model", "Precision": T("Kesinlik", "Precision"), "Recall": T("Duyarlılık", "Recall"),
        "F1": "F1", "PR-AUC": "PR-AUC", "ROC-AUC": "ROC-AUC", "Brier": "Brier",
        "False_Alarms": T("Yanlış alarm", "False alarms"), "Missed_Stockouts": T("Kaçırılan tükenme", "Missed stockouts"),
        "Group": T("Grup", "Group"), "Value": T("Değer", "Value"), "Rows": T("Kayıt", "Rows"),
        "Positive_Rate": T("Tükenme oranı", "Stockout rate"),
        "Predicted_Range": T("Tahmin aralığı", "Predicted range"), "Mean_Predicted": T("Ort. tahmin", "Mean predicted"),
        "Actual_Rate": T("Gerçekleşen oran", "Actual rate"), "Test_From": T("Test başlangıcı", "Test from"),
        "Test_To": T("Test bitişi", "Test to"), "PR-AUC_model": "PR-AUC (model)",
        "PR-AUC_simple_rule": T("PR-AUC (basit kural)", "PR-AUC (simple rule)"),
    }

    def table(frame):
        st.dataframe(frame.rename(columns=columns), use_container_width=True, hide_index=True)

    with st.container(border=True):
        st.subheader(T("3 Günlük Tükenme Tahmini: Model Karşılaştırması", "3-Day Stockout Forecast: Model Comparison"))
        st.caption(T(f"Test dönemi: {info['test_from']} sonrası (model bu günleri eğitimde görmedi).",
                     f"Test period: from {info['test_from']} (days not used in training)."))
        table(comparison)
        metric, score = T("Metrik", "Metric"), T("Skor", "Score")
        melted = comparison.melt(id_vars="Model", value_vars=["Precision", "Recall", "F1", "PR-AUC"], var_name=metric, value_name=score)
        fig = px.bar(melted, x="Model", y=score, color=metric, barmode="group",
                     color_discrete_sequence=["#0284c7", "#f59e0b", "#10b981", "#6366f1"])
        fig.update_layout(height=340)
        st.plotly_chart(fig, use_container_width=True)

    with st.container(border=True):
        st.subheader(T("Olasılık Kontrolü", "Probability Check"))
        st.caption(T("Model %X dediğinde gerçekten yaklaşık %X oranında tükeniyor mu?",
                     "When the model says X%, do about X% really run out?"))
        table(pd.read_csv("outputs/13_calibration.csv"))

    with st.container(border=True):
        st.subheader(T("Farklı Dönemlerde Test", "Testing Over Different Periods"))
        table(pd.read_csv("outputs/14_forecast_over_time.csv"))

    with st.container(border=True):
        st.subheader(T("Gruplara Göre Sonuçlar", "Results by Group"))
        table(by_group)

# ===================== SEKME 3 =====================
with tab3:
    st.warning(T(
        "**İlk deneme neden ~%99 çıktı?** Aynı gün modelinde tükenme işareti, o günün talebinin açılış stokunu "
        "aşmasıyla birebir aynıydı ve model iki değeri de görüyordu. Yeni model yalnızca gün sonunda bilinen "
        "bilgilerle sonraki 3 günü tahmin ediyor; bu yüzden skorlar daha düşük ama anlamlı.",
        "**Why did the first attempt score ~99%?** In the same-day model, the stockout flag was exactly "
        "'today's demand is higher than opening stock', and the model saw both values. The new model forecasts "
        "the next 3 days using only what is known at the end of the day, so its scores are lower but meaningful.",
    ))
    labels = {"Özellik": T("Özellik", "Feature"), "Önem": T("Önem", "Importance"), "Tür": T("Tür", "Type")}
    kinds = {"Veri Sızıntısı": T("Veri Sızıntısı", "Data Leakage"), "Geçerli": T("Geçerli", "Valid")}
    st.markdown(T("#### İlk deneme (aynı gün modeli)", "#### First attempt (same-day model)"))
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader(T("Sütun Temizliği Öncesi", "Before Column Cleanup"))
            before = FEATURE_BEFORE.assign(Tür=FEATURE_BEFORE["Tür"].map(kinds))
            fb = px.bar(before.sort_values("Önem"), x="Önem", y="Özellik", orientation="h", color="Tür", labels=labels,
                        color_discrete_map={kinds["Veri Sızıntısı"]: "#ef4444", kinds["Geçerli"]: "#64748b"})
            fb.update_layout(height=320)
            st.plotly_chart(fb, use_container_width=True)
    with c2:
        with st.container(border=True):
            st.subheader(T("Sütun Temizliği Sonrası", "After Column Cleanup"))
            fa = px.bar(FEATURE_AFTER.sort_values("Önem"), x="Önem", y="Özellik", orientation="h", labels=labels,
                        color_discrete_sequence=["#10b981"])
            fa.update_layout(height=320)
            st.plotly_chart(fa, use_container_width=True)
    for title, path in [
        (T("İlk denemenin sonuçları (aynı gün bilgisi içerir)", "First attempt results (include same-day information)"),
         "outputs/07_clean_model_comparison.csv"),
        (T("İlk satış tahmini denemesi (aynı gün bilgisi içerir)", "First sales prediction attempt (includes same-day information)"),
         "outputs/09_regression_comparison.csv"),
    ]:
        if os.path.exists(path):
            with st.expander(title):
                st.dataframe(pd.read_csv(path), use_container_width=True, hide_index=True)

# ===================== SEKME 4 =====================
with tab4:
    with st.container(border=True):
        st.subheader(T("Uçtan Uca Makine Öğrenmesi Akış Mimarisi", "End-to-End Machine Learning Pipeline"))
        steps = [
            (T("1. Veri Kaynağı", "1. Data Source"),
             T("100.000 satırlık sentetik süpermarket envanter verisi", "Synthetic supermarket inventory data, 100,000 rows")),
            (T("2. Hedef", "2. Target"),
             T("Sonraki 3 günde stok tükenecek mi?", "Will the stock run out in the next 3 days?")),
            (T("3. Özellik Mühendisliği", "3. Feature Engineering"),
             T("3/7/14/28 günlük talep, stok yeterliliği, yoldaki sipariş", "3/7/14/28-day demand, days of cover, orders on the way")),
            (T("4. Eğitim ve Test", "4. Training and Testing"),
             T("Zamana göre ayrım, basit kuralla karşılaştırma", "Time-based split, compared with a simple rule")),
            (T("5. StokAI Paneli", "5. StokAI Dashboard"),
             T("Risk göstergesi, senaryo ayarları ve stok grafiği", "Risk gauge, scenario sliders and stock chart")),
        ]
        for col, (title, desc) in zip(st.columns(5), steps):
            col.markdown(f"<div class='mini-kpi' style='min-height:140px;'><strong>{title}</strong><br>"
                         f"<span style='font-size:12px;color:#475569;'>{desc}</span></div>", unsafe_allow_html=True)
