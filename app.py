import os
import json
import math
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import (precision_score, recall_score, f1_score, average_precision_score,
                             roc_auc_score, brier_score_loss, confusion_matrix)

st.set_page_config(page_title="StokAI · Stokta Tükenme Riski", page_icon="📦",
                   layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
.block-container { padding-top: 3.5rem; max-width: 1500px; }
.head { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px;
        background:#eff6fc; border:1px solid #e2e8f0; border-radius:18px; padding:16px 22px; margin-bottom:14px; }
.head h1 { font-size:20px; margin:0; padding:0; color:#12344d; }
.pill { background:#fff; border-radius:999px; padding:6px 14px; font-size:12.5px; font-weight:600; color:#0e7490; margin-left:6px; }
</style>
""", unsafe_allow_html=True)

DATA_PATH = "inventory_management.csv"
# V8 dosyaları outputs_v8/ içinde (veya ana klasörde) olabilir
V8_DIR = "outputs_v8" if os.path.exists("outputs_v8/stockout_v8_models.pkl") else "."
V8_PATH = f"{V8_DIR}/stockout_v8_models.pkl"
QUICK = "XGBoost"
KEYS = ["Store_ID", "Product_ID"]
ALL_HORIZONS = [1, 3, 7, 15]
HORIZON = 3  # mevcut 3 günlük model
TEST_START = pd.Timestamp("2025-07-10")  # Final_Report.ipynb test dönemi


# ---------------- veri, özellikler, modeller ----------------
@st.cache_resource(show_spinner="CSV...")
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"], format="mixed")
    df["Category_raw"] = df["Category"]  # rapor modeli ham değeri kullanır
    df["Category"] = df["Category"].str.strip().str.title()
    return df.sort_values(KEYS + ["Date"]).reset_index(drop=True)


def v8_features(v8):
    """V8 defterindeki (V8-4) özelliklerin aynısı."""
    HORIZONS = [1, 3, 7, 15]
    G = ["Store_ID", "Product_ID"]
    g = v8.groupby(G, sort=False)

    def roll(col, w, how):
        return getattr(g[col].rolling(w, min_periods=w), how)().reset_index(level=[0, 1], drop=True)

    base = pd.DataFrame(index=v8.index)
    for col in ["Closing_Inventory_Units", "Opening_Inventory_Units", "Received_Inventory_Units",
                "Effective_Demand_Units", "Actual_Sales_Units", "Delivery_Lead_Time_Days"]:
        base[col] = v8[col]
    base["sales_mean_7"] = roll("Actual_Sales_Units", 7, "mean")
    base["days_of_cover"] = v8["Closing_Inventory_Units"] / base["sales_mean_7"].clip(lower=.1)

    # replenishment: learn how many days an order usually takes, from past orders and receipts
    errors = []
    for lag in [1, 2, 3, 4]:
        gap = (v8["Received_Inventory_Units"] - g["Reorder_Quantity_Units"].shift(lag)).abs()
        err = gap.groupby([v8["Store_ID"], v8["Product_ID"]]).expanding(min_periods=5).mean()
        errors.append(err.reset_index(level=[0, 1], drop=True).sort_index())
    errors = pd.concat(errors, axis=1, keys=[1, 2, 3, 4])
    usual_lag = errors.fillna(1e9).idxmin(axis=1).astype(int)
    base["usual_delivery_lag"] = usual_lag
    for h in HORIZONS:
        incoming = pd.Series(0.0, index=v8.index)
        for age in [1, 2, 3, 4]:  # only orders placed up to day t-1
            due_in = usual_lag - age
            incoming += g["Reorder_Quantity_Units"].shift(age).where((due_in >= 1) & (due_in <= h), 0).fillna(0)
        base[f"incoming_{h}"] = incoming
        base[f"cover_with_incoming_{h}"] = (v8["Closing_Inventory_Units"] + incoming) / base["sales_mean_7"].clip(lower=.1)
    base["tomorrow_weekday"] = (v8["Date"] + pd.Timedelta(days=1)).dt.dayofweek

    wide = base.copy()
    for lag in [1, 2, 3, 7, 14]:
        wide[f"sales_lag_{lag}"] = g["Actual_Sales_Units"].shift(lag)
        wide[f"closing_lag_{lag}"] = g["Closing_Inventory_Units"].shift(lag)
    for w in [3, 7, 14, 28]:
        wide[f"demand_mean_{w}"] = roll("Effective_Demand_Units", w, "mean")
        wide[f"demand_max_{w}"] = roll("Effective_Demand_Units", w, "max")
        wide[f"demand_std_{w}"] = roll("Effective_Demand_Units", w, "std")
        wide[f"stockouts_{w}"] = roll("Out_Of_Stock_Flag", w, "sum")
        wide[f"promo_days_{w}"] = roll("Promotion_Active", w, "sum")
    for col in ["Out_Of_Stock_Flag", "Effective_Demand_Units"]:  # product and store tendency so far
        hist = g[col].expanding().mean().reset_index(level=[0, 1], drop=True)
        wide[f"history_{col}"] = hist
    wide["other_stores_demand"] = v8.groupby(["Date", "Product_ID"])["Effective_Demand_Units"].transform("mean")
    for col in ["Days_To_Expiry", "Near_Expiry_Units", "Standard_Shelf_Life_Days", "Is_Perishable",
                "Promotion_Active", "Base_Price_USD", "month"]:
        wide[col] = v8["Date"].dt.month if col == "month" else v8[col]
    for col in ["Store_ID", "Product_ID", "Category"]:
        wide[col + "_code"] = v8[col].astype("category").cat.codes
    return base, wide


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


def report_features(df):
    """Final_Report.ipynb ile aynı özellikler (gün sonunda bilinenler)."""
    g = df.groupby(KEYS, sort=False)
    excluded = ["Out_Of_Stock_Flag", "Date", "Active_Batch_Count", "Record_ID", "Batch_ID", "Product_Name",
                "Closing_Inventory_Units", "Actual_Sales_Units", "Units_Wasted",
                "Waste_Financial_Loss_USD", "Sales_Revenue_USD", "Category_raw"]
    X = df[[c for c in df.columns if c not in excluded]].copy()
    X["Category"] = df["Category_raw"]
    X["sales_lag_1"] = g["Actual_Sales_Units"].shift(1)
    X["sales_lag_7"] = g["Actual_Sales_Units"].shift(7)
    X["sales_roll_mean_7"] = g["Actual_Sales_Units"].transform(lambda s: s.shift(1).rolling(7).mean())
    X["sales_roll_std_7"] = g["Actual_Sales_Units"].transform(lambda s: s.shift(1).rolling(7).std())
    X["stock_lag_1"] = g["Closing_Inventory_Units"].shift(1)
    X["stockout_lag_1"] = g["Out_Of_Stock_Flag"].shift(1)
    X["day_of_week"] = df["Date"].dt.dayofweek
    X["is_weekend"] = X["day_of_week"].isin([5, 6]).astype(int)
    X["month"] = df["Date"].dt.month
    return X


def report_pipeline(X, model):
    categorical = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    numeric = [c for c in X.columns if c not in categorical]
    prep = ColumnTransformer([("num", StandardScaler(), numeric),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)])
    return Pipeline([("prep", prep), ("model", model)])


@st.cache_resource(show_spinner="XGBoost: 1, 3, 7, 15 günlük modeller eğitiliyor (ilk açılışta bir kez)...")
def train_quick():
    """Rapor defteriyle aynı veri, özellik, ayar ve tarih bölünmesi."""
    df = load_data()
    X = report_features(df)
    g = df.groupby(KEYS)

    def future(col, h, how):
        return g[col].transform(lambda s: getattr(s.rolling(h), how)().shift(-h))

    # ürünün ilk 7 günü ve son kullanma tarihi olmayan ürünler eğitimde kullanılmaz
    usable = X.notna().all(axis=1) & df.notna().all(axis=1) & future("Out_Of_Stock_Flag", 15, "max").notna()
    order = df.loc[usable, "Date"].sort_values().index
    cutoff = df.loc[order, "Date"].quantile(0.8)
    bundle, rows = {"risk": {}, "demand": {}}, []
    for h in ALL_HORIZONS:
        risk_target = future("Out_Of_Stock_Flag", h, "max")
        demand_target = future("Actual_Sales_Units", h, "sum")
        train = order[df.loc[order, "Date"] + pd.Timedelta(days=h) <= cutoff]
        test = order[df.loc[order, "Date"] > cutoff]
        y_train, y_test = risk_target[train].astype(int), risk_target[test].astype(int)
        model = report_pipeline(X, XGBClassifier(
            n_estimators=150, max_depth=6, learning_rate=0.05, tree_method="hist",
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
            eval_metric="logloss", random_state=42, n_jobs=-1)).fit(X.loc[train], y_train)
        p_test = model.predict_proba(X.loc[test])[:, 1]
        pred = p_test >= 0.5
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        rows.append({"Days": h, "Model": QUICK, "Precision": precision_score(y_test, pred, zero_division=0),
                     "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred),
                     "AP": average_precision_score(y_test, p_test), "ROC_AUC": roc_auc_score(y_test, p_test),
                     "Brier": brier_score_loss(y_test, p_test), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                     "Threshold": 0.5})
        bundle["risk"][h] = {"models": {QUICK: ("report", model)}, "weights": np.array([1.0]),
                             "calibration": (1.0, 0.0), "threshold": 0.5}
        bundle["demand"][h] = report_pipeline(X, XGBRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
            tree_method="hist", random_state=42, n_jobs=-1)).fit(X.loc[train], demand_target[train])
    return bundle, pd.DataFrame(rows).round(4)


@st.cache_resource(show_spinner="Model...")
def load_models():
    error = None
    if os.path.exists(V8_PATH):
        try:
            return joblib.load(V8_PATH), read_csv(f"{V8_DIR}/04_comparison.csv"), False, None
        except Exception as e:
            error = str(e)
    bundle, table = train_quick()
    return bundle, table, True, error


@st.cache_resource(show_spinner="...")
def all_features():
    return (*v8_features(load_data()), report_features(load_data()))


sigmoid = lambda z: 1 / (1 + np.exp(-z))
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def predict(frames, model_name):
    """frames = (base, wide, report). Dönen: {süre: (risk dizisi, eşik, talep dizisi veya None)}"""
    out = {}
    sets = {"base": frames[0], "wide": frames[1], "report": frames[2]}
    previous = None
    for h in ALL_HORIZONS:
        part = v8_bundle["risk"][h]
        raw = {n: m.predict_proba(sets[kind])[:, 1] for n, (kind, m) in part["models"].items()}
        if model_name == "V8":
            a, b = part["calibration"]
            risk = sigmoid(a * logit(np.column_stack(list(raw.values())) @ part["weights"]) + b)
            if previous is not None:  # uzun süre, kısa süreden daha az riskli olamaz
                risk = np.maximum(risk, previous)
            previous = risk
            threshold = part.get("threshold", 0.25)
        else:
            risk = raw[model_name]
            saved = comparison_v8
            match = saved[(saved["Days"] == h) & (saved["Model"] == model_name)] if saved is not None else []
            threshold = float(match["Threshold"].iloc[0]) if len(match) else 0.25
        demand = np.clip(v8_bundle["demand"][h].predict(frames[2] if quick else frames[1]), 0, None)
        out[h] = (risk, threshold, demand)
    return out


@st.cache_resource(show_spinner="...", max_entries=12)
def predict_date(day, model_name):
    df = load_data()
    index = df.index[df["Date"] == day]
    return index, predict(tuple(f.loc[index] for f in all_features()), model_name)


@st.cache_resource(max_entries=1)
def actual_outcomes():
    df = load_data()
    g = df.groupby(KEYS)["Out_Of_Stock_Flag"]
    out = {}
    for h in ALL_HORIZONS:
        shifted = pd.concat([g.shift(-k) for k in range(1, h + 1)], axis=1)
        out[h] = shifted.max(axis=1).where(shifted.notna().all(axis=1))
    return out


def read_csv(path):
    return pd.read_csv(path) if os.path.exists(path) else None


# ---------------- arayüz yardımcıları ----------------
_, lang_col = st.columns([8, 2])
english = lang_col.radio("Dil / Language", ["Türkçe", "English"], horizontal=True,
                         key="lang", label_visibility="collapsed") == "English"


def T(tr, en):
    return en if english else tr


def num(value, digits=2):
    text = f"{value:,.{digits}f}"
    return text if english else text.replace(",", "§").replace(".", ",").replace("§", ".")


def pct(p, digits=2):
    return f"{num(p * 100, digits)}%" if english else f"%{num(p * 100, digits)}"


def level(p, threshold):
    if p >= 0.70:
        return T("Yüksek", "High"), "#c9404d"
    if p >= 0.30:
        return T("Orta", "Medium"), "#d97706"
    return T("Düşük", "Low"), "#15803d"


def ring(p, color):
    length = 2 * math.pi * 52
    return (f'<svg width="140" height="140" viewBox="0 0 130 130">'
            f'<circle cx="65" cy="65" r="52" fill="none" stroke="#eef2f6" stroke-width="11"/>'
            f'<circle cx="65" cy="65" r="52" fill="none" stroke="{color}" stroke-width="11" '
            f'stroke-dasharray="{p * length:.1f} {length:.1f}" transform="rotate(-90 65 65)"/>'
            f'<text x="65" y="66" text-anchor="middle" font-size="21" font-weight="800" fill="#12344d">{pct(p)}</text>'
            f'<text x="65" y="84" text-anchor="middle" font-size="9" fill="#64748b">{T("ML RİSKİ", "ML RISK")}</text></svg>')


# ---------------- yükleme ----------------
try:
    df = load_data()
    v8_bundle, comparison_v8, quick, v8_error = load_models()
except Exception as e:
    st.error(T(f"Yükleme hatası: {e}", f"Loading error: {e}"))
    st.stop()

pairs = df.groupby(KEYS).ngroups

score_pill = T("Risk modeli", "Risk model")
if comparison_v8 is not None:
    main = comparison_v8[(comparison_v8["Days"] == 7) & (comparison_v8["Model"] == (QUICK if quick else "V8 ensemble"))].iloc[0]
    name = "XGBoost" if quick else "V8"
    score_pill = f"{name} · " + T(f"7 gün F1 {num(main['F1'], 3)}", f"7-day F1 {num(main['F1'], 3)}")

st.markdown(f"""<div class="head"><h1>📦 StokAI · {T("Stokta Tükenme Riski Tahmin Paneli", "Stockout Risk Prediction Dashboard")}</h1>
<div><span class="pill">{num(len(df), 0)} {T("kayıt", "records")} · {pairs} {T("çift", "pairs")}</span>
<span class="pill">{T("Risk ve talep", "Risk and demand")}</span><span class="pill">{score_pill}</span></div></div>""",
            unsafe_allow_html=True)

pages = [T("1. Ürün Risk Tahmini", "1. Product Risk"), T("2. Model Karşılaştırması", "2. Model Comparison"),
         T("3. Veri Seti ve Sızıntı", "3. Data and Leakage"), T("4. Sistem Genel Bakış", "4. System Overview"),
         T("Toplu risk listesi", "Full risk list"), T("Tahmin hataları", "Prediction errors")]
page = pages.index(st.radio("page", pages, horizontal=True, label_visibility="collapsed", key=f"page_{english}"))

if quick and page in (0, 1, 4, 5):
    st.caption(T("Model: XGBoost, Final_Report.ipynb ile aynı özellikler, ayarlar ve tarih bölünmesi.",
                 "Model: XGBoost, with the same features, settings and date split as Final_Report.ipynb."))
if v8_error:
    st.warning(T(f"V8 modeli yüklenemedi: {v8_error}", f"V8 model could not be loaded: {v8_error}"))

horizons = ALL_HORIZONS


def model_picker():
    if quick:
        return "V8"
    names = ["V8"] + list(v8_bundle["risk"][7]["models"])
    return st.radio(T("Risk modeli", "Risk model"), names, horizontal=True, key="model",
                    format_func=lambda n: T("V8 birleşik", "V8 ensemble") if n == "V8" else n)


def day_picker():
    last, first = df["Date"].max().date(), df["Date"].min().date() + pd.Timedelta(days=28)
    day = st.date_input(T("Gün sonu", "Closing date"), value=last, min_value=first, max_value=last,
                        format="DD.MM.YYYY", key="day")
    if pd.Timestamp(day) < TEST_START:
        st.caption(T("Bu tarih model eğitim/ayar döneminde.", "This date is in the training/tuning period."))
    return pd.Timestamp(day)


def horizon_picker():
    default = horizons.index(7) if 7 in horizons else 0
    return st.radio(T("Tahmin süresi (gün)", "Forecast period (days)"), horizons, index=default,
                    horizontal=True, key="horizon")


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


# ===================== 1. ÜRÜN RİSK TAHMİNİ =====================
if page == 0:
    model_name = model_picker()
    left, right = st.columns([3, 8], gap="large")

    with left:
        with st.container(border=True):
            st.markdown(T("**ÜRÜN SEÇİCİ**", "**PRODUCT PICKER**"))
            search = st.text_input(T("Ürün ara", "Search"), placeholder=T("Ürün adı ara…", "Search product name…"),
                                   label_visibility="collapsed", key="search")
            everything = T("Tümü", "All")
            store = st.selectbox(T("Mağaza", "Store"), [everything] + sorted(df["Store_ID"].unique()), key=f"store_{english}")
            category = st.selectbox(T("Kategori", "Category"), [everything] + sorted(df["Category"].unique()), key=f"cat_{english}")
            day = day_picker()
            horizon = horizon_picker()
            index, results = predict_date(day, model_name)
            latest = df.loc[index]
            risk, threshold, _ = results[horizon]
            risk = pd.Series(risk, index=index)

            items = latest
            if store != everything:
                items = items[items["Store_ID"] == store]
            if category != everything:
                items = items[items["Category"] == category]
            items = items[items["Product_Name"].str.contains(search, case=False, regex=False)]
            items = items.sort_values(["Product_Name", "Store_ID"], key=lambda s: s.str.lower())
            st.caption(f"{items['Product_ID'].nunique()} {T('ürün', 'products')} • {len(items)} {T('mağaza kaydı', 'store records')}")

            keys = [f"{a}|{b}" for a, b in zip(items["Store_ID"], items["Product_ID"])]
            if keys and st.session_state.get("selected") not in keys:
                st.session_state["selected"] = keys[0]
            with st.container(height=560):
                for key, (i, item) in zip(keys, items.iterrows()):
                    active = st.session_state.get("selected") == key
                    st.button(
                        f"{'▶ ' if active else ''}{item['Product_Name']} · {item['Store_ID'][-2:]}  \n"
                        f"{level(risk[i], threshold)[0]} · {int(item['Closing_Inventory_Units'])} {T('adet', 'units')}",
                        key=f"b_{key}", use_container_width=True, type="primary" if active else "secondary",
                        on_click=st.session_state.__setitem__, args=("selected", key))
            if not keys:
                st.info(T("Eşleşen ürün yok.", "No matching product."))

    with right:
        if keys:
            i = items.index[keys.index(st.session_state["selected"])]
            item = df.loc[i]
            sid, pid = item["Store_ID"], item["Product_ID"]
            frames = all_features()
            rate0 = float(df.loc[(df["Store_ID"] == sid) & (df["Product_ID"] == pid) & (df["Date"] <= day), "Effective_Demand_Units"].tail(7).mean())
            incoming_col = f"incoming_{horizon}"
            has_expiry = not pd.isna(item["Days_To_Expiry"])
            saved = {
                "stock": int(item["Closing_Inventory_Units"]), "rate": round(rate0, 2),
                "lead": int(item["Delivery_Lead_Time_Days"]),
                "rop": int(round(rate0 * item["Delivery_Lead_Time_Days"])),
                "expiry": int(item["Days_To_Expiry"]) if has_expiry else 0, "promo": False, "uplift": 35,
            }
            prefix = f"{sid}_{pid}_{day:%Y%m%d}_"
            val = {k: st.session_state.get(prefix + k, v) for k, v in saved.items()}
            rate = val["rate"] * (1 + val["uplift"] / 100 if val["promo"] else 1)
            changed = (val["stock"] != saved["stock"] or abs(rate - saved["rate"]) > 0.005
                       or (has_expiry and val["expiry"] != saved["expiry"]))

            # senaryo: ürünün geçmişini değiştirip özellikleri yeniden hesapla
            if changed:
                history = df[df["Product_ID"] == pid].copy()
                own = history[(history["Store_ID"] == sid) & (history["Date"] <= day)].index
                if abs(rate - saved["rate"]) > 0.005:
                    for col in ["Effective_Demand_Units", "Actual_Sales_Units"]:
                        series = history[col].astype(float)
                        if saved["rate"] > 0:
                            series.loc[own[-28:]] *= rate / saved["rate"]
                        else:
                            series.loc[own[-28:]] = rate
                        history[col] = series
                history.loc[i, "Closing_Inventory_Units"] = val["stock"]
                # rapor modeli açılış stokunu kullanır: aynı fark ona da uygulanır
                history.loc[i, "Opening_Inventory_Units"] = max(0, item["Opening_Inventory_Units"] + val["stock"] - saved["stock"])
                if has_expiry:
                    history.loc[i, "Days_To_Expiry"] = val["expiry"]
                if val["promo"]:
                    history.loc[i, "Promotion_Active"] = 1
                b, w = v8_features(history)
                b, w = b.loc[[i]].copy(), w.loc[[i]].copy()
                for col in ["Store_ID_code", "Product_ID_code", "Category_code"]:
                    w[col] = frames[1].loc[i, col]
                row_frames = (b, w, report_features(history).loc[[i]])
            else:
                row_frames = tuple(f.loc[[i]] for f in frames)
            scenario = predict(row_frames, model_name)

            table = []
            for h in horizons:
                p, th, demand = scenario[h][0][0], scenario[h][1], scenario[h][2]
                table.append({
                    T("Süre", "Period"): f"{h} {T('gün', 'day')}", T("ML riski", "ML risk"): pct(p),
                    T("Durum", "Status"): level(p, th)[0],
                    T("Talep (adet)", "Demand (units)"): "—" if demand is None else num(demand[0]),
                    T("Teslimatsız açık¹", "Shortage if no delivery¹"): num(max(0, rate * h - val["stock"])),
                })
            p, threshold = scenario[horizon][0][0], scenario[horizon][1]
            status, color = level(p, threshold)
            incoming = float(row_frames[0].loc[i, incoming_col])
            cover = val["stock"] / rate if rate > 0 else None
            demand_h = scenario[horizon][2]

            with st.container(border=True):
                a, b = st.columns([2, 8])
                a.markdown(ring(p, color), unsafe_allow_html=True)
                with b:
                    st.markdown(f"{item['Category']} · {sid} · {day:%d.%m.%Y}")
                    st.subheader(item["Product_Name"])
                    alarm = T("Uyarı", "Alert") if p >= threshold else T("Uyarı yok", "No alert")
                    st.markdown(T(f"{horizon} günlük risk · {status} · {alarm}", f"{horizon}-day risk · {status} · {alarm}"))
                st.caption(T(f"Alarm eşiği {pct(threshold, 1)}. Yüzde bir model tahminidir, kesinlik değildir.",
                             f"Alert threshold {pct(threshold, 1)}. The percentage is a model estimate, not a certainty."))
                st.dataframe(pd.DataFrame(table), use_container_width=True, hide_index=True)
                st.caption(T("¹ Günlük hız × süre − stok, en az sıfır. Model çıktısı değildir.",
                             "¹ Daily rate × days − stock, at least zero. Not a model output."))
                short = rate * horizon - val["stock"]
                if short > 0:
                    st.warning(T(f"Teslimat olmazsa {horizon} günlük sabit hız hesabında {num(short)} adet açık var.",
                                 f"Without delivery, a constant rate leaves a {num(short)} unit shortage over {horizon} days."))
                k = st.columns(3)
                with k[0].container(border=True):
                    st.metric(T("Stok yeterliliği", "Stock cover"), "—" if cover is None else f"{num(cover, 1)} {T('gün', 'days')}")
                with k[1].container(border=True):
                    st.metric(T("Beklenen ikmal (yolda)", "Expected incoming"), f"{num(incoming, 0)} {T('adet', 'units')}")
                with k[2].container(border=True):
                    st.metric(T("Son kullanıma kalan", "Days to expiry"), f"{val['expiry']} {T('gün', 'days')}" if has_expiry else T("Yok", "None"))
                if cover is not None and cover < val["lead"]:
                    st.warning(T(f"Beklenen satışlar {val['lead']} günlük tedarik süresinde stoğu aşar.",
                                 f"Expected sales exceed stock within the {val['lead']}-day lead time."))

            controls, chart = st.columns([1, 1], gap="medium")
            with controls:
                with st.container(border=True):
                    st.markdown(T("**Canlı envanter ayarları**", "**Live inventory settings**"))
                    st.caption(T("Tedarik süresi ve sipariş noktası yalnız planlama içindir.",
                                 "Lead time and reorder point are for planning only."))

                    def slider(label, name, low, high, step):
                        st.slider(label, low, max(high, saved[name]), saved[name], step, key=prefix + name)

                    slider(T("Mevcut stok (adet)", "Current stock (units)"), "stock", 0, 250, 1)
                    slider(T("Ortalama günlük satış / talep", "Average daily sales / demand"), "rate", 0.0, 80.0, 0.01)
                    slider(T("Tedarik süresi (gün)", "Lead time (days)"), "lead", 1, 14, 1)
                    slider(T("Yeniden sipariş noktası", "Reorder point"), "rop", 0, 300, 1)
                    if has_expiry:
                        slider(T("Son kullanıma kalan gün", "Days to expiry"), "expiry", 0, 365, 1)
                    if st.toggle(T("Ek kampanya artışı", "Extra promotion uplift"), key=prefix + "promo"):
                        st.slider(T("Varsayılan artış (%)", "Assumed uplift (%)"), 0, 100, 35, key=prefix + "uplift")

                    def reset():
                        for name in saved:
                            st.session_state.pop(prefix + name, None)

                    st.button(T("Kayıtlı değerlere dön", "Back to saved values"), on_click=reset, use_container_width=True)

            with chart:
                with st.container(border=True):
                    st.markdown(T("**7 günlük tahmini stok seviyesi**", "**7-day projected stock level**"))
                    st.caption(T("Satış hızına göre, teslimatsız • adet", "At the sales rate, no deliveries • units"))
                    dates = [day + pd.Timedelta(days=d) for d in range(8)]
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=dates, y=[max(0, val["stock"] - rate * d) for d in range(8)],
                                             name=T("Kalan stok", "Remaining stock"), line=dict(color="#0284c7")))
                    fig.add_trace(go.Scatter(x=dates, y=[val["rop"]] * 8, name=T("Sipariş noktası", "Reorder point"),
                                             line=dict(color="#f59e0b")))
                    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h"))
                    st.plotly_chart(fig, use_container_width=True)
                    if demand_h is not None:
                        st.metric(T(f"{horizon} günlük tahmini talep", f"{horizon}-day forecast demand"), f"{num(demand_h[0])} {T('adet', 'units')}")
                    st.metric(T("Sabit hızla satış ihtiyacı", "Need at a constant rate"), f"{num(rate * horizon)} {T('adet', 'units')}")
                    st.caption(T("Geçmiş veride anlık simülasyon. Mağazaya bağlanmaz, sipariş göndermez.",
                                 "A simulation on historical data. Not connected to a store; sends no orders."))

            with st.expander(T("Model ve sipariş hesabı nasıl çalışıyor?", "How do the model and order figures work?")):
                st.write(T("Risk yüzdesi modelden gelir. Stok yeterliliği, açık ve grafik basit hesaplardır. "
                           "Beklenen ikmal, geçmiş siparişlerden hesaplanır.",
                           "The risk percentage comes from the model. Stock cover, shortage and the chart are simple "
                           "calculations. Expected incoming stock is estimated from past orders."))

# ===================== 2. MODEL KARŞILAŞTIRMASI =====================
elif page == 1:
    report = [(T("7 gün: sınıflandırma", "7 days: classification"), "results/classification_7d.csv"),
              (T("7 gün: talep tahmini", "7 days: demand forecasting"), "results/regression_7d.csv")]
    for title, path in report:
        frame = read_csv(path)
        if frame is not None:
            st.subheader(title)
            st.dataframe(frame, use_container_width=True, hide_index=True)
    for path in ["results/roc_and_confusion.png", "results/demand_scatter.png"]:
        if os.path.exists(path):
            st.image(path)
    if comparison_v8 is not None:
        st.subheader(T("1, 3, 7 ve 15 günlük test sonuçları", "1, 3, 7 and 15 day test results"))
        st.dataframe(comparison_v8, use_container_width=True, hide_index=True)
        st.plotly_chart(px.bar(comparison_v8, x="Days", y="F1", color="Model", barmode="group"), use_container_width=True)
        st.subheader(T("Karışıklık matrisleri", "Confusion matrices"))
        chosen = comparison_v8[comparison_v8["Model"] == (QUICK if quick else "V8 ensemble")]
        for col, (_, r) in zip(st.columns(len(chosen)), chosen.iterrows()):
            col.markdown(f"**{int(r['Days'])} {T('gün', 'day')}**")
            col.dataframe(pd.DataFrame(
                [[int(r["TN"]), int(r["FP"])], [int(r["FN"]), int(r["TP"])]],
                index=[T("Gerçek: yok", "Actual: no"), T("Gerçek: var", "Actual: yes")],
                columns=[T("Uyarı yok", "No alert"), T("Uyarı", "Alert")]), use_container_width=True)
        for title, path in [] if quick else [(T("Toplam talep hatası (MAE)", "Total demand error (MAE)"), f"{V8_DIR}/09_demand_mae.csv"),
                            (T("Kategorilere göre (7 gün)", "By category (7 days)"), f"{V8_DIR}/08_by_category_7day.csv")]:
            frame = read_csv(path)
            if frame is not None:
                st.subheader(title)
                st.dataframe(frame, use_container_width=True, hide_index=True)

# ===================== 3. VERİ SETİ VE SIZINTI =====================
elif page == 2:

    st.warning(T("**İlk deneme neden ~%99 çıktı?** Aynı gün modelinde tükenme işareti, o günün talebinin açılış stokunu "
                 "aşmasıyla birebir aynıydı. Yeni modeller yalnızca gün sonunda bilinenlerle geleceği tahmin eder.",
                 "**Why did the first attempt score ~99%?** In the same-day model, the stockout flag was exactly "
                 "'demand is higher than opening stock'. The new models forecast using only what is known at day end."))
    a, b = st.columns(2)
    for col, frame, title in [(a, FEATURE_BEFORE, T("Sütun temizliği öncesi", "Before column cleanup")),
                              (b, FEATURE_AFTER, T("Kimlik sütunları silindikten sonra (hâlâ aynı gün)", "After removing ID columns (still same-day)"))]:
        with col.container(border=True):
            st.subheader(title)
            st.plotly_chart(px.bar(frame.sort_values("Önem"), x="Önem", y="Özellik", orientation="h"), use_container_width=True)
    frame = read_csv("outputs/07_clean_model_comparison.csv")
    if frame is not None:
        with st.expander(T("İlk denemenin sonuçları (aynı gün bilgisi içerir)", "First attempt results (include same-day information)")):
            st.dataframe(frame, use_container_width=True, hide_index=True)

# ===================== 4. SİSTEM GENEL BAKIŞ =====================
elif page == 3:
    steps = [
        (T("1. Veri", "1. Data"), T("Sentetik süpermarket envanteri, tarih ve kategori temizliği", "Synthetic supermarket inventory; dates and categories cleaned")),
        (T("2. Hedef", "2. Target"), T("Sonraki günlerde en az bir stok açığı", "At least one stockout in the coming days")),
        (T("3. Özellikler", "3. Features"), T("Satış geçmişi, stok, sipariş ve teslimat", "Sales history, stock, orders and receipts")),
        (T("4. Eğitim", "4. Training"), T("Zamana göre eğitim, doğrulama ve test", "Chronological train, validation and test")),
        (T("5. Panel", "5. Dashboard"), T("Risk, senaryo, toplu liste ve hata inceleme", "Risk, scenarios, full list and error review")),
    ]
    for col, (title, text) in zip(st.columns(5), steps):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(text)

# ===================== TOPLU RİSK LİSTESİ =====================
elif page == 4:
    model_name = model_picker()
    a, b = st.columns(2)
    with a:
        day = day_picker()
    with b:
        horizon = horizon_picker()
    index, results = predict_date(day, model_name)
    risk, threshold, demand = results[horizon]
    listing = df.loc[index, ["Store_ID", "Product_Name", "Category", "Closing_Inventory_Units"]].copy()
    listing["Risk (%)"] = (risk * 100).round(2)
    listing[T("Durum", "Status")] = [level(p, threshold)[0] for p in risk]
    if demand is not None:
        listing[T("Tahmini talep", "Forecast demand")] = demand.round(1)
    listing = listing.sort_values("Risk (%)", ascending=False)
    st.dataframe(listing, use_container_width=True, hide_index=True, height=600)
    st.download_button(T("CSV indir", "Download CSV"), listing.to_csv(index=False).encode("utf-8-sig"),
                       f"risk_{day:%Y%m%d}_{horizon}.csv", "text/csv")

# ===================== TAHMİN HATALARI =====================
else:
    model_name = model_picker()
    horizon = horizon_picker()
    last_possible = (df["Date"].max() - pd.Timedelta(days=horizon)).date()
    day = pd.Timestamp(st.date_input(T("Gün sonu", "Closing date"), value=last_possible, min_value=TEST_START.date(),
                                     max_value=last_possible, format="DD.MM.YYYY", key=f"error_day_{horizon}"))
    index, results = predict_date(day, model_name)
    risk, threshold, _ = results[horizon]
    actual = actual_outcomes()[horizon].loc[index].to_numpy() == 1
    alert = risk >= threshold
    k = st.columns(3)
    k[0].metric(T("Doğru uyarı", "Correct alerts"), int((alert & actual).sum()))
    k[1].metric(T("Yanlış uyarı", "False alerts"), int((alert & ~actual).sum()))
    k[2].metric(T("Kaçırılan", "Missed"), int((~alert & actual).sum()))
    wrong = df.loc[index, ["Store_ID", "Product_Name", "Category", "Closing_Inventory_Units"]].copy()
    wrong["Risk (%)"] = (risk * 100).round(2)
    wrong[T("Hata", "Error")] = np.where(alert & ~actual, T("Yanlış uyarı", "False alert"),
                                         np.where(~alert & actual, T("Kaçırılan", "Missed"), ""))
    st.dataframe(wrong[wrong[T("Hata", "Error")] != ""].sort_values("Risk (%)", ascending=False),
                 use_container_width=True, hide_index=True)
