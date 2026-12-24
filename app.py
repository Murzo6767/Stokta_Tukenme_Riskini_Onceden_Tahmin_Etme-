# Panel, Final_Report.ipynb'nin Colab'da ürettiği results/ dosyalarını gösterir. Burada model eğitilmez.
import math
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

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

KEYS = ["Store_ID", "Product_ID"]
HORIZONS = [1, 3, 7, 15]
ALERT = 0.5  # rapordaki karar eşiği


# ---------------- veri ----------------
def read_csv(path):
    return pd.read_csv(path) if os.path.exists(path) else None


@st.cache_data(show_spinner="CSV...")
def load_data():
    """Kayıtlı tahminler + aynı günün envanter bilgisi."""
    df = pd.read_csv("inventory_management.csv")
    df["Date"] = pd.to_datetime(df["Date"], format="mixed")
    df["Category"] = df["Category"].str.strip().str.title()
    df = df.sort_values(KEYS + ["Date"]).reset_index(drop=True)

    # daha önce verilmiş ve 1..h gün içinde gelecek siparişler
    g = df.groupby(KEYS)
    for h in HORIZONS:
        total = pd.Series(0.0, index=df.index)
        for age in range(5):  # veride en uzun tedarik süresi 4 gün
            due = g["Delivery_Lead_Time_Days"].shift(age) - age
            total += g["Reorder_Quantity_Units"].shift(age).where((due >= 1) & (due <= h), 0).fillna(0)
        df[f"incoming_{h}"] = total
    df["rate"] = g["Effective_Demand_Units"].transform(lambda s: s.rolling(7, min_periods=1).mean())

    pred = pd.read_csv("results/predictions.csv")
    pred["Date"] = pd.to_datetime(pred["Date"])
    info = df[["Date", *KEYS, "Category", "Opening_Inventory_Units", "Closing_Inventory_Units",
               "Delivery_Lead_Time_Days", "Days_To_Expiry", "rate"] + [f"incoming_{h}" for h in HORIZONS]]
    return pred.merge(info, on=["Date", *KEYS], how="left"), len(df), df.groupby(KEYS).ngroups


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


def level(p):
    if p >= 0.70:
        return T("Yüksek", "High"), "#c9404d"
    if p >= 0.30:
        return T("Orta", "Medium"), "#d97706"
    return T("Düşük", "Low"), "#15803d"


def happened(value):
    if pd.isna(value):
        return T("Henüz bilinmiyor", "Not known yet")
    return T("Tükendi", "Stockout") if value == 1 else T("Tükenmedi", "No stockout")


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
    data, record_count, pair_count = load_data()
    by_day = read_csv("results/classification_all_days.csv")
except Exception as e:
    st.error(T(f"Yükleme hatası: {e}", f"Loading error: {e}"))
    st.stop()

first_day, last_day = data["Date"].min().date(), data["Date"].max().date()
# varsayılan tarih: 15 günlük gerçek sonucun da bilindiği son gün
full_day = data.loc[data["actual_stockout_15"].notna(), "Date"].max().date()

score = by_day[(by_day["Days"] == 7) & (by_day["Model"] == "XGBoost")].iloc[0]
st.markdown(f"""<div class="head"><h1>📦 StokAI · {T("Stokta Tükenme Riski Tahmin Paneli", "Stockout Risk Prediction Dashboard")}</h1>
<div><span class="pill">{num(record_count, 0)} {T("kayıt", "records")} · {pair_count} {T("çift", "pairs")}</span>
<span class="pill">{T("Risk ve talep", "Risk and demand")}</span>
<span class="pill">XGBoost · {T(f"7 gün F1 {num(score['F1'], 3)}", f"7-day F1 {num(score['F1'], 3)}")}</span></div></div>""",
            unsafe_allow_html=True)

pages = [T("1. Ürün Risk Tahmini", "1. Product Risk"), T("2. Model Karşılaştırması", "2. Model Comparison"),
         T("3. Veri Seti ve Sızıntı", "3. Data and Leakage"), T("4. Sistem Genel Bakış", "4. System Overview"),
         T("Toplu risk listesi", "Full risk list"), T("Tahmin hataları", "Prediction errors")]
page = pages.index(st.radio("page", pages, horizontal=True, label_visibility="collapsed", key=f"page_{english}"))


def day_picker(key="day", default=full_day, latest=last_day):
    day = st.date_input(T("Gün sonu", "Closing date"), value=default, min_value=first_day, max_value=latest,
                        format="DD.MM.YYYY", key=key)
    return pd.Timestamp(day)


def horizon_picker():
    return st.radio(T("Tahmin süresi (gün)", "Forecast period (days)"), HORIZONS, index=2,
                    horizontal=True, key="horizon")


# ===================== 1. ÜRÜN RİSK TAHMİNİ =====================
if page == 0:
    left, right = st.columns([3, 8], gap="large")

    with left:
        with st.container(border=True):
            st.markdown(T("**ÜRÜN SEÇİCİ**", "**PRODUCT PICKER**"))
            search = st.text_input(T("Ürün ara", "Search"), placeholder=T("Ürün adı ara…", "Search product name…"),
                                   label_visibility="collapsed", key="search")
            everything = T("Tümü", "All")
            store = st.selectbox(T("Mağaza", "Store"), [everything] + sorted(data["Store_ID"].unique()), key=f"store_{english}")
            category = st.selectbox(T("Kategori", "Category"), [everything] + sorted(data["Category"].unique()), key=f"cat_{english}")
            day = day_picker()
            horizon = horizon_picker()

            items = data[data["Date"] == day]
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
                for key, (_, row) in zip(keys, items.iterrows()):
                    active = st.session_state.get("selected") == key
                    st.button(
                        f"{'▶ ' if active else ''}{row['Product_Name']} · {row['Store_ID'][-2:]}  \n"
                        f"{level(row[f'risk_{horizon}'])[0]} · {int(row['Closing_Inventory_Units'])} {T('adet', 'units')}",
                        key=f"b_{key}", use_container_width=True, type="primary" if active else "secondary",
                        on_click=st.session_state.__setitem__, args=("selected", key))
            if not keys:
                st.info(T("Eşleşen ürün yok.", "No matching product."))

    with right:
        if keys:
            item = items.iloc[keys.index(st.session_state["selected"])]
            p = item[f"risk_{horizon}"]
            status, color = level(p)
            actual = item[f"actual_stockout_{horizon}"]

            table = []
            for h in HORIZONS:
                sales = item[f"actual_sales_{h}"]
                table.append({
                    T("Süre", "Period"): f"{h} {T('gün', 'day')}",
                    T("Tahmini risk", "Predicted risk"): pct(item[f"risk_{h}"]),
                    T("Durum", "Status"): {"#c9404d": "🔴 ", "#d97706": "🟠 ", "#15803d": "🟢 "}[level(item[f"risk_{h}"])[1]]
                    + level(item[f"risk_{h}"])[0],
                    T("Gerçekte", "What happened"): happened(item[f"actual_stockout_{h}"]),
                    T("Tahmini satış", "Predicted sales"): num(item[f"demand_{h}"]),
                    T("Gerçek satış", "Actual sales"): "—" if pd.isna(sales) else num(sales, 0),
                })

            with st.container(border=True):
                a, b = st.columns([2, 8])
                a.markdown(ring(p, color), unsafe_allow_html=True)
                with b:
                    st.markdown(f"{item['Category']} · {item['Store_ID']} · {day:%d.%m.%Y}")
                    st.subheader(item["Product_Name"])
                    alarm = T("Uyarı", "Alert") if p >= ALERT else T("Uyarı yok", "No alert")
                    st.markdown(T(f"{horizon} günlük risk · {status} · {alarm}", f"{horizon}-day risk · {status} · {alarm}"))
                    st.markdown(T(f"**Gerçekte:** {happened(actual)}", f"**What happened:** {happened(actual)}"))
                st.dataframe(pd.DataFrame(table), use_container_width=True, hide_index=True)
                st.caption(T("Her süre ayrı bir modeldir. Risk bir model puanıdır, kesin olasılık değildir. Uyarı eşiği %50.",
                             "Each period has its own model. The risk is a model score, not an exact probability. Alert threshold 50%."))
                if not item["used_in_training"]:
                    st.info(T("Bu ürün son kullanma tarihi olmadığı için eğitimde kullanılmadı; tahmini daha az güvenilirdir.",
                              "This product has no expiry date and was not used in training, so its prediction is less reliable."))
                has_expiry = not pd.isna(item["Days_To_Expiry"])
                rate0 = round(float(item["rate"]), 2)
                k = st.columns(3)
                with k[0].container(border=True):
                    st.metric(T("Stok yeterliliği", "Stock cover"),
                              "—" if rate0 <= 0 else f"{num(item['Closing_Inventory_Units'] / rate0, 1)} {T('gün', 'days')}")
                with k[1].container(border=True):
                    st.metric(T("Beklenen ikmal (yolda)", "Expected incoming"), f"{num(item[f'incoming_{horizon}'], 0)} {T('adet', 'units')}")
                with k[2].container(border=True):
                    st.metric(T("Son kullanıma kalan", "Days to expiry"),
                              f"{int(item['Days_To_Expiry'])} {T('gün', 'days')}" if has_expiry else T("Yok", "None"))

            with st.container(border=True):
                st.markdown(T("**Tahmini ve gerçek satış (adet)**", "**Predicted vs actual sales (units)**"))
                periods = [f"{h} {T('gün', 'day')}" for h in HORIZONS]
                sales_fig = go.Figure()
                for label, column, shade in [(T("Tahmin", "Predicted"), "demand", "#0284c7"),
                                             (T("Gerçek", "Actual"), "actual_sales", "#94a3b8")]:
                    values = [None if pd.isna(item[f"{column}_{h}"]) else float(item[f"{column}_{h}"]) for h in HORIZONS]
                    sales_fig.add_trace(go.Bar(x=periods, y=values, name=label, marker_color=shade,
                                               text=["" if v is None else f"{v:.0f}" for v in values],
                                               textposition="outside"))
                sales_fig.update_layout(height=300, barmode="group", margin=dict(l=10, r=10, t=30, b=10),
                                        legend=dict(orientation="h", y=1.15))
                st.plotly_chart(sales_fig, use_container_width=True)

            prefix = f"{item['Store_ID']}_{item['Product_ID']}_{day:%Y%m%d}_"
            saved = {"stock": int(item["Closing_Inventory_Units"]), "rate": rate0,
                     "lead": int(item["Delivery_Lead_Time_Days"]),
                     "rop": int(round(rate0 * item["Delivery_Lead_Time_Days"]))}
            controls, chart = st.columns([1, 1], gap="medium")
            with controls:
                with st.container(border=True):
                    st.markdown(T("**Envanter planlama**", "**Inventory planning**"))
                    st.caption(T("Yalnız grafiği ve açık hesabını değiştirir; model tahmini değişmez.",
                                 "Changes only the chart and shortage figures, not the model prediction."))

                    def slider(label, name, low, high, step):
                        return st.slider(label, low, max(high, saved[name]), saved[name], step, key=prefix + name)

                    slider(T("Mevcut stok (adet)", "Current stock (units)"), "stock", 0, 250, 1)
                    slider(T("Ortalama günlük talep", "Average daily demand"), "rate", 0.0, 80.0, 0.01)
                    slider(T("Tedarik süresi (gün)", "Lead time (days)"), "lead", 1, 14, 1)
                    slider(T("Yeniden sipariş noktası", "Reorder point"), "rop", 0, 300, 1)

                    def reset():
                        for name in saved:
                            st.session_state.pop(prefix + name, None)

                    st.button(T("Kayıtlı değerlere dön", "Back to saved values"), on_click=reset, use_container_width=True)
            val = {k_: st.session_state.get(prefix + k_, v) for k_, v in saved.items()}

            with chart:
                with st.container(border=True):
                    st.markdown(T("**7 günlük basit stok hesabı**", "**Simple 7-day stock calculation**"))
                    dates = [day + pd.Timedelta(days=d) for d in range(8)]
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=dates, y=[max(0, val["stock"] - val["rate"] * d) for d in range(8)],
                                             name=T("Kalan stok", "Remaining stock"), line=dict(color="#0284c7")))
                    fig.add_trace(go.Scatter(x=dates, y=[val["rop"]] * 8, name=T("Sipariş noktası", "Reorder point"),
                                             line=dict(color="#f59e0b")))
                    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h"))
                    st.plotly_chart(fig, use_container_width=True)
                    short = max(0, val["rate"] * horizon - val["stock"])
                    st.metric(T(f"{horizon} günde teslimatsız açık", f"Shortage in {horizon} days without delivery"),
                              f"{num(short)} {T('adet', 'units')}")
                    if val["rate"] > 0 and val["stock"] / val["rate"] < val["lead"]:
                        st.warning(T(f"Stok, {val['lead']} günlük tedarik süresine yetmiyor.",
                                     f"Stock does not last the {val['lead']}-day lead time."))

# ===================== 2. MODEL KARŞILAŞTIRMASI =====================
elif page == 1:
    st.subheader(T("1, 3, 7 ve 15 günlük sınıflandırma sonuçları", "Classification results for 1, 3, 7 and 15 days"))
    days = st.radio(T("Süre (gün)", "Period (days)"), HORIZONS, index=2, horizontal=True, key="compare_days")
    chosen = by_day[by_day["Days"] == days]
    st.dataframe(chosen[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]],
                 use_container_width=True, hide_index=True)
    st.plotly_chart(px.bar(by_day, x="Days", y="F1", color="Model", barmode="group"), use_container_width=True)

    st.subheader(T("XGBoost karışıklık matrisleri", "XGBoost confusion matrices"))
    matrices = by_day[by_day["Model"] == "XGBoost"]
    for col, (_, r) in zip(st.columns(len(matrices)), matrices.iterrows()):
        col.markdown(f"**{int(r['Days'])} {T('gün', 'day')}**")
        col.dataframe(pd.DataFrame(
            [[int(r["TN"]), int(r["FP"])], [int(r["FN"]), int(r["TP"])]],
            index=[T("Gerçek: yok", "Actual: no"), T("Gerçek: var", "Actual: yes")],
            columns=[T("Uyarı yok", "No alert"), T("Uyarı", "Alert")]), use_container_width=True)

    st.subheader(T("Talep tahmini sonuçları", "Demand forecasting results"))
    demand = read_csv("results/regression_all_days.csv")
    if demand is not None:
        st.dataframe(demand[demand["Days"] == days].drop(columns="Days"), use_container_width=True, hide_index=True)
    for path in ["results/roc_and_confusion.png", "results/demand_scatter.png"]:
        if os.path.exists(path):
            st.caption(T("7 günlük grafik", "7-day chart"))
            st.image(path)

# ===================== 3. VERİ SETİ VE SIZINTI =====================
elif page == 2:
    st.warning(T("**İlk deneme neden ~%99 çıktı?** Aynı gün modelinde tükenme işareti, o günün talebinin açılış stokunu "
                 "aşmasıyla birebir aynıydı. Yeni modeller yalnızca gün sonunda bilinenlerle geleceği tahmin eder.",
                 "**Why did the first attempt score ~99%?** In the same-day model, the stockout flag was exactly "
                 "'demand is higher than opening stock'. The new models forecast using only what is known at day end."))
    for path in ["results/class_balance.png", "results/feature_importance.png"]:
        if os.path.exists(path):
            st.image(path)
    first = read_csv("outputs/07_clean_model_comparison.csv")
    if first is not None:
        with st.expander(T("İlk denemenin sonuçları (aynı gün bilgisi içerir)", "First attempt results (include same-day information)")):
            st.dataframe(first, use_container_width=True, hide_index=True)

# ===================== 4. SİSTEM GENEL BAKIŞ =====================
elif page == 3:
    steps = [
        (T("1. Veri", "1. Data"), T("Sentetik süpermarket envanteri", "Synthetic supermarket inventory")),
        (T("2. Hedef", "2. Target"), T("Sonraki 1, 3, 7, 15 günde stok açığı ve satış", "Stockout and sales in the next 1, 3, 7, 15 days")),
        (T("3. Özellikler", "3. Features"), T("Gün sonunda bilinen stok, satış ve sipariş bilgisi", "Stock, sales and order data known at day end")),
        (T("4. Eğitim", "4. Training"), T("Colab'da zamana göre 80/20 bölünme", "Chronological 80/20 split in Colab")),
        (T("5. Panel", "5. Dashboard"), T("Kayıtlı tahminler ve gerçek sonuçlar", "Saved predictions and actual results")),
    ]
    for col, (title, text) in zip(st.columns(5), steps):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(text)

# ===================== TOPLU RİSK LİSTESİ =====================
elif page == 4:
    a, b = st.columns(2)
    with a:
        day = day_picker()
    with b:
        horizon = horizon_picker()
    rows = data[data["Date"] == day].sort_values(f"risk_{horizon}", ascending=False)
    listing = pd.DataFrame({
        T("Mağaza", "Store"): rows["Store_ID"], T("Ürün", "Product"): rows["Product_Name"],
        T("Kategori", "Category"): rows["Category"], T("Stok", "Stock"): rows["Closing_Inventory_Units"],
        "Risk (%)": (rows[f"risk_{horizon}"] * 100).round(2),
        T("Durum", "Status"): [level(p)[0] for p in rows[f"risk_{horizon}"]],
        T("Gerçekte", "What happened"): [happened(v) for v in rows[f"actual_stockout_{horizon}"]],
        T("Tahmini satış", "Predicted sales"): rows[f"demand_{horizon}"].round(1),
        T("Gerçek satış", "Actual sales"): rows[f"actual_sales_{horizon}"],
    })
    st.dataframe(listing, use_container_width=True, hide_index=True, height=600)
    st.download_button(T("CSV indir", "Download CSV"), listing.to_csv(index=False).encode("utf-8-sig"),
                       f"risk_{day:%Y%m%d}_{horizon}.csv", "text/csv")

# ===================== TAHMİN HATALARI =====================
else:
    horizon = horizon_picker()
    last_known = data.loc[data[f"actual_stockout_{horizon}"].notna(), "Date"].max().date()
    day = day_picker(key=f"error_day_{horizon}", default=last_known, latest=last_known)
    rows = data[data["Date"] == day]
    alert = (rows[f"risk_{horizon}"] >= ALERT).to_numpy()
    actual = (rows[f"actual_stockout_{horizon}"] == 1).to_numpy()
    k = st.columns(3)
    k[0].metric(T("Doğru uyarı", "Correct alerts"), int((alert & actual).sum()))
    k[1].metric(T("Yanlış uyarı", "False alerts"), int((alert & ~actual).sum()))
    k[2].metric(T("Kaçırılan", "Missed"), int((~alert & actual).sum()))
    wrong = pd.DataFrame({
        T("Mağaza", "Store"): rows["Store_ID"], T("Ürün", "Product"): rows["Product_Name"],
        "Risk (%)": (rows[f"risk_{horizon}"] * 100).round(2),
        T("Hata", "Error"): np.where(alert & ~actual, T("Yanlış uyarı", "False alert"),
                                     np.where(~alert & actual, T("Kaçırılan", "Missed"), "")),
    })
    st.dataframe(wrong[wrong[T("Hata", "Error")] != ""].sort_values("Risk (%)", ascending=False),
                 use_container_width=True, hide_index=True)
