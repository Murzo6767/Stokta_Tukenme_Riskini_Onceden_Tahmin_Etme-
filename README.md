# StokAI: Stokta Tükenme Tahmin Paneli / Stockout Forecasting Dashboard

**Canlı panel / Live app:** https://stockoutrisktahmin.streamlit.app

Her mağaza ve ürün için **önümüzdeki 3 günde** stokta tükenme olasılığını tahmin eder.
Forecasts, for each store and product, the chance of running out **in the next 3 days**.

## Veri / Data
[Supermarket Inventory and Demand (Synthetic)](https://www.kaggle.com/datasets/sarahbrookly/supermarket-inventory-and-demand-synthetic): 100,000 rows, 4 stores, 100 products, 2025-01-01 to 2025-09-07.

## Sonuçlar / Results (test period from 2025-07-23)

| | Simple rule | XGBoost |
|---|---|---|
| Recall | 41% | 44% |
| Precision | 19% | 31% |
| PR-AUC | 0.18 | 0.33 |
| ROC-AUC | 0.62 | 0.78 |

## Sınırlamalar / Limitations
- The data is synthetic, so results do not show real-shop performance.
- More than half of stockouts are still missed, and about 7 in 10 alarms are false.
- The model is weak on perishable products (9% recall).
- Suggested order and the stock chart are simple formulas, not model outputs.
- The first same-day models scored about 99% because the target equalled "demand > opening stock". They are kept only for comparison.

## Dosyalar / Files
- `app.py`: Streamlit dashboard
- `Tahmin_Modeli.ipynb`: forecasting model (current)
- `Stokta_Tukenme_Riskini_Onceden_Tahmin_Etme.ipynb`: first experiments
- `inventory_management.csv`, `models/`, `outputs/`

## Çalıştırma / Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
Python 3.12 is recommended.
