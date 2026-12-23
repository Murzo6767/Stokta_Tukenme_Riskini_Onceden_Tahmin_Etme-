# StokAI: Stokta Tükenme Tahmin Paneli / Stockout Risk Dashboard

**Canlı panel / Live app:** https://stockoutrisktahmin.streamlit.app

Panel, `models/xgboost_clean.pkl` ile **aynı gün** stokta tükenme tespiti yapar (F1 0.9859, ROC-AUC 1.0000).
The dashboard uses `models/xgboost_clean.pkl` for **same-day** stockout detection. It does not warn in advance.

## Veri / Data
[Supermarket Inventory and Demand (Synthetic)](https://www.kaggle.com/datasets/sarahbrookly/supermarket-inventory-and-demand-synthetic): 100,000 rows, 4 stores, 100 products, 2025-01-01 to 2025-09-07.

## Sınırlamalar / Limitations
- The data is synthetic.
- The high scores come from same-day information: in this data a stockout equals "demand > opening stock".
- The model was not trained on products without an expiry date.
- A separate 3-day forecasting experiment (`Tahmin_Modeli.ipynb`) scored PR-AUC 0.33 and ROC-AUC 0.78.

## Dosyalar / Files
- `app.py`: Streamlit dashboard
- `Tahmin_Modeli.ipynb`: 3-day forecasting experiment
- `Stokta_Tukenme_Riskini_Onceden_Tahmin_Etme.ipynb`: first experiments
- `inventory_management.csv`, `models/`, `outputs/`

## Çalıştırma / Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
Python 3.12 is recommended.
