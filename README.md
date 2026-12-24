# Stockout Risk Prediction & Demand Forecasting

Muruts Tsegu Gebretsadik · Mert Balaban, Karabük University

- **Report notebook:** [Final_Report.ipynb](Final_Report.ipynb) · [open in Colab](https://colab.research.google.com/github/Murzo6767/Stokta_Tukenme_Riskini_Onceden_Tahmin_Etme-/blob/main/Final_Report.ipynb) then **Runtime → Run all**
- **Dashboard:** https://stockoutrisktahmin.streamlit.app
- **Data:** `inventory_management.csv` (synthetic, 100,000 rows, 4 stores, 100 products)

## Method
Features use only what is known at the end of day t. Targets are the next 1, 3, 7 and 15 days.
Chronological 80/20 split with a gap as long as the forecast period. Products without an expiry date are not used in training.

## Results
The notebook saves its tables and predictions in `results/`. The dashboard reads those files and shows each prediction next to what actually happened; it does not train models itself.

The other notebooks are earlier experiments and are not the source of the report's results.
