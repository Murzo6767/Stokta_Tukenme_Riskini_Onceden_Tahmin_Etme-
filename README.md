# StokAI — Stokta Tükenme Riski ve Talep Tahmini Paneli

## Streamlit Uygulama Bağlantısı

* **Canlı Panel:** `https://YOUR-STREAMLIT-APP-URL.streamlit.app`

## Veri Seti Kaynağı

* **Kaggle Veri Seti:** [Supermarket Inventory and Demand (Synthetic)](https://www.kaggle.com/datasets/sarahbrookly/supermarket-inventory-and-demand-synthetic)

## Klasör Yapısı

```text
├── app.py
├── requirements.txt
├── README.md
├── Stokta\_Tukenme\_Riskini\_Onceden\_Tahmin\_Etme.ipynb
├── data/
│   └── inventory\_management.csv
└── models/
    ├── best\_demand\_regressor.pkl
    ├── decision\_tree.pkl
    ├── logistic\_regression.pkl
    ├── random\_forest.pkl
    ├── xgboost\_clean.pkl
    ├── xgboost\_default.pkl
    └── xgboost\_tuned.pkl
```

## Google Drive ve Colab ile Test Etme

1. `.zip` dosyasını bilgisayarınızdaki bir klasöre çıkarın.
2. Çıkardığınız klasörü **Google Drive**'ınıza yükleyin.
3. Google Drive'da klasörü açın ve **`Stokta\_Tukenme\_Riskini\_Onceden\_Tahmin\_Etme.ipynb`** dosyasına çift tıklayarak Google Colab'da açın.
4. Hücreleri çalıştırın (veya **Çalışma Zamanı → Tümünü çalıştır** seçeneğini kullanın).

## Yerel Olarak İndirme ve Çalıştırma (Streamlit)

1. `.zip` dosyasını bilgisayarınızdaki bir klasöre çıkarın.
2. Çıkarılan klasörün içinde (`app.py` dosyasının bulunduğu dizinde) bir terminal açın.
3. Gerekli paketleri kurun:

```bash
   pip install -r requirements.txt
   ```

4. Uygulamayı başlatın:

```bash
   streamlit run app.py
   ```

