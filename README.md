# Eksperimen SML - Automated Preprocessing Pipeline (VFM Virtual Flow Metering)

Repository ini berisi eksperimen awal dan script otomatisasi pra-pemrosesan data untuk submission Proyek Akhir Membangun Sistem Machine Learning (Dicoding) menggunakan dataset **VFM (Virtual Flow Metering & Forecasting)**.

## Struktur Repository
```
Eksperimen_SML_Robby/
├── .github/workflows/
│   └── preprocessing.yml          # GitHub Actions workflow untuk otomatisasi preprocessing
├── dataset_raw/
│   └── welltest.csv               # VFM raw time-series dataset (Pressure, Temperature, Flow Rates)
├── preprocessing/
│   ├── Eksperimen_Robby.ipynb     # Notebook eksplorasi (EDA & Data Preprocessing VFM)
│   ├── automate_Robby.py          # Script otomatisasi preprocessing VFM
│   └── dataset_processed.csv      # Dataset hasil preprocessing & feature engineering
├── requirements.txt               # Dependensi Python untuk CI/CD Actions
└── README.md
```

## Cara Menjalankan Preprocessing
```bash
python preprocessing/automate_Robby.py
```
