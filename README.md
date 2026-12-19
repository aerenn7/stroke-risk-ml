# 🩺 İnme (Stroke) Riski Tahmin ve Karar Destek Sistemi

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Canl%C4%B1%20Uygulama-FF4B4B.svg)](https://aerenn7-stroke-risk.streamlit.app/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Tuned-1D3557.svg)](https://xgboost.readthedocs.io/)

**Makine Öğrenmesi Dönem Projesi** kapsamında geliştirilen bu proje, Kaggle **Stroke Prediction Dataset** verilerini kullanarak bireylerin inme (stroke) riskini tahmin eden uçtan uca bir makine öğrenmesi hattı ve **SHAP açıklanabilirliğine sahip Streamlit web uygulaması** sunar.

- **🚀 Canlı Web Uygulaması:** [https://aerenn7-stroke-risk.streamlit.app/](https://aerenn7-stroke-risk.streamlit.app/) *(Uygulama uyku modundaysa ekrandaki **"Yes, get this app back up!"** butonuna tıklayarak ~20 saniyede uyandırabilirsiniz.)*
- **Veri Seti (Kaggle):** [fedesoriano/stroke-prediction-dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)
- **Proje Raporu:** [report/PROJE_RAPORU.md](report/PROJE_RAPORU.md)
- **Keşifçi Analiz & Modelleme Defteri:** [notebooks/01_eda_and_modeling.ipynb](notebooks/01_eda_and_modeling.ipynb)
- **Öğrenci:** Ahmet Eren Karagöz (`1306230001`)

---

## 🎯 Proje Özeti ve Öne Çıkan Özellikler

- **Veri Sızıntısız (Leak-Free) Ön İşleme:** `SimpleImputer(median)`, `RobustScaler` ve `OneHotEncoder` adımları `scikit-learn ColumnTransformer` + `Pipeline` içerisinde yalnızca eğitim katmanlarına uygulanır.
- **Sınıf Dengesizliği Çözümü (19.5:1):** Accuracy tuzağını (Dummy Baseline = %95.11 Accuracy, %0 Recall) aşmak için sınıf ağırlıklandırma (`class_weight`, `scale_pos_weight`), CV-içi `SMOTE` ve Youden's J tabanlı eşik optimizasyonu uygulanmıştır.
- **6 Farklı Algoritma + Hiperparametre Optimizasyonu:** Logistic Regression, Random Forest, XGBoost, LightGBM, SVM (RBF) ve MLP + SMOTE modelleri 5-katlı Stratified Cross-Validation, `GridSearchCV` ve `RandomizedSearchCV` ile karşılaştırılmıştır.
- **Açıklanabilir Yapay Zeka (SHAP):** Hem global özellik önemi hem de web uygulamasında her hasta için kişiselleştirilmiş yerel SHAP açıklaması sunulur.
- **4 Sekmeli Streamlit Web Uygulaması:** Canlı risk tahmini, en iyi 3 optimize modelin (XGBoost, Logistic Regression, Random Forest) anlık yan yana karşılaştırması, interaktif EDA, model karşılaştırma panosu ve metodoloji özeti.

---

## 📊 Model Karşılaştırma Sonuçları

| Model | Hiperparametre Optimizasyonu | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Recall (Duyarlılık) | Specificity | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (En İyi Model)** | RandomizedSearchCV | **0.8405** | **0.8431** | 0.2472 | **0.8200** | 0.7171 | 0.7221 |
| Logistic Regression | GridSearchCV | 0.8392 | 0.8378 | **0.2532** | 0.8000 | 0.6934 | 0.6986 |
| Random Forest | RandomizedSearchCV | 0.8391 | 0.8286 | 0.2274 | **0.8200** | 0.6770 | 0.6840 |
| LightGBM | RandomizedSearchCV | 0.8379 | 0.8337 | 0.2485 | 0.8000 | 0.7407 | 0.7436 |
| SVM (RBF) | Varsayılan | 0.7924 | 0.7887 | 0.1646 | 0.4600 | 0.8539 | 0.8346 |
| MLP + SMOTE | Varsayılan | 0.7383 | 0.7185 | 0.1246 | 0.4400 | 0.7593 | 0.7436 |
| Dummy Baseline | — | 0.5000 | 0.5000 | 0.0489 | 0.0000 | 1.0000 | 0.9511 |

> Hiperparametre optimizasyonu ile **Random Forest (+0.0272)**, **XGBoost (+0.0204)** ve **LightGBM (+0.0127)** CV ROC-AUC skorlarında belirgin iyileşme sağlanmıştır.

### Görsel Özet
| ROC Eğrileri Karşılaştırması | Optimizasyon Öncesi vs Sonrası |
| :---: | :---: |
| ![ROC Eğrileri](report/figures/05_model_comparison_roc.png) | ![Tuning Karşılaştırması](report/figures/07_tuning_before_after.png) |

---

## 📁 Klasör Yapısı

```text
stroke-risk-ml/
├── .streamlit/
│   └── config.toml                # Streamlit klinik arayüz teması
├── app/
│   └── streamlit_app.py           # 4 sekmeli interaktif Streamlit web uygulaması
├── data/
│   └── raw/
│       └── healthcare-dataset-stroke-data.csv
├── models/
│   ├── best_model.joblib          # Eğitilmiş en iyi Pipeline (Tuned XGBoost)
│   ├── eda_summary.json           # EDA özet istatistikleri
│   ├── feature_importance.json    # Global SHAP özellik önemleri
│   └── model_comparison.json      # Tüm model & optimizasyon metrikleri
├── notebooks/
│   └── 01_eda_and_modeling.ipynb  # Adım adım keşifçi analiz ve modelleme defteri
├── report/
│   ├── figures/                   # Rapor ve README için 9 adet yüksek çözünürlüklü grafik
│   └── PROJE_RAPORU.md            # Detaylı akademik proje raporu
├── src/
│   ├── data_loader.py             # Kaggle veri indirme ve yükleme
│   ├── eda.py                     # EDA istatistik ve grafik üretimi
│   ├── preprocessing.py           # Sızıntısız ColumnTransformer ön işleme hattı
│   ├── train_and_evaluate.py      # Eğitim, CV, hiperparametre optimizasyonu ve SHAP
│   └── predict.py                 # Canlı tahmin ve yerel SHAP açıklaması
├── requirements.txt
└── README.md
```

---

## 🚀 Kurulum ve Çalıştırma

### 1. Ortamı Hazırlayın
```bash
git clone https://github.com/aerenn7/stroke-risk-ml.git
cd stroke-risk-ml
python -m venv .venv
```

Windows (PowerShell):
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Web Uygulamasını Başlatın
Eğitilmiş model (`models/best_model.joblib`) repoda hazır olduğundan uygulamayı doğrudan çalıştırabilirsiniz:
```bash
streamlit run app/streamlit_app.py
```

### 3. (Opsiyonel) Tüm Eğitim ve Analiz Sürecini Baştan Çalıştırın
```bash
python -m src.data_loader
python -m src.eda
python -m src.train_and_evaluate
```

---

## ⚠️ Sorumluluk Reddi
Bu uygulama akademik amaçlı geliştirilmiş bir makine öğrenmesi prototipidir. Üretilen risk skorları tıbbi tanı, tedavi veya profesyonel hekim görüşü yerine geçmez.
