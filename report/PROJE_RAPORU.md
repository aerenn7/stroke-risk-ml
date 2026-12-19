# Makine Öğrenmesi ile İnme (Stroke) Riski Tahmini ve Web Tabanlı Karar Destek Sistemi

**Ders:** Makine Öğrenmesi Dönem Projesi  
**Öğretim Üyesi:** Doç. Dr. M. Erdem İsenkul  
**Hazırlayan:** Ahmet Eren Karagöz — 1306230001  
**Tarih:** Aralık 2026  
**Canlı Web Uygulaması:** [https://aerenn7-stroke-risk.streamlit.app/](https://aerenn7-stroke-risk.streamlit.app/)  
**Veri Seti Kaynağı:** [Kaggle — Stroke Prediction Dataset (fedesoriano)](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)

---

## 1. Problem Tanımı ve Veri Seti Seçimi

### 1.1. Problemin Önemi ve Amacı
Dünya Sağlık Örgütü (WHO) verilerine göre inme (stroke), küresel ölçekte önde gelen ölüm ve uzun süreli engellilik nedenlerinden biridir. İnme vakalarının büyük bölümü yüksek tansiyon, yüksek kan şekeri, kalp hastalığı, obezite ve sigara kullanımı gibi erken aşamada tespit edilip yönetilebilecek risk faktörleriyle ilişkilidir.

Bu projenin amacı, bireylerin demografik ve temel klinik verilerini kullanarak **inme riskini ikili sınıflandırma (binary classification)** problemi olarak modellemek, en az üç (bu projede altı) farklı makine öğrenmesi algoritmasını sistematik biçimde karşılaştırmak, hiperparametre optimizasyonu ile genelleme başarımını artırmak ve elde edilen en iyi modeli **SHAP açıklanabilirliği** destekli çalışan bir **Streamlit web uygulamasına** dönüştürmektir.

### 1.2. Veri Seti Özellikleri
Projede Kaggle üzerinde yayımlanan **Stroke Prediction Dataset** kullanılmıştır. Veri seti **5.110 gözlem** ve **12 sütundan** oluşmaktadır (1 kimlik sütunu, 10 bağımsız özellik, 1 hedef değişken):

| Özellik Adı | Veri Tipi | Açıklama | Değer Aralığı / Kategoriler |
| :--- | :--- | :--- | :--- |
| `id` | Sayısal (Kimlik) | Hasta kimlik numarası (model dışı bırakıldı) | 67 – 72.940 |
| `gender` | Kategorik | Cinsiyet | Female (2.994), Male (2.115), Other (1) |
| `age` | Sayısal | Yaş (yıl) | 0.08 – 82.0 (Medyan: 45.0) |
| `hypertension` | İkili (0/1) | Hipertansiyon öyküsü | 0 (4.612), 1 (498) |
| `heart_disease` | İkili (0/1) | Kalp hastalığı öyküsü | 0 (4.834), 1 (276) |
| `ever_married` | Kategorik | Evlilik durumu | Yes (3.353), No (1.757) |
| `work_type` | Kategorik | Çalışma tipi | Private, Self-employed, children, Govt_job, Never_worked |
| `Residence_type` | Kategorik | Yaşam alanı | Urban (2.596), Rural (2.514) |
| `avg_glucose_level` | Sayısal | Ortalama kan glikoz düzeyi (mg/dL) | 55.12 – 271.74 (Medyan: 91.88) |
| `bmi` | Sayısal | Vücut Kitle İndeksi (kg/m²) | 10.3 – 97.6 (Medyan: 28.1, **201 eksik**) |
| `smoking_status` | Kategorik | Sigara kullanımı | never smoked, Unknown, formerly smoked, smokes |
| **`stroke`** *(Hedef)* | İkili (0/1) | İnme geçirip geçirmediği | **0: 4.861 (%95.13), 1: 249 (%4.87)** |

---

## 2. Keşifçi Veri Analizi (EDA) ve Veri Ön İşleme

### 2.1. Temel EDA Bulguları
1. **Şiddetli Sınıf Dengesizliği (19.52 : 1):** Toplam 5.110 kaydın yalnızca **249'u (%4.87)** pozitif (inme var) sınıftır. Bu durum, basit doğruluk (Accuracy) metriğinin yanıltıcı olmasına (**Accuracy Paradox**) yol açmaktadır.

![Hedef Değişken Dağılımı](figures/01_target_distribution.png)

2. **Sayısal Değişkenler ve Klinik Örüntüler:**
   - **Yaş (`age`):** İnme geçiren bireyler belirgin şekilde ileri yaş grubunda (özellikle 60+ yaş) yoğunlaşmaktadır.
   - **Ortalama Glikoz (`avg_glucose_level`):** İki tepeli (bimodal) bir dağılım sergilemektedir; 170 mg/dL üzerindeki diyabetik aralıkta inme yoğunluğu belirgin biçimde artmaktadır. IQR yöntemine göre tespit edilen 627 uç değer (%12.27) ölçüm hatası değil gerçek hiperglisemi vakaları olduğundan silinmemiş, ölçekleme aşamasında aykırı değerlere dayanıklı yöntem seçilmiştir.
   - **Vücut Kitle İndeksi (`bmi`):** 201 gözlemde (%3.93) eksik değer bulunmaktadır.

![Sayısal Özellik Dağılımları](figures/02_numeric_distributions.png)

3. **Kritik Eksik Veri Bulgusu (`bmi` Missingness Pattern):** `bmi` değeri eksik olan hastalarda inme oranı **%19.90** iken, `bmi` değeri bulunanlarda **%4.26**'dır. Bu fark, acil inme tablosuyla başvuran hastaların boy/kilo ölçümlerinin sıklıkla kaydedilememesinden kaynaklanan bir klinik kayıt artefaktıdır. Web uygulamasında kullanıcılar kendi BMI değerlerini gireceği için `bmi_missing` göstergesinin özellik olarak eklenmesi yapay performans artışı ve gerçek hayatta genelleme kaybı yaratacaktır; bu nedenle eksik göstergesi modele dahil edilmemiştir.

4. **Kategorik ve İkili Risk Faktörleri:** Kalp hastalığı olanlarda inme oranı **%17.03** (olmayanlarda %4.18), hipertansiyonu olanlarda ise **%13.25** (olmayanlarda %3.97) olarak gözlenmiştir.

![Kategorik İnme Oranları](figures/03_categorical_stroke_rates.png)

![Korelasyon Matrisi](figures/04_correlation_heatmap.png)

### 2.2. Veri Ön İşleme ve Veri Sızıntısı (Data Leakage) Önleme Stratejisi
Tüm ön işleme adımları [src/preprocessing.py](../src/preprocessing.py) modülünde tasarlanmıştır:
1. **Kimlik Sütunu Çıkarımı:** Tahmin gücü olmayan `id` sütunu çıkarılmıştır.
2. **Nadir Sınıf Temizliği:** `gender == 'Other'` değerine sahip tekil kayıt (1/5.110, `stroke=0`) çapraz doğrulama katmanlarında tek örneklik kategori dengesizliği oluşturmaması için çıkarılmıştır (kalan veri: **5.109 gözlem**).
3. **Stratified Train-Test Split (%80 / %20):** Sınıf oranını (%4.87) hem eğitim (**4.087 gözlem, 199 inme**) hem test (**1.022 gözlem, 50 inme**) setinde korumak için katmanlı bölme uygulanmıştır (`random_state=42`).
4. **Sızıntısız `ColumnTransformer` + `Pipeline` Mimarisi:**
   - **Sayısal sütunlar (`age`, `avg_glucose_level`, `bmi`):** `SimpleImputer(strategy="median")` + `RobustScaler()` (çeyrekler arası aralığı kullandığı için yüksek glikoz/BMI uç değerlerinden etkilenmeden ölçekleme yapar).
   - **Kategorik sütunlar (`gender`, `ever_married`, `work_type`, `Residence_type`, `smoking_status`):** `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
   - **İkili sütunlar (`hypertension`, `heart_disease`):** Doğrudan aktarım.
   - Tüm `fit` işlemleri **yalnızca eğitim katmanlarında** yapılmış, doğrulama ve test setlerine yalnızca `transform` uygulanmıştır.

---

## 3. Model Geliştirme ve Sınıf Dengesizliği Yaklaşımları

Farklı algoritma ailelerinin temsil edilmesi amacıyla **6 farklı makine öğrenmesi modeli** ve karşılaştırma referansı olarak **1 Dummy Baseline** geliştirilmiştir:

1. **Dummy Baseline (`most_frequent`):** Tüm gözlemleri çoğunluk sınıfı (0) tahmin eder; Accuracy tuzağını kanıtlamak için referans noktasıdır.
2. **Logistic Regression (`class_weight='balanced'`):** Doğrusal, hızlı ve yüksek yorumlanabilirliğe sahip olasılıksal temel model.
3. **Random Forest (`class_weight='balanced'`):** Bagging tabanlı karar ağacı topluluğu.
4. **XGBoost (`scale_pos_weight`):** Derinlik odaklı gradient boosting topluluğu (L1/L2 düzenlileştirme destekli).
5. **LightGBM (`class_weight='balanced'`):** Yaprak odaklı (leaf-wise) hızlı gradient boosting modeli.
6. **SVM — RBF Kernel (`class_weight='balanced'`, `probability=True`):** Çekirdek tabanlı doğrusal olmayan sınır sınıflandırıcısı.
7. **MLP + SMOTE (`imblearn.pipeline.Pipeline`):** Çok katmanlı yapay sinir ağı; sınıf dengesizliğini gidermek için **SMOTE** sentetik azınlık örneklemesi **yalnızca CV eğitim katmanları içinde** uygulanarak veri sızıntısı önlenmiştir.

### Varsayılan Parametrelerle 5-Katlı Stratified CV Sonuçları

| Model | 5-Fold CV ROC-AUC (± Std) | Test ROC-AUC | Test Recall (Eşik=0.50) | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| Dummy Baseline | 0.5000 (±0.0000) | 0.5000 | 0.0000 | **0.9511** *(Yanıltıcı!)* |
| **Logistic Regression** | **0.8388 (±0.0196)** | **0.8394** | **0.8000** | 0.7378 |
| LightGBM | 0.8252 (±0.0265) | 0.8048 | 0.3200 | 0.9061 |
| XGBoost | 0.8201 (±0.0334) | 0.8134 | 0.6200 | 0.8229 |
| Random Forest | 0.8119 (±0.0237) | 0.7703 | 0.1000 | 0.9403 |
| SVM (RBF) | 0.7924 (±0.0218) | 0.7887 | 0.0000 | 0.9511 |
| MLP + SMOTE | 0.7383 (±0.0208) | 0.7185 | 0.2800 | 0.8503 |

**Ara Gözlem:** Varsayılan ayarlarla ağaç tabanlı modeller (`Random Forest`, `XGBoost`, `LightGBM`) derin ağaçlar oluşturarak eğitim verisine aşırı uyum (overfitting) göstermiş ve basit doğrusal `Logistic Regression` modelinin gerisinde kalmıştır.

---

## 4. Hiperparametre Optimizasyonu

En yüksek potansiyele sahip 4 algoritma ailesinde **5-katlı Stratified CV** ve `scoring="roc_auc"` hedefiyle hiperparametre optimizasyonu yapılmıştır:

| Model | Arama Yöntemi | Öncesi CV ROC-AUC | Sonrası CV ROC-AUC | Artış ($\Delta$) | En İyi Hiperparametreler |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **XGBoost** | RandomizedSearchCV (30) | 0.8201 | **0.8405** | **+0.0204** | `max_depth=2`, `n_estimators=100`, `learning_rate=0.03`, `min_child_weight=5`, `subsample=0.85`, `scale_pos_weight=9.77`, `reg_lambda=1.0` |
| **Logistic Regression** | GridSearchCV (14) | 0.8388 | 0.8392 | +0.0004 | `C=0.05`, `solver='liblinear'` |
| **Random Forest** | RandomizedSearchCV (25) | 0.8119 | 0.8391 | **+0.0272** | `n_estimators=400`, `max_depth=10`, `min_samples_leaf=15`, `min_samples_split=10`, `max_features=0.5` |
| **LightGBM** | RandomizedSearchCV (30) | 0.8252 | 0.8379 | +0.0127 | `num_leaves=7`, `max_depth=4`, `min_child_samples=30`, `learning_rate=0.01`, `n_estimators=150`, `reg_lambda=10.0` |

![Hiperparametre Optimizasyonu Öncesi ve Sonrası](figures/07_tuning_before_after.png)

**Yorum:** Optimizasyon, özellikle yüksek varyanslı ağaç modellerinde (`Random Forest +0.0272`, `XGBoost +0.0204`, `LightGBM +0.0127`) ağaç derinliğini ve yaprak boyutunu sınırlayarak aşırı öğrenmeyi dramatik biçimde azaltmıştır. `XGBoost`, sığ ağaçlar (`max_depth=2`) ve düşük öğrenme oranı (`learning_rate=0.03`) ile 3. sıradan **1. sıraya** yükselmiştir.

---

## 5. Model Değerlendirme, Karşılaştırma ve SHAP Yorumlaması

### 5.1. Karar Eşiği (Threshold) Optimizasyonu ve Test Seti Sonuçları
Sağlık tarama sistemlerinde hasta bir bireyi kaçırmanın (False Negative) maliyeti, sağlıklı bir bireyi ileri kontrole yönlendirmenin (False Positive) maliyetinden çok daha yüksektir. Test setinden bilgi sızdırmamak için her modelin karar eşiği **yalnızca eğitim seti üzerindeki out-of-fold CV olasılıklarında Youden's J istatistiği** ($J = \text{Recall} + \text{Specificity} - 1$) maksimize edilerek belirlenmiştir.

| Model | Optimize | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Recall (Duyarlılık) | Specificity | Precision | F1-Score | Accuracy | Eşik |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Seçilen)** | Evet | **0.8405** | **0.8431** | 0.2472 | **0.8200** | 0.7171 | 0.1297 | 0.2240 | 0.7221 | 0.410 |
| Logistic Regression | Evet | 0.8392 | 0.8378 | **0.2532** | 0.8000 | 0.6934 | 0.1183 | 0.2062 | 0.6986 | 0.458 |
| Random Forest | Evet | 0.8391 | 0.8286 | 0.2274 | **0.8200** | 0.6770 | 0.1155 | 0.2025 | 0.6840 | 0.365 |
| LightGBM | Evet | 0.8379 | 0.8337 | 0.2485 | 0.8000 | 0.7407 | 0.1370 | 0.2339 | 0.7436 | 0.530 |
| SVM (RBF) | Hayır | 0.7924 | 0.7887 | 0.1646 | 0.4600 | 0.8539 | 0.1394 | 0.2140 | 0.8346 | 0.100 |
| MLP + SMOTE | Hayır | 0.7383 | 0.7185 | 0.1246 | 0.4400 | 0.7593 | 0.0859 | 0.1438 | 0.7436 | 0.100 |
| Dummy Baseline | Hayır | 0.5000 | 0.5000 | 0.0489 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.9511 | 0.500 |

*(Not: Seçilen XGBoost modeli varsayılan 0.50 eşiğinde **%82.49 Accuracy**, **%74.0 Recall**, **%82.92 Specificity** ve **0.2925 F1-Score** elde etmektedir. 0.410 tarama eşiği ise duyarlılığı %82.0'ye çıkararak 50 gerçek inme vakasının 41'ini yakalamaktadır.)*

![ROC Eğrileri Karşılaştırması](figures/05_model_comparison_roc.png)

![Metrikler Karşılaştırması](figures/06_model_comparison_metrics.png)

![En İyi Model Karmaşıklık Matrisi](figures/08_confusion_matrix_best.png)

### 5.2. En İyi Modelin Seçimi ve Genelleme Analizi
En iyi model seçimi, test setine yanlılık oluşturmamak için **yalnızca 5-katlı CV ROC-AUC** metriğine göre yapılmış ve **Tuned XGBoost (CV: 0.8405)** seçilmiştir. Bağımsız test setinde elde edilen **0.8431 ROC-AUC** skoru, eğitim/CV performansıyla neredeyse birebir örtüşmekte olup modelde **aşırı öğrenme (overfitting) bulunmadığını** kanıtlamaktadır.

- **PR-AUC (5x Lift) Değerlendirmesi:** Şiddetli dengesiz veri setlerinde rastgele bir sınıflandırıcının PR-AUC taban değeri pozitif sınıf oranına (`0.0489`) eşittir. Tuned XGBoost (`0.2472`) ve Tuned Logistic Regression (`0.2532`) bu taban değerinin **yaklaşık 5 katı (~5x lift)** başarım üreterek pozitif sınıfı anlamlı biçimde ayrıştırmaktadır.
- **Doğrusal Modelin Yakın Performansı:** Basit ve doğrusal bir model olan `Tuned Logistic Regression`'ın (`0.8378` Test ROC-AUC ve en yüksek `0.2532` PR-AUC) gradient boosting modellerine çok yakın sonuç vermesi, inme riskindeki temel klinik sinyalin (`age`, `hypertension`, `avg_glucose_level`) büyük ölçüde **doğrusal ve monotonik** bir yapı sergilediğini göstermektedir.
- **SVM ve MLP'nin Düşük Recall Nedeni:** `SVM (RBF)` (%46 Recall) ve `MLP + SMOTE` (%44 Recall) modellerinde hem hiperparametre optimizasyonu uygulanmaması hem de dengesiz veride üretilen olasılıkların dar bir alt banda sıkışarak karar eşiğinin alt sınırına (`0.10` kırpma sınırı) dayanması nedeniyle duyarlılık ilk 4 modelin (%80–82) gerisinde kalmıştır.

### 5.3. SHAP ile Model Açıklanabilirliği
Tıbbi karar destek sistemlerinde modelin yalnızca tahmin üretmesi değil, kararının gerekçesini açıklaması da zorunludur. `TreeExplainer` ile hesaplanan global SHAP değerlerine göre modelin en baskın risk belirleyicileri klinik literatürle tam uyumludur:
1. **Yaş (`age`):** Ortalama |SHAP| = `1.6039` (en baskın faktör)
2. **Ortalama Glikoz (`avg_glucose_level`):** Ortalama |SHAP| = `0.1019`
3. **Vücut Kitle İndeksi (`bmi`):** Ortalama |SHAP| = `0.0733`
4. **Hipertansiyon (`hypertension`):** Ortalama |SHAP| = `0.0603`

**Çoklu Doğrusal Bağlantı (Multicollinearity) ve Düzenlileştirme Gözlemi:** En iyi model olan `Tuned XGBoost`, aşırı öğrenmeyi engellemek için sığ karar ağaçları (`max_depth=2`) ve düzenlileştirme kullandığından tahmin gücünü en belirleyici 4 klinik değişkende (`age`, `avg_glucose_level`, `bmi`, `hypertension`) yoğunlaştırmaktadır. `heart_disease` ve `smoking_status` değişkenleri özellikle `age` ile korelasyonlu olduğundan sığ ağaç bölmelerinde daha az yer bulmaktadır. Buna karşın `Tuned Logistic Regression` (CV ROC-AUC: `0.8392`) tüm klinik değişkenlere doğrusal ağırlık atamaktadır. Bu farkı kullanıcıların canlı olarak gözlemleyebilmesi için web uygulamasında en iyi 3 optimize model arasında anlık geçiş ve yan yana karşılaştırma desteği sunulmuştur.

![SHAP Global Özellik Önemi](figures/09_shap_summary.png)

---

## 6. Web Uygulaması Entegrasyonu (Streamlit)

Eğitilen tüm ön işleme + sınıflandırıcı boru hattı (`models/best_model.joblib`), **Streamlit** ile geliştirilen 4 sekmeli interaktif web uygulamasına ([app/streamlit_app.py](../app/streamlit_app.py)) entegre edilmiştir:

1. **🩺 Risk Tahmini Sekmesi:** Kullanıcı dostu Türkçe giriş formu, 3 hazır klinik senaryo (Düşük / Orta / Yüksek risk), **en iyi 3 optimize model (XGBoost, Logistic Regression, Random Forest) arasında canlı geçiş ve yan yana tahmin karşılaştırması**, anlık risk yüzdesi kadranı (Plotly Gauge), ayarlanabilir tarama eşiği kaydırıcısı ve **hastaya özel yerel SHAP açıklama grafiği**.
2. **📊 Veri Analizi (EDA) Sekmesi:** İnteraktif dağılım histogramları, kategorik risk oranları ve eksik veri bulgusu.
3. **🤖 Model Karşılaştırması Sekmesi:** 7 modelin metrik tablosu, interaktif ROC eğrileri, hiperparametre optimizasyonu öncesi/sonrası grafiği, model seçilebilir karmaşıklık matrisi ve global SHAP grafiği.
4. **📘 Metodoloji & Hakkında Sekmesi:** Projenin tüm teknik akışı ve tıbbi sorumluluk reddi bildirimi.

---

## 7. Sonuç, Kısıtlar ve Gelecek Çalışmalar

Bu çalışmada Kaggle Stroke Prediction veri seti üzerinde veri sızıntısız, uçtan uca bir makine öğrenmesi sistemi ve açıklanabilir web uygulaması geliştirilmiştir.

**Kısıtlar:**
- Pozitif sınıf sayısının sınırlı olması (249 vaka) nedeniyle yüksek Recall değerlerinde Precision görece düşük (~%13–18) kalmaktadır; bu nedenle sistem kesin tanı değil **ön tarama / risk önceliklendirme** aracı olarak konumlandırılmalıdır.
- Veri setinde kolesterol, sistolik/diyastolik tansiyon ölçümü ve aile öyküsü gibi ek klinik parametreler bulunmamaktadır.

**Gelecek Çalışmalar:**
- Olasılık kalibrasyonu (`CalibratedClassifierCV` — Platt Scaling / Isotonic Regression) ile tahmin edilen risk yüzdelerinin gerçek popülasyon olasılıklarına kalibre edilmesi.
- Çok merkezli hastane verileriyle harici doğrulama (external validation) yapılması.
