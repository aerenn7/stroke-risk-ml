# 🎓 Makine Öğrenmesi Final Sınavı Çalışma Özeti
*(25 Aralık 2026, Saat 14:00 — Yazılı Sınav Hazırlık Rehberi)*

Bu doküman, projemizde uyguladığımız tüm makine öğrenmesi yöntemlerinin **sınavda çıkabilecek teorik mantığını** ve **projemizden somut örneklerini** özetler.

---

## 1. Veri Ön İşleme ve Veri Sızıntısı (Data Leakage)

### Veri Sızıntısı (Data Leakage) Nedir?
Eğitim aşamasında modelin **test veya doğrulama setinden bilgi "kopya çekmesi"** durumudur.
- **Yanlış kullanım:** Tüm veri setinde `bmi` medyanını hesaplayıp doldurmak veya `StandardScaler().fit_transform(X)` yaptıktan sonra `train_test_split` yapmak. Bu durumda test setinin ortalaması/medyanı eğitim sürecine sızar ve test skoru yapay olarak yüksek çıkar.
- **Doğru kullanım (Projemizde yaptığımız):** `train_test_split` işlemini **ilk adım** olarak yapmak ve tüm dönüştürücüleri (`SimpleImputer`, `RobustScaler`, `OneHotEncoder`, `SMOTE`) **`Pipeline` / `ColumnTransformer`** içine koymak. Böylece `fit` yalnızca eğitim katmanlarında, `transform` ise test/doğrulama katmanlarında çalışır.

### Eksik Veri (Missing Values) ve Aykırı Değerler (Outliers)
- **Sayısal eksik veriler:** Dağılım çarpıksa (bizdeki `bmi` gibi, max 97.6) ortalama yerine **medyan** ile doldurulur çünkü medyan aykırı değerlerden etkilenmez.
- **Aykırı değerler:** Her aykırı değer silinmez! Projemizde `avg_glucose_level > 170` değerleri (627 kayıt) istatistiksel IQR aykırı değeri olsa da klinik olarak **gerçek diyabet/hiperglisemi** hastalarıdır. Bu yüzden silinmeyip **`RobustScaler`** (medyan ve IQR kullanır) tercih edilmiştir.
- **Kategorik değişken kodlama (Encoding):**
  - **One-Hot Encoding:** Sırasız kategorik değişkenler için (`work_type`, `smoking_status`, `gender`). Sayısal büyüklük yanılgısı yaratmaz.
  - **Ordinal / Label Encoding:** Yalnızca doğal sıralaması olan (örn. Düşük < Orta < Yüksek) kategoriler için uygundur.
- **Ölçekleme (Scaling) hangi modellerde zorunludur?**
  - **Zorunlu:** Logistic Regression, SVM, KNN, MLP (Yapay Sinir Ağları) — mesafe veya gradyan tabanlı oldukları için.
  - **Zorunlu değil:** Karar Ağaçları, Random Forest, XGBoost, LightGBM — eşik değerleriyle bölme (split) yaptıkları için ölçekten bağımsızdırlar.

---

## 2. Sınıf Dengesizliği (Imbalanced Data) ve Accuracy Tuzağı

### Accuracy Paradox Nedir?
Sınıflardan biri çok baskınsa (projemizde %95.13 İnme Yok, %4.87 İnme Var), her hastaya "İnme Yok" diyen aptal bir model (**Dummy Baseline**) bile **%95.11 Accuracy** alır ama **tek bir hastayı bile yakalayamaz (Recall = 0)**.

### Dengesiz Veriyle Baş Etme Yöntemleri
1. **Sınıf Ağırlıklandırma (`class_weight='balanced'`, XGBoost'ta `scale_pos_weight`):** Azınlık sınıfında yapılan hatayı kayıp fonksiyonunda daha ağır cezalandırır. Veri eklemez/silmez, hızlı ve stabildir.
2. **Oversampling — SMOTE:** Azınlık sınıfından komşular arası sentetik örnekler üretir. **Kritik kural:** SMOTE **yalnızca eğitim katmanına** (`imblearn.pipeline.Pipeline` içinde) uygulanmalıdır; test setine ASLA uygulanmaz!
3. **Undersampling:** Çoğunluk sınıfından örnek eksiltir (bilgi kaybı riski vardır).
4. **Karar Eşiği (Threshold) Ayarlama:** Varsayılan `0.50` yerine tarama amacına göre (örn. Youden's J ile `0.41`) eşiği düşürerek Recall artırmak.

---

## 3. Değerlendirme Metrikleri ve Karmaşıklık Matrisi

| | Tahmin: Pozitif (1) | Tahmin: Negatif (0) |
| :--- | :---: | :---: |
| **Gerçek: Pozitif (1)** | **TP** (Doğru Pozitif — Hastayı yakaladık) | **FN** (Yanlış Negatif — **Hastayı kaçırdık! En tehlikelisi**) |
| **Gerçek: Negatif (0)** | **FP** (Yanlış Pozitif — Yanlış alarm) | **TN** (Doğru Negatif — Sağlıklıyı bildik) |

- **Accuracy:** $\frac{TP + TN}{TP + TN + FP + FN}$ — Dengesiz veride yanıltıcıdır.
- **Precision (Kesinlik):** $\frac{TP}{TP + FP}$ — "Pozitif dediklerimizin kaçı gerçekten pozitif?" (Spam filtresinde kritik).
- **Recall / Sensitivity (Duyarlılık):** $\frac{TP}{TP + FN}$ — "Gerçek hastaların kaçını yakaladık?" (**Tıbbi taramada en kritik metrik**; projemizde XGBoost ile **%82.0**).
- **Specificity (Özgüllük):** $\frac{TN}{TN + FP}$ — "Sağlıklıların kaçını doğru eledik?"
- **F1-Score:** $2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$ — Precision ve Recall'ın harmonik ortalaması.
- **ROC-AUC:** Tüm olası karar eşikleri boyunca TPR (Recall) ile FPR ($1 - \text{Specificity}$) arasındaki eğrinin altındaki alan. `0.5` = rastgele tahmin, `1.0` = mükemmel ayrım. Projemizde Tuned XGBoost = **0.8431**.
- **PR-AUC (Average Precision):** Aşırı dengesiz verilerde pozitif sınıf başarımını ROC-AUC'den daha sert ölçer (rastgele taban skoru 0.5 değil, pozitif sınıf oranı olan `0.049`'dur; modellerimiz bunun ~5 katı olan `0.25` civarındadır).

---

## 4. Çapraz Doğrulama, Bias-Variance ve Overfitting

- **Stratified K-Fold Cross-Validation:** Veriyi her katmanda aynı sınıf oranını koruyarak $K$ parçaya (projemizde 5) böler. Tek bir bölünmeye bağlı şans faktörünü azaltır.
- **Overfitting (Aşırı Öğrenme / Yüksek Varyans):** Model eğitim verisini ezberler; eğitim skoru çok yüksek, doğrulama/test skoru belirgin düşük olur.
  - *Projemizdeki kanıt:* Varsayılan `Random Forest` (sınırsız derinlik) CV AUC `0.8119`, Test AUC `0.7703` verdi. `max_depth=10` ve `min_samples_leaf=15` ile sınırlayınca CV AUC **`0.8391`** (+0.0272), Test AUC **`0.8286`** oldu!
- **Underfitting (Eksik Öğrenme / Yüksek Yanlılık - Bias):** Model verideki örüntüyü yakalayamayacak kadar basittir; hem eğitim hem test skoru düşüktür.
- **Düzenlileştirme (Regularization):** Model karmaşıklığını cezalandırır (Logistic Regression'da küçük `C`, XGBoost/LightGBM'de `reg_lambda`, `max_depth`, `min_child_weight`, `subsample`).

---

## 5. Kullandığımız 6 Algoritmanın Kısa Karşılaştırması

| Algoritma | Türü | Güçlü Yönü | Zayıf Yönü / Dikkat Edilecek Nokta |
| :--- | :--- | :--- | :--- |
| **Logistic Regression** | Doğrusal / Olasılıksal | Çok hızlı, katsayıları yorumlanabilir, küçük veride aşırı öğrenmeye dirençli | Doğrusal olmayan karmaşık etkileşimleri doğrudan yakalayamaz; ölçekleme ister |
| **Random Forest** | Bagging (Paralel ağaçlar) | Varyansı azaltır, ölçekleme gerektirmez, gürültüye dayanıklı | Derin ağaçlar sınırlandırılmazsa overfitting yapabilir |
| **XGBoost** | Boosting (Sıralı, depth-wise) | Hataları ardışık düzeltir, tablo verisinde çok güçlü, L1/L2 düzenlileştirmeli | Hiperparametre ayarına hassastır (tuning ile projemizde 1. oldu!) |
| **LightGBM** | Boosting (Sıralı, leaf-wise) | Çok hızlı, büyük veride verimli | Küçük veride `num_leaves` büyükse kolayca aşırı öğrenebilir |
| **SVM (RBF)** | Çekirdek tabanlı marjin | Doğrusal olmayan sınırları öğrenebilir | Ölçekleme zorunlu; büyük veride yavaş; olasılık kalibrasyonu (`Platt`) dengesiz veride sorun çıkarabilir |
| **MLP (Yapay Sinir Ağı)** | Derin / Çok katmanlı algılayıcı | Karmaşık örüntülerde esnek | Küçük tablo verilerinde (~4.000 satır) ağaç ve doğrusal modellerin gerisinde kalır |

---

## 6. Hiperparametre Optimizasyonu: GridSearchCV vs RandomizedSearchCV

- **Parametre vs Hiperparametre:**
  - *Parametre:* Modelin eğitim sırasında veriden öğrendiği değerler (örn. Logistic Regression ağırlıkları, karar ağacı bölme noktaları).
  - *Hiperparametre:* Eğitimden önce bizim belirlediğimiz ayarlar (örn. `C`, `max_depth`, `learning_rate`, `n_estimators`).
- **GridSearchCV:** Verilen tüm kombinasyonları tek tek dener. Arama uzayı küçükse (Logistic Regression: 14 kombinasyon) garantili en iyiyi bulur.
- **RandomizedSearchCV:** Büyük uzaylardan rastgele sabit sayıda kombinasyon (örn. 30 deneme) seçer; çok daha hızlıdır ve genellikle optimuma çok yakın sonuç verir (XGBoost, LightGBM, Random Forest).
- **Test seti kuralı:** Hiperparametre seçimi ve model seçimi **asla test setine bakılarak yapılmaz**, yalnızca CV skoruna bakılır. Test seti en sonda sadece 1 kez nihai tarafsız ölçüm için kullanılır.

---

## 7. Açıklanabilir Yapay Zeka (SHAP)

- **SHAP (SHapley Additive exPlanations):** Oyun teorisindeki Shapley değerlerini kullanarak bir tahmine her özelliğin pozitif veya negatif katkısını matematiksel olarak dağıtır.
- **Global Açıklama:** Tüm veri setinde hangi özellikler en önemli? (Projemizde: `age > avg_glucose_level > bmi > hypertension`).
- **Yerel (Local) Açıklama:** Tek bir hastanın neden "Yüksek Risk (%66)" çıktığını açıklamak (Streamlit uygulamamızdaki kişiye özel bar grafiği).

---

## 8. Olası Yazılı Sınav Soruları (Hızlı Prova)

1. **Soru:** Dengesiz bir sağlık veri setinde (ör. %5 hasta) modelin %95 doğruluk (Accuracy) alması neden yeterli değildir? Hangi metrikleri kullanırsınız?
   - **Cevap Özeti:** Çoğunluk sınıfını sürekli tahmin eden sabit model de %95 doğruluk alır ama Recall = %0 olur (tüm hastalar kaçırılır). Tıbbi taramada False Negative maliyeti yüksek olduğundan **Recall (Duyarlılık), F1-Score, ROC-AUC ve PR-AUC** kullanılmalıdır.
2. **Soru:** `StandardScaler` ve `SMOTE` işlemlerini `train_test_split` öncesinde uygularsak ne olur?
   - **Cevap Özeti:** **Veri sızıntısı (Data Leakage)** oluşur. Test verisinin istatistikleri ve sentetik kopyaları eğitim setine karışır; test performansı gerçekte olduğundan çok yüksek ve güvenilmez çıkar. Çözüm: `Pipeline` kullanmak ve önce veriyi bölmektir.
3. **Soru:** Bagging (Random Forest) ile Boosting (XGBoost/LightGBM) arasındaki temel fark nedir?
   - **Cevap Özeti:** Bagging, bağımsız ağaçları **paralel** eğitip ortalamasını alarak **varyansı (overfitting'i)** azaltır. Boosting ise zayıf ağaçları **sıralı** eğitir; her yeni ağaç bir öncekinin hatalarını düzeltmeye odaklanarak **yanlılığı (bias)** azaltır.
4. **Soru:** Hiperparametre optimizasyonu neden test seti üzerinde yapılmaz?
   - **Cevap Özeti:** Test seti üzerinde ayar yapılırsa model dolaylı olarak test setine aşırı uyum sağlar (selection bias / data leakage) ve gerçek dünya genelleme performansı artık tarafsız ölçülemez. Bu işlem eğitim seti içinde **Cross-Validation** ile yapılmalıdır.
