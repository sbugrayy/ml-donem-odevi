# BMM4111 Makine Öğrenmesi Dönem Ödevi

**Bir Veri Kümesi, Üç Problem: Sınıflandırma, Regresyon ve Kümeleme**
Balıkesir Üniversitesi, Bilgisayar Mühendisliği Bölümü, 2026–2027 Güz

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sbugrayy/ml-donem-odevi/blob/main/BMM4111_ML_Odev.ipynb)

## Veri seti
**Student Habits vs Academic Performance** (Kaggle, jayaantanaath)
https://www.kaggle.com/datasets/jayaantanaath/student-habits-vs-academic-performance

Veri seti 1000 öğrenciden ve 16 kolondan oluşur. Kolonlarda günlük çalışma, sosyal medya ve Netflix süreleri, uyku, devam, egzersiz, ruh sağlığı, diyet, internet kalitesi, ebeveyn eğitimi gibi alışkanlıklar ve sınav puanı (`exam_score`) yer alır. Veri **simüle** edilmiştir.

## Görevler ve sonuçlar (test kümesi)
| Görev | Hedef | Final model | Baseline | Sonuç |
|---|---|---|---|---|
| Sınıflandırma | `exam_score` puanından türetilen Düşük (<50), Orta (50–75) ve Yüksek (≥75) sınıfları | Lojistik Regresyon (C=100) | F1-macro 0.22 | F1-macro 0.844 |
| Regresyon | `exam_score` | Ridge (alpha=1) | RMSE 16.6, R² 0 | RMSE 5.55, R² 0.89 |
| Kümeleme | Hedef kullanılmadı | K-Means (k=2) | Yok | Egzersiz alışkanlığına göre 2 profil, silhouette 0.097 |

İki denetimli görevde ayrıca bir yapay sinir ağı (MLP) denendi. ANN doğrusal modellerle aynı başarıyı verdi ve eğitim verisini daha çok ezberledi, bu yüzden final olarak basit modeller seçildi.

## Deney tasarımı
- **Bölme:** Sınıflandırma ve regresyonda aynı %80 eğitim / %20 test bölmesi (stratified, `random_state=42`) kullanıldı.
- **Ön işleme:** Kodlama ve ölçekleme adımları (`OrdinalEncoder`, `OneHotEncoder`, `StandardScaler`) modelle birlikte `Pipeline` içinde tanımlandı ve yalnızca eğitim verisinden öğrenildi.
- **Model seçimi:** Hiperparametreler yalnızca eğitim kümesinde 5 katlı çapraz doğrulama ile seçildi. Test kümesi yalnızca son değerlendirmede kullanıldı.
- **Sızıntı denetimi:** `exam_score` ve ondan türetilen sınıf etiketi hiçbir görevde modelin girdisi olarak kullanılmadı. Notebook'un 12. bölümü olası bir sızıntı senaryosunu gösterir.
- **Tekrarlanabilirlik:** Rastgelelik içeren tüm adımlar `SEED = 42` ile sabitlendi.

## Çalıştırma
**Kaggle:** Notebook'u içe aktarın, veri setini *Add Input* ile ekleyin ve *Run All* ile çalıştırın.

**Google Colab:** Yukarıdaki rozete tıklayın ve *Runtime* menüsünden *Run all* seçeneğini çalıştırın. Veri seti `kagglehub` ile otomatik olarak indirilir.

**Yerel:**
```bash
pip install numpy pandas matplotlib seaborn scikit-learn kagglehub jupyter
jupyter notebook BMM4111_ML_Odev.ipynb
```
Gerekli kütüphaneler numpy, pandas, matplotlib, seaborn ve scikit-learn'dür. kagglehub yalnızca Kaggle dışında çalıştırırken gerekir.

## Dosyalar
- `BMM4111_ML_Odev.ipynb`: Tüm çalışmayı çıktılarıyla birlikte içerir. Sırasıyla veri tanıma, sınıflandırma, regresyon, kümeleme, sızıntı denetimi ve sonuç bölümlerinden oluşur.
