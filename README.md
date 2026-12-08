# BMM4111 Makine Öğrenmesi — Dönem Ödevi

**Bir Veri Kümesi, Üç Problem: Sınıflandırma, Regresyon ve Kümeleme**
Balıkesir Üniversitesi · Bilgisayar Mühendisliği · 2026–2027 Güz

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sbugrayy/ml-donem-odevi/blob/main/BMM4111_ML_Odev.ipynb)

## Veri seti
**Student Habits vs Academic Performance** (Kaggle, jayaantanaath)
https://www.kaggle.com/datasets/jayaantanaath/student-habits-vs-academic-performance

1000 öğrenci, 16 kolon: günlük çalışma / sosyal medya / Netflix saatleri, uyku, devam, egzersiz, ruh sağlığı, diyet, internet kalitesi, ebeveyn eğitimi vb. ve sınav puanı (`exam_score`). Veri **simüle**dir.

## Görevler ve sonuçlar (test kümesi)
| Görev | Hedef | Final model | Baseline | Sonuç |
|---|---|---|---|---|
| Sınıflandırma | `exam_score` → Düşük (<50) / Orta (50–75) / Yüksek (≥75) | Lojistik Regresyon (C=100) | F1-macro 0.22 | F1-macro 0.844 |
| Regresyon | `exam_score` | Ridge (alpha=1) | RMSE 16.6, R² 0 | RMSE 5.55, R² 0.89 |
| Kümeleme | — (hedef kullanılmadı) | K-Means (k=2) | — | Egzersiz alışkanlığına göre 2 profil, silhouette 0.097 |

Her denetimli görevde ayrıca bir yapay sinir ağı (MLP) denendi; doğrusal modellerle aynı başarıyı verdiği ve daha çok ezberlediği için final olarak basit modeller seçildi.

## Deney tasarımı
- Tek %80/%20 stratified bölme (`random_state=42`), iki denetimli görevde ortak.
- Tüm ön işleme (`OrdinalEncoder`, `OneHotEncoder`, `StandardScaler`) `Pipeline` içinde → yalnız eğitim verisine fit edilir.
- Hiperparametre seçimi yalnız eğitim kümesinde 5-fold çapraz doğrulama ile; test kümesi yalnız final değerlendirmede.
- `exam_score` ve türetilen sınıf etiketi hiçbir görevde özellik olarak kullanılmadı. Notebook'un 12. bölümü olası bir sızıntı senaryosunu gösterir.
- Tüm rastgelelik `SEED = 42` ile sabitlendi.

## Çalıştırma
**Kaggle:** Notebook'u içe aktarın, veri setini *Add Input* ile ekleyin, *Run All*.
**Google Colab:** Yukarıdaki rozete tıklayın, *Runtime → Run all*. Veri seti `kagglehub` ile otomatik indirilir.
**Yerel:**
```bash
pip install numpy pandas matplotlib seaborn scikit-learn kagglehub jupyter
jupyter notebook BMM4111_ML_Odev.ipynb
```
Gereken kütüphaneler: numpy, pandas, matplotlib, seaborn, scikit-learn (kagglehub yalnız Kaggle dışında).

## Dosyalar
- `BMM4111_ML_Odev.ipynb` — tüm çalışma (veri tanıma → sınıflandırma → regresyon → kümeleme → sızıntı denetimi → sonuç), çıktılarıyla birlikte.
