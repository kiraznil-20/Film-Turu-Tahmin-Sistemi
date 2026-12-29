# Film Açıklamalarından Film Türü Tahmini (NLP)

Bu proje, film açıklamasındaki kelimeleri TF-IDF ile sayısal özelliklere dönüştürür ve Linear Support Vector Machine (LinearSVC) algoritmasıyla film türünü tahmin eder.

## Proje içeriği
- `data/film_aciklamalari.csv`: 120 örnek film açıklaması ve tür etiketi (6 tür).
- `model_egit.py`: Veriyi yükler, modeli eğitir, test eder, başarı raporunu ve karışıklık matrisi grafiğini üretir.
- `uygulama.py`: Eğitilmiş modeli kullanan basit web arayüzü.
- `film_turu_tahmini.ipynb`: Aynı çalışmanın Jupyter Notebook sürümü.

## Kurulum
Bilgisayarınızda Python 3.10 veya üzeri kurulu olmalıdır.

Proje klasöründe terminal/Anaconda Prompt açın:

```bash
pip install -r requirements.txt
```

## 1. Modeli eğitme
```bash
python model_egit.py
```
Bu komut:
- CSV dosyasını okur.
- Eğitim ve test kümelerine ayırır.
- TF-IDF + LinearSVC modelini eğitir.
- Accuracy ve Precision/Recall/F1 raporunu yazdırır.
- `film_turu_modeli.joblib` ve `karisiklik_matrisi.png` dosyalarını oluşturur.

## 2. Arayüzü çalıştırma
Önce model eğitilmiş olmalı. Sonra:
```bash
streamlit run uygulama.py
```
Tarayıcıda açılan sayfaya film açıklamasını girip tahmin alabilirsiniz.

## 3. Jupyter Notebook
Jupyter açıp `film_turu_tahmini.ipynb` dosyasını çalıştırın. Hücreleri sırayla çalıştırın.

## Kullanılan NLP ve makine öğrenmesi yöntemleri
1. Metin ön işleme: küçük harfe dönüştürme ve İngilizce durak kelimelerini filtreleme işlemi TF-IDF aşamasında yapılır.
2. TF-IDF: kelimelerin açıklama içindeki önemini sayısallaştırır.
3. LinearSVC: sayısallaştırılmış açıklamalardan tür sınıfını öğrenir.
4. Değerlendirme: Accuracy, Precision, Recall, F1-score ve confusion matrix.

## Önemli veri seti notu
Bu ZIP içindeki 120 satırlık veri seti, projenin kurulumunu ve uçtan uca çalışmasını göstermek için hazırlanmış küçük bir örnek veri setidir. Akademik sonuçların genellenebilir olması için daha büyük ve gerçek film açıklamalarından oluşan bir veri setiyle değiştirilmesi önerilir. Mevcut model tek bir ana tür tahmin eder; aynı filmin birden fazla türünü birlikte tahmin etmez.
