# GörüntüDedektör — Kullanıcı El Kitapçığı
## Görüntü Sahteciliği Tespit Sistemi

**Versiyon:** 1.0.0  
**Tarih:** 2024

---

## İçindekiler

1. Sisteme Giriş
2. Kurulum
3. Uygulamayı Başlatma
4. Kullanım Kılavuzu
5. Algoritmalar
6. Sonuçları Yorumlama
7. Sık Sorulan Sorular
8. Hata Giderme

---

## 1. Sisteme Giriş

**GörüntüDedektör**, dijital görüntülerdeki sahtecilik (manipülasyon, kopyala-taşı, splicing) belirtilerini tespit etmek için geliştirilmiş bir yazılım sistemidir. Sistem hem geleneksel bilgisayarla görü yöntemlerini (SIFT, SURF, AKAZE, ORB, ELA) hem de yapay zeka tabanlı yöntemleri (CNN, LSTM) bir arada kullanır.

### Desteklenen Dosya Formatları
- JPEG / JPG
- PNG
- GIF (animasyonlu dahil)
- BMP
- TIFF / TIF
- WEBP

---

## 2. Kurulum

### Gereksinimler
- Python 3.9 veya üzeri
- pip paket yöneticisi
- 4 GB RAM (önerilen: 8 GB)
- İnternet bağlantısı (ilk kurulum için)

### Adım 1: Depoyu İndirin
```bash
git clone <repo-url>
cd image_forgery_detection
```

### Adım 2: Bağımlılıkları Yükleyin
```bash
cd backend
pip install -r requirements.txt
```

### Adım 3: Modeller Klasörünü Oluşturun
```bash
mkdir -p models
```

> **Not:** CNN ve LSTM modelleri için önceden eğitilmiş ağırlıklar gereklidir.  
> Ağırlıklar yoksa sistem otomatik olarak heuristik (istatistiksel) moda geçer.

---

## 3. Uygulamayı Başlatma

### Backend Sunucusunu Başlatın
```bash
cd backend
python app.py
```

Başarılı çıktı:
```
🚀 Image Forgery Detection System starting...
📡 API running at http://localhost:5000
```

### Arayüzü Açın
Tarayıcınızda şu adresi açın:
```
http://localhost:5000
```

Veya `frontend/index.html` dosyasını doğrudan tarayıcıda açabilirsiniz.

---

## 4. Kullanım Kılavuzu

### 4.1 Görüntü Yükleme

**Yöntem 1 — Sürükle-Bırak:**
1. Analiz etmek istediğiniz görüntüyü dosya gezgininden alın
2. Ekrandaki yükleme alanına sürükleyin
3. Dosyayı bırakın

**Yöntem 2 — Tıkla-Seç:**
1. "Görüntüyü buraya sürükle veya tıkla" alanına tıklayın
2. Açılan dosya penceresinden görüntüyü seçin
3. "Aç" tuşuna basın

Yükleme başarılı olduğunda görüntünün önizlemesi ekranda görünür.

### 4.2 Algoritma Seçimi

Analiz panelinde 7 algoritma bulunur:

| Algoritma | Tür | Açıklama |
|-----------|-----|----------|
| SIFT | Geleneksel | Kopyala-taşı sahteciliği tespiti |
| SURF | Geleneksel | SIFT'in hızlandırılmış versiyonu |
| AKAZE | Geleneksel | Doğrusal olmayan ölçek uzayı |
| ORB | Geleneksel | Hızlı, açık kaynak |
| ELA | Geleneksel | JPEG sıkıştırma analizi |
| CNN | Yapay Zeka | Derin öğrenme ile tespit |
| LSTM | Yapay Zeka | Sekans analizi ile tespit |

Algoritmaları seçmek/kaldırmak için üzerine tıklayın. Mavi renk = seçili.

**Öneri:** Tüm algoritmaları seçili bırakmak en kapsamlı sonucu verir.

### 4.3 Analizi Başlatma

1. Görüntüyü yükleyin
2. İstediğiniz algoritmaları seçin
3. "ANALİZİ BAŞLAT" butonuna tıklayın
4. Analiz tamamlanana kadar bekleyin (süre görüntü boyutuna bağlıdır)

---

## 5. Algoritmalar

### SIFT (Scale-Invariant Feature Transform)
Görüntüdeki ilgi noktalarını ölçek ve rotasyona karşı değişmez biçimde tespit eder. Kopyala-taşı sahteciliğinde aynı bölgenin farklı konumlarda tekrarlanması tespit edilir.

### SURF (Speeded-Up Robust Features)
SIFT'in daha hızlı versiyonudur. Integral görüntüler ve Haar wavelet yaklaşımları kullanır.

> **Teknik Not:** SURF patentlidir. `opencv-contrib-python` kurulu değilse sistem otomatik olarak AKAZE'ye geçer.

### AKAZE (Accelerated-KAZE)
Doğrusal olmayan ölçek uzayında çalışır. SURF'e kıyasla daha az yanlış pozitif üretir.

### ORB (Oriented FAST and Rotated BRIEF)
Tamamen ücretsiz, açık kaynaklı hızlı dedektör ve tanımlayıcı. Gerçek zamanlı uygulamalar için uygundur.

### ELA (Error Level Analysis)
Görüntü JPEG olarak yeniden sıkıştırıldığında oluşan hata seviyelerini analiz eder. Düzenlenen bölgeler farklı sıkıştırma kalıntıları bırakır; bu farklılıklar ısı haritası olarak görselleştirilir.

### CNN (Convolutional Neural Network)
4 katmanlı evrişimsel sinir ağı. 224×224 piksellik görüntü yamalarını analiz eder, global görüntü özelliklerini öğrenir.

### LSTM (Long Short-Term Memory)
Görüntü satırlarını zaman serisi olarak ele alır. Tutarsız ışıklandırma, gürültü veya sıkıştırma kalıplarını sekans analizi ile tespit eder.

---

## 6. Sonuçları Yorumlama

### Karar Ekranı

| Durum | Anlam |
|-------|-------|
| ✓ ORIJINAL | Görüntü büyük olasılıkla sahte değil |
| ⚠ SAHTECİLİK TESPİT EDİLDİ | Görüntüde manipülasyon belirtisi var |

### Sahtecilik Olasılığı

| Değer | Yorum |
|-------|-------|
| 0% – 30% | Düşük risk, büyük olasılıkla orijinal |
| 31% – 50% | Düşük-orta risk, inceleme önerilir |
| 51% – 70% | Orta-yüksek risk, şüpheli |
| 71% – 100% | Yüksek risk, büyük olasılıkla sahte |

### Algoritma Kartları

Her algoritma için:
- **İlerleme çubuğu:** Sahtecilik olasılığını görsel gösterir
- **Risk seviyesi:** DÜŞÜK / ORTA / YÜKSEK
- **İstatistikler:** Anahtar nokta sayısı, şüpheli bölgeler vb.
- **Açıklama:** Algoritmanın kararının özeti

### Görselleştirme

- **ELA Haritası (sol üst):** Kırmızı/sarı bölgeler yüksek hata seviyesini gösterir
- **Karar Metni (alt):** Genel sonuç ve olasılık yüzdesi

---

## 7. Sık Sorulan Sorular

**S: Sistem her sahtecilik türünü tespit edebilir mi?**  
C: Sistem kopyala-taşı ve JPEG manipülasyonuna karşı en etkilidir. Bazı gelişmiş sahtecilikleri gözden kaçırabilir.

**S: CNN/LSTM "Heuristik Mod" ne demek?**  
C: Önceden eğitilmiş model ağırlıkları yoksa sistem istatistiksel analizle çalışır. Bu mod daha az kesin sonuçlar verir.

**S: Maksimum dosya boyutu nedir?**  
C: 50 MB. Daha büyük dosyalar için görüntüyü yeniden boyutlandırın.

**S: GIF dosyaları nasıl analiz edilir?**  
C: Animasyonlu GIF'lerin ilk karesi analiz edilir.

---

## 8. Hata Giderme

| Hata | Çözüm |
|------|-------|
| "API Hatası: Failed to fetch" | `python app.py` ile backend'i başlatın |
| "Could not load image" | Dosya bozuk olabilir, başka bir dosya deneyin |
| "SURF not available" | Normal, sistem AKAZE kullanır |
| Yavaş analiz | Büyük görüntüleri yeniden boyutlandırın |
| TensorFlow uyarıları | GPU yoksa normaldir, CPU ile çalışır |

---

*GörüntüDedektör — Yazılım Proje Yönetimi Dersi Projesi*