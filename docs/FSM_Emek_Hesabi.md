# Görüntü Sahteciliği Tespit Sistemi — FSM Emek Hesabı
## Yöntem: Function Point (İşlem Puanı) + CoCoMo II

---

## 1. Proje Tanımı

**Proje Adı:** Görüntünün Değiştirilip Değiştirilmediğinin Tespiti  
**Yöntem:** Function Point (FP) Hesabı + CoCoMo II Model  
**Birim:** Adam-Saat

---

## 2. Fonksiyonel Büyüklük Hesabı (Unadjusted Function Points - UFP)

### 2.1 External Inputs (EI) — Dış Girdiler

| # | İşlev | Karmaşıklık | FP Değeri |
|---|-------|-------------|-----------|
| 1 | Görüntü dosyası yükleme (JPG, PNG, GIF, BMP) | Orta | 4 |
| 2 | Algoritma seçimi (SIFT/SURF/AKAZE/ORB/ELA/CNN/LSTM) | Orta | 4 |
| 3 | İki görüntü karşılaştırma (orijinal vs şüpheli) | Yüksek | 6 |

**EI Toplam: 14 FP**

### 2.2 External Outputs (EO) — Dış Çıktılar

| # | İşlev | Karmaşıklık | FP Değeri |
|---|-------|-------------|-----------|
| 1 | Sahtecilik karar raporu (Authentic/Forged) | Orta | 5 |
| 2 | Algoritma bazında sonuç kartları | Yüksek | 7 |
| 3 | ELA ısı haritası görselleştirmesi | Yüksek | 7 |
| 4 | Genel görselleştirme (annotated image) | Orta | 5 |

**EO Toplam: 24 FP**

### 2.3 External Inquiries (EQ) — Dış Sorgular

| # | İşlev | Karmaşıklık | FP Değeri |
|---|-------|-------------|-----------|
| 1 | Algoritma listesi sorgulama (/api/algorithms) | Düşük | 3 |
| 2 | Sistem sağlık kontrolü (/api/health) | Düşük | 3 |

**EQ Toplam: 6 FP**

### 2.4 Internal Logical Files (ILF) — İç Mantıksal Dosyalar

| # | İşlev | Karmaşıklık | FP Değeri |
|---|-------|-------------|-----------|
| 1 | CNN model ağırlıkları (cnn_forgery.h5) | Yüksek | 15 |
| 2 | LSTM model ağırlıkları (lstm_forgery.h5) | Yüksek | 15 |
| 3 | Geçici yükleme dosyaları (uploads/) | Düşük | 7 |

**ILF Toplam: 37 FP**

### 2.5 External Interface Files (EIF) — Dış Arayüz Dosyaları

| # | İşlev | Karmaşıklık | FP Değeri |
|---|-------|-------------|-----------|
| 1 | OpenCV kütüphane entegrasyonu | Orta | 10 |
| 2 | TensorFlow/Keras model entegrasyonu | Yüksek | 10 |

**EIF Toplam: 20 FP**

---

### UFP Özet Tablosu

| Bileşen | Sayı | Toplam FP |
|---------|------|-----------|
| External Inputs (EI)          | 3 | 14 |
| External Outputs (EO)         | 4 | 24 |
| External Inquiries (EQ)       | 2 |  6 |
| Internal Logical Files (ILF)  | 3 | 37 |
| External Interface Files (EIF)| 2 | 20 |
| **TOPLAM UFP**                |   | **101** |

---

## 3. Value Adjustment Factor (VAF) — Değer Ayarlama Faktörü

### Genel Sistem Karakteristikleri (GSC) — 0-5 arası puan

| # | Karakteristik | Puan |
|---|---------------|------|
| 1 | Veri iletişimi | 3 |
| 2 | Dağıtık veri işleme | 2 |
| 3 | Performans | 4 |
| 4 | Yoğun kullanılan yapılandırma | 3 |
| 5 | İşlem hızı | 4 |
| 6 | Çevrimiçi veri girişi | 4 |
| 7 | Son kullanıcı verimliliği | 4 |
| 8 | Çevrimiçi güncelleme | 2 |
| 9 | Karmaşık işleme | 5 |
| 10 | Yeniden kullanılabilirlik | 3 |
| 11 | Kurulum kolaylığı | 3 |
| 12 | Operasyonel kolaylık | 3 |
| 13 | Birden fazla konum | 2 |
| 14 | Değişikliği kolaylaştırma | 3 |

**TDI (Total Degree of Influence) = 45**

```
VAF = 0.65 + (0.01 × TDI)
VAF = 0.65 + (0.01 × 45)
VAF = 0.65 + 0.45
VAF = 1.10
```

---

## 4. Adjusted Function Points (AFP)

```
AFP = UFP × VAF
AFP = 101 × 1.10
AFP = 111.1 FP  ≈  111 FP
```

---

## 5. CoCoMo II Emek Hesabı

### 5.1 Kaynak Kodu Satır Sayısı Tahmini

Function Point → SLOC dönüşüm faktörü (Python için: 1 FP ≈ 66 SLOC)

```
SLOC = 111 FP × 66 = 7.326 SLOC  ≈  7.3 KSLOC
```

### 5.2 CoCoMo II Early Design Modeli

**Model: Organic (Küçük ekip, iyi tanımlı proje)**

```
Çaba (PM) = A × Size^B × M

A  = 2.94  (CoCoMo II sabit)
B  = 0.91 + 0.01 × Σ(SF)
M  = Ürün × Platform × Personel × Proje faktörlerinin çarpımı
```

#### Scale Factors (SF)

| Faktör | Değer | Açıklama |
|--------|-------|----------|
| PREC (Öncelik) | 3 | Benzer projeler mevcut |
| FLEX (Esneklik) | 3 | Orta esneklik |
| RESL (Çözünürlük) | 2 | Makul mimari risk |
| TEAM (Takım uyumu) | 2 | Uyumlu küçük ekip |
| PMAT (Olgunluk) | 3 | Orta süreç olgunluğu |

```
ΣSF = 3 + 3 + 2 + 2 + 3 = 13
B   = 0.91 + 0.01 × 13 = 1.04
```

#### Effort Multipliers (M)

| Faktör | Değer |
|--------|-------|
| RELY (Güvenilirlik) | 1.10 |
| DATA (Veri büyüklüğü) | 1.00 |
| CPLX (Karmaşıklık — AI/CV) | 1.34 |
| RUSE (Yeniden kullanım) | 1.07 |
| DOCU (Dokümantasyon) | 1.00 |
| TIME (Zaman kısıtı) | 1.11 |
| STOR (Depolama) | 1.00 |
| PVOL (Platform değişkenliği) | 0.87 |
| ACAP (Analist yetkinliği) | 0.85 |
| PCAP (Programcı yetkinliği) | 0.88 |
| PCON (Personel sürekliliği) | 1.00 |
| APEX (Uygulama deneyimi) | 1.10 |
| PLEX (Platform deneyimi) | 1.09 |
| LTEX (Dil/araç deneyimi) | 1.09 |
| TOOL (Araç kullanımı) | 0.90 |
| SITE (Çoklu konum) | 1.00 |
| SCED (Çizelge sıkıştırma) | 1.00 |

```
M = 1.10 × 1.00 × 1.34 × 1.07 × 1.00 × 1.11 × 1.00 × 0.87
    × 0.85 × 0.88 × 1.00 × 1.10 × 1.09 × 1.09 × 0.90 × 1.00 × 1.00

M ≈ 1.08
```

#### Çaba Hesabı

```
PM (Person-Month) = 2.94 × (7.3)^1.04 × 1.08
                  = 2.94 × 7.93 × 1.08
                  = 25.18 PM
```

#### Süre Hesabı

```
TDEV (Ay) = 3.67 × PM^0.28
           = 3.67 × 25.18^0.28
           = 3.67 × 2.83
           = 10.39 ay  ≈  10.4 ay
```

---

## 6. Adam-Saat Hesabı

```
Aylık çalışma saati = 22 gün/ay × 8 saat/gün = 176 saat/ay

Adam-Saat = PM × 176 saat/ay
          = 25.18 × 176
          = 4.431,68 Adam-Saat
          ≈ 4.432 Adam-Saat
```

---

## 7. Özet

| Metrik | Değer |
|--------|-------|
| UFP (Unadjusted Function Points) | 101 FP |
| VAF (Value Adjustment Factor) | 1.10 |
| AFP (Adjusted Function Points) | 111 FP |
| Tahmini SLOC | ~7.300 satır |
| CoCoMo II Çabası | 25.18 PM |
| Tahmini Süre | 10.4 ay |
| **Toplam Adam-Saat** | **≈ 4.432 Adam-Saat** |

---

## 8. Referanslar

- IFPUG (International Function Point Users Group) — FP Counting Practices Manual v4.3  
- Barry Boehm et al. — "Software Cost Estimation with CoCoMo II" (2000)  
- CoCoMo II Model Definition Manual v2.1 — USC Center for Systems and Software Engineering