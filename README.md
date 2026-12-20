# Afet Sonrası İHA Görüntülerinde Kişi ve Hasar Tespiti ile Coğrafi Konumlandırma

Hitit Üniversitesi Bilgisayar Mühendisliği – BM Tasarımı / Bitirme Çalışması
**Öğrenciler:** Selin VARMIŞ (234210063), Beyza BULUT (234210019)
**Danışman:** Doç. Dr. Ömer Faruk AKMEŞE

İnsansız hava aracı (İHA) görüntülerinde kişiler (olası kazazedeler) tespit edilir ve takip edilir, sahne hasar türüne göre sınıflandırılır, her tespitin yerdeki enlem ve boylamı uçuş telemetrisinden hesaplanır.

> Çalışma sürmektedir. Bu depo her aşama tamamlandıkça güncellenmektedir.

## Sistem

| Modül | Yöntem | Veri |
|---|---|---|
| Kişi tespiti | YOLOv8s (VisDrone üzerinde eğitildi), isteğe bağlı SAHI dilimleme | VisDrone-DET |
| Takip ve sayım | BoT-SORT + kamera hareketi telafisi (GMC) | VisDrone-MOT |
| Hasar (sahne) sınıflandırması | YOLOv8s-cls, 5 sınıf | AIDER |
| Coğrafi konumlandırma | Piksel → zemin izdüşümü (düz zemin varsayımı), Monte Carlo hata analizi | Benzetim |

## Şimdiye kadarki sonuçlar

**Kişi tespiti (VisDrone)**

| Model | Giriş | Doğrulama mAP50 | Test-dev mAP50 | Test-dev duyarlılık | ms/görüntü (T4) |
|---|---|---|---|---|---|
| Hazır YOLOv8s (COCO) | 640 | 0,238 | 0,107 | 0,115 | – |
| v1: VisDrone, 640 eğitim | 640 | 0,564 | 0,333 | 0,324 | 5,2 |
| v1: VisDrone, 640 eğitim | 1280 | 0,683 | 0,462 | 0,433 | 23,4 |
| v2: v1 + 1280 ince ayar | 1280 | 0,730 | **0,487** | **0,453** | 26,2 |

**Takip ve sayım (VisDrone-MOT).** 7 dizinin 3'ü ayar, 4'ü test için ayrılmıştır; bütün ayarlar yalnızca ayar dizilerinde seçilmiştir. Test dizilerindeki sonuçlar:

| Yapılandırma | Duyarlılık | MOTA | IDF1 | Kimlik değişimi | Sayılan / gerçek |
|---|---|---|---|---|---|
| Önceki: v1 (640) + ByteTrack | 0,550 | 0,292 | 0,505 | 151 | 0,70 |
| v2 (1280) + ByteTrack | 0,494 | 0,349 | 0,519 | 86 | 0,55 |
| v2 (1280) + BoT-SORT, GMC kapalı | 0,560 | 0,256 | 0,509 | 152 | 0,71 |
| **v2 (1280) + BoT-SORT + GMC** | **0,631** | 0,291 | **0,611** | **42** | **0,88** |

Kamera hareketi telafisi (GMC) kimlik değişimini 152'den 42'ye indirmektedir. Seyrek sahnelerde (kare başına 1–4 kişi) yanlış tespitler sayımı bozmaktadır; ayrıntılar `sonuclar/takip_v3/` klasöründedir.

**Hız (T4, test dizileri, BoT-SORT + GMC):** v2 1280 FP16 ile 16,9 kare/s; SAHI her karede 4,2 kare/s ve başarımı artırmamaktadır.

**Hasar sınıflandırması (AIDER test kümesi, 970 görüntü):** doğruluk 0,988; makro F1 0,979; 6,7 ms/görüntü. Algısal özet (pHash) denetiminde 118 test görüntüsünün eğitim kümesinde yakın kopyası bulunmuş (117'si Normal sınıfında); bunlar çıkarıldığında doğruluk 0,987 olarak kalmıştır. Grad-CAM ısı haritaları `sonuclar/hasar_denetimi/` klasöründedir.

**Konum hatası (Monte Carlo, kuş bakışı):** 30 m irtifada 2,66 m; 120 m irtifada 3,84 m (ortanca).

## Klasörler

```
defterler/   Google Colab defterleri (eğitim ve değerlendirme)
kaynak/      Takip ölçütleri, konum hesabı ve Monte Carlo benzetimi
sonuclar/    Ölçüm sonuçları (JSON) ve grafikler
```

## Çalıştırma

Defterler Google Colab'da T4 GPU ile çalıştırılmak üzere hazırlanmıştır. Veri setleri ve model ağırlıkları boyutları nedeniyle depoda bulunmaz; defterler veri setlerini kaynaklarından indirir.

## Veri setleri ve lisanslar

- **VisDrone** – CC BY-NC-SA 3.0 (yalnızca ticari olmayan kullanım)
- **AIDER** – CC BY 4.0 (Kyrkou ve Theocharides)
- **Ultralytics YOLO** – AGPL-3.0

Bu depodaki kod AGPL-3.0 lisansı ile paylaşılmaktadır.
