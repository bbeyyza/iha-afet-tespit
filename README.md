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
| Takip ve sayım | ByteTrack | VisDrone-MOT |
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

**Takip (VisDrone-MOT, 7 dizi, 1.050 kare)**

| Yapılandırma | MOTA | IDF1 | FPS |
|---|---|---|---|
| Hazır model | 0,189 | 0,317 | 62,4 |
| Hazır model + SAHI | 0,382 | 0,545 | 6,4 |
| Eğitilen model, eşik 0,50 | 0,295 | 0,515 | 52,8 |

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
