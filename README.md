# Afet Sonrası İHA Görüntülerinde Kişi ve Hasar Tespiti ile Coğrafi Konumlandırma

Hitit Üniversitesi Bilgisayar Mühendisliği – Bilgisayar Mühendisliği Tasarımı (4210405)
**Öğrenciler:** Selin VARMIŞ (234210063), Beyza BULUT (234210019)
**Danışman:** Doç. Dr. Ömer Faruk AKMEŞE

İnsansız hava aracı (İHA) videolarında kişiler (olası kazazedeler) bulunur ve takip edilir, her kişi bir kez sayılır, sahne hasar türüne göre sınıflandırılır ve her kişinin yerdeki enlem ve boylamı uçuş telemetrisinden hesaplanır.

**Web paneli:** https://bbeyyza.github.io/iha-afet-tespit/

## Sistem

| Modül | Yöntem | Veri |
|---|---|---|
| Kişi tespiti | YOLOv8s, 1280 piksel giriş, FP16 | VisDrone-DET |
| Takip ve sayım | BoT-SORT + kamera hareketi telafisi (GMC); en az 1,7 s görülen izler sayılır | VisDrone-MOT |
| Hasar (sahne) sınıflandırması | YOLOv8s-cls, 5 sınıf, saniyede bir kare | AIDER |
| Coğrafi konumlandırma | Işın–zemin kesişimi (düz zemin), iz başına ortanca konum | Monte Carlo benzetimi |
| Çıktı ve gösterim | CSV, GeoJSON, işaretli video; web paneli | – |

Uçtan uca çalıştırma:

```bash
python kaynak/sistem.py --video demo.mp4 --kisi-model kazazede_v2.pt --hasar-model hasar.pt \
       --telemetri ucus.csv --cikti sonuc/
```

Telemetri yoksa `--varsayilan-telemetri` ile sabit bir nokta kullanılır; bu durum çıktılarda "VARSAYILAN" olarak yazılır.

## Sonuçlar

**Kişi tespiti (VisDrone).** Model seçimi doğrulama kümesinde, nihai ölçüm hiç kullanılmamış test-dev kümesinde yapılmıştır.

| Model | Giriş | Doğrulama mAP50 | Test-dev mAP50 | Test-dev duyarlılık | ms/görüntü (T4) |
|---|---|---|---|---|---|
| Hazır YOLOv8s (COCO) | 640 | 0,238 | 0,107 | 0,115 | – |
| v1: VisDrone, 640 eğitim | 640 | 0,564 | 0,333 | 0,324 | 5,2 |
| v1: VisDrone, 640 eğitim | 1280 | 0,683 | 0,462 | 0,433 | 23,4 |
| v2: v1 + 1280 ince ayar | 1280 | 0,730 | **0,487** | **0,453** | 26,2 |

**Takip ve sayım (VisDrone-MOT).** 7 dizinin 3'ü ayar, 4'ü test için ayrılmıştır; bütün ayarlar yalnızca ayar dizilerinde seçilmiştir.

| Yapılandırma (test dizileri) | Duyarlılık | MOTA | IDF1 | Kimlik değişimi | Sayılan / gerçek |
|---|---|---|---|---|---|
| v1 (640) + ByteTrack | 0,550 | 0,292 | 0,505 | 151 | 0,70 |
| v2 (1280) + ByteTrack | 0,494 | 0,349 | 0,519 | 86 | 0,55 |
| v2 (1280) + BoT-SORT, GMC kapalı | 0,560 | 0,256 | 0,509 | 152 | 0,71 |
| **v2 (1280) + BoT-SORT + GMC** | **0,631** | 0,291 | **0,611** | **42** | **0,88** |

Kamera hareketi telafisi kimlik değişimini 152'den 42'ye indirmektedir. Başarım kalabalık sahnelerde yüksek, seyrek sahnelerde (kare başına 1–4 kişi) yanlış tespitler nedeniyle düşüktür.

**Hız (T4, test dizileri):** v2, 1280 piksel, FP16 ile 16,9 kare/s. SAHI her karede çalıştırıldığında 4,2 kare/s'ye düşmekte ve başarımı artırmamaktadır.

**Hasar sınıflandırması (AIDER test kümesi, 970 görüntü):** doğruluk 0,988, makro F1 0,979. Algısal özet (pHash) denetiminde 118 test görüntüsünün eğitim kümesinde yakın kopyası bulunmuş, bunlar çıkarıldığında doğruluk 0,987 olarak kalmıştır. Veri olay bazında bölünmediğinden bu değer iyimser olabilir. Grad-CAM ısı haritaları `sonuclar/hasar_denetimi/` klasöründedir.

**Konum hatası (Monte Carlo, kuş bakışı):** ortalama hata 30 m irtifada 2,66 m, 120 m irtifada 3,84 m; en büyük hata kaynağı GPS'tir.

**Uçtan uca demo:** kalabalık sahnede 79 etiketli kişiye karşılık 66, seyrek sahnede 24 etiketli yayaya karşılık 43 kişi sayılmıştır (fazlalığın önemli kısmı VisDrone'un yaya saymadığı motosiklet ve bisiklet sürücüleridir). Hız 16–17 kare/s. Demo videolarında uçuş verisi olmadığından konumlar varsayılan telemetriyle hesaplanmıştır ve gerçek yer konumu değildir.

## Kısıtlar

- Yıkık yapı ve acil müdahale aracının kutuyla tespiti bu dönemde yapılmamıştır; hasar yalnızca sahne düzeyinde sınıflandırılmaktadır.
- Konum doğruluğu benzetimle ölçülmüştür, uçuş verisiyle doğrulanmamıştır.
- Takip değerlendirmesi 7 dizinin ilk 150 karesiyle sınırlıdır.

## Klasörler

```
defterler/   Google Colab defterleri (eğitim, değerlendirme, demo)
kaynak/      sistem.py, konum hesabı, takip ölçütleri, Monte Carlo benzetimi
sonuclar/    Ölçüm sonuçları (JSON, CSV) ve grafikler
testler/     sistem.py için yapay sahne sınaması
docs/        Web paneli (GitHub Pages)
```

## Çalıştırma

Defterler Google Colab'da T4 GPU ile çalıştırılmak üzere hazırlanmıştır. Veri setleri ve model ağırlıkları boyutları nedeniyle depoda bulunmaz; defterler veri setlerini kaynaklarından indirir.

## Veri setleri ve lisanslar

- **VisDrone** – CC BY-NC-SA 3.0 (yalnızca ticari olmayan kullanım)
- **AIDER** – CC BY 4.0 (Kyrkou ve Theocharides)
- **Ultralytics YOLO** – AGPL-3.0

Bu depodaki kod AGPL-3.0 lisansı ile paylaşılmaktadır.
