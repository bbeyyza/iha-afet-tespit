"""
konum_simulasyonu.py – Konum hesabının ne kadar hata yaptığını benzetimle ölçer.

Fikir
  Gerçek İHA olmadığı için "gerçek" durumu bilgisayarda biz kuruyoruz:
    1. İHA'yı bilinen bir konuma, irtifaya ve yöne koyuyoruz.
    2. Görüntüde rastgele bir piksel seçip bu pikselin yerdeki GERÇEK konumunu buluyoruz.
    3. Sonra uçuş bilgilerine gerçek hayattaki gibi küçük hatalar ekliyoruz
       (GPS sapması, irtifa ölçüm hatası, yön açısı hatası, tespit kutusunun kayması).
    4. Hatalı bilgilerle konumu yeniden hesaplayıp gerçek konumla aradaki farkı ölçüyoruz.
  Bu işlem her irtifa için binlerce kez tekrarlanır (Monte Carlo yöntemi).

ÖNEMLİ: Aşağıdaki HATA değerleri VARSAYIMDIR. Raporda "varsayılan sensör hataları"
olarak tablo hâlinde yazın; ileride gerçek İHA'nın teknik değerleriyle güncelleyin.

Çalıştırma
  python konum_simulasyonu.py
Çıktı
  sonuc_konum_hatasi.csv     -> Rapordaki "irtifaya göre konum hatası" tablosu
  sonuc_hata_kaynaklari.csv  -> Hangi hatanın ne kadar etkilediği
  konum_hatasi.png           -> Rapora konacak grafik
"""
import csv
import math
import random

from konum import latlon_to_piksel, mesafe_m, ofset_to_latlon, piksel_to_latlon

# ---------------- AYARLAR ----------------
W, H = 1920, 1080          # görüntü çözünürlüğü
HFOV = 84.0                # yatay görüş açısı (derece) - VARSAYIM
PITCH = 90.0               # kamera açısı: 90 = kuş bakışı
IRTIFALAR = [30, 60, 90, 120]
DENEME = 3000              # her irtifa için tekrar sayısı
LAT0, LON0 = 40.55, 34.95  # örnek başlangıç noktası (Çorum civarı)

HATA = {                   # standart sapmalar - VARSAYIM
    "gps_m": 2.0,          # İHA GPS konum hatası (metre, her eksende)
    "irtifa_m": 0.5,       # irtifa ölçüm hatası (metre)
    "yaw_deg": 2.0,        # yön açısı hatası (derece)
    "pitch_deg": 1.0,      # kamera açısı hatası (derece)
    "piksel": 3.0,         # tespit kutusu merkezinin kayması (piksel)
}
TOHUM = 7
# -----------------------------------------


def bir_deneme(rnd, h, hatalar):
    yaw = rnd.uniform(0, 360)
    u, v = rnd.uniform(0, W), rnd.uniform(0, H)
    gercek = piksel_to_latlon(u, v, W, H, LAT0, LON0, h, yaw, HFOV, PITCH)
    if gercek is None:
        return None
    # Ölçülen (hatalı) uçuş bilgileri
    lat_o, lon_o = ofset_to_latlon(LAT0, LON0, rnd.gauss(0, hatalar["gps_m"]), rnd.gauss(0, hatalar["gps_m"]))
    h_o = h + rnd.gauss(0, hatalar["irtifa_m"])
    yaw_o = yaw + rnd.gauss(0, hatalar["yaw_deg"])
    pitch_o = PITCH + rnd.gauss(0, hatalar["pitch_deg"])
    # Hedef gerçekte (u, v)'de; tespit kutusu biraz kaymış olabilir
    u_o, v_o = u + rnd.gauss(0, hatalar["piksel"]), v + rnd.gauss(0, hatalar["piksel"])
    tahmin = piksel_to_latlon(u_o, v_o, W, H, lat_o, lon_o, h_o, yaw_o, HFOV, pitch_o)
    if tahmin is None:
        return None
    return mesafe_m(*gercek, *tahmin)


def istatistik(hatalar_m):
    s = sorted(hatalar_m)
    n = len(s)
    return {
        "ortalama_m": sum(s) / n,
        "medyan_m": s[n // 2],
        "yuzde95_m": s[int(n * 0.95) - 1],
        "en_buyuk_m": s[-1],
        "ornek": n,
    }


def calistir(hatalar, tohum=TOHUM):
    rnd = random.Random(tohum)
    sonuc = {}
    for h in IRTIFALAR:
        liste = [e for e in (bir_deneme(rnd, h, hatalar) for _ in range(DENEME)) if e is not None]
        sonuc[h] = istatistik(liste)
    return sonuc


def sinama():
    """Hata sıfırken hesaplanan konum gerçeğe eşit olmalı; ters işlem pikseli geri vermeli."""
    rnd = random.Random(1)
    for _ in range(500):
        h, yaw, pitch = rnd.uniform(10, 150), rnd.uniform(0, 360), rnd.uniform(40, 90)
        u, v = rnd.uniform(0, W), rnd.uniform(0, H)
        ll = piksel_to_latlon(u, v, W, H, LAT0, LON0, h, yaw, HFOV, pitch)
        if ll is None:
            continue
        uv = latlon_to_piksel(*ll, W, H, LAT0, LON0, h, yaw, HFOV, pitch)
        assert abs(uv[0] - u) < 1e-3 and abs(uv[1] - v) < 1e-3, (u, v, uv)
    sifir = {k: 0.0 for k in HATA}
    assert all(r["en_buyuk_m"] < 1e-6 for r in calistir(sifir).values())
    print("Sınama geçti: hata sıfırken konum birebir doğru, ters dönüşüm tutarlı.")


if __name__ == "__main__":
    sinama()

    ana = calistir(HATA)
    with open("sonuc_konum_hatasi.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["irtifa_m", "ortalama_m", "medyan_m", "yuzde95_m", "en_buyuk_m", "ornek"])
        for h, r in ana.items():
            w.writerow([h] + [round(r[k], 2) if k != "ornek" else r[k]
                              for k in ("ortalama_m", "medyan_m", "yuzde95_m", "en_buyuk_m", "ornek")])
    print("\nİrtifaya göre konum hatası (tüm hatalar birlikte):")
    for h, r in ana.items():
        print(f"  {h:>4} m: ortalama {r['ortalama_m']:.2f} m, %95'i {r['yuzde95_m']:.2f} m altında")

    # Her hata kaynağı tek başına
    with open("sonuc_hata_kaynaklari.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hata_kaynagi"] + [f"{h}m_ortalama" for h in IRTIFALAR])
        print("\nHata kaynaklarının tek başına etkisi (ortalama, m):")
        for k in HATA:
            tek = {kk: (HATA[kk] if kk == k else 0.0) for kk in HATA}
            r = calistir(tek)
            satir = [round(r[h]["ortalama_m"], 2) for h in IRTIFALAR]
            w.writerow([k] + satir)
            print(f"  {k:<10}", "  ".join(f"{h}m: {s:>5}" for h, s in zip(IRTIFALAR, satir)))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = IRTIFALAR
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(xs, [ana[h]["ortalama_m"] for h in xs], marker="o", label="Ortalama")
        ax.plot(xs, [ana[h]["yuzde95_m"] for h in xs], marker="s", linestyle="--", label="%95")
        ax.set_xlabel("İrtifa (m)")
        ax.set_ylabel("Konum hatası (m)")
        ax.set_xticks(xs)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig("konum_hatasi.png", dpi=200)
        print("\nGrafik kaydedildi: konum_hatasi.png")
    except ImportError:
        print("matplotlib yok; grafik atlandı.")
