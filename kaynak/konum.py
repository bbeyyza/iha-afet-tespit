"""
konum.py – Görüntüdeki bir pikselin yerdeki enlem/boylamını hesaplar.

Varsayımlar
  - Zemin düzdür (eğimli arazide hata artar).
  - Kameranın iç parametresi yatay görüş açısıyla (HFOV) verilir.
    Sensör genişliği ve odak uzaklığı biliniyorsa hfov_hesapla() kullanılır.

Açı kuralları
  - yaw_deg   : İHA'nın burnunun kuzeyle yaptığı açı, saat yönünde (0 = kuzey, 90 = doğu)
  - pitch_deg : Kameranın yatayın altına bakış açısı (90 = tam aşağı / kuş bakışı,
                45 = eğik). Kuş bakışında görüntünün üstü İHA'nın gittiği yöne bakar.

Kullanım
  from konum import piksel_to_latlon
  lat, lon = piksel_to_latlon(u=1200, v=400, W=1920, H=1080,
                              lat0=40.55, lon0=34.95, h=60, yaw_deg=30,
                              hfov_deg=84, pitch_deg=90)
"""
import math

R_DUNYA = 6378137.0  # WGS 84 ekvator yarıçapı (m)


def hfov_hesapla(sensor_genislik_mm, odak_mm):
    """Sensör genişliği ve odak uzaklığından yatay görüş açısı (derece)."""
    return math.degrees(2 * math.atan(sensor_genislik_mm / (2 * odak_mm)))


def hfov_bilinen_nesneden(nesne_boyu_m, nesne_boyu_px, h, W):
    """Kuş bakışı bir karede boyu bilinen bir nesneden (ör. 4,5 m'lik otomobil)
    görüş açısını tahmin eder. Kamera bilgisi olmayan veri setleri için."""
    gsd_ = nesne_boyu_m / nesne_boyu_px
    return math.degrees(2 * math.atan(gsd_ * W / (2 * h)))


def odak_px(W, hfov_deg):
    """Piksel cinsinden odak uzaklığı."""
    return (W / 2) / math.tan(math.radians(hfov_deg) / 2)


def gsd(h, W, hfov_deg):
    """Kuş bakışında bir pikselin yerde kaç metre olduğu (yer örnekleme mesafesi)."""
    return h / odak_px(W, hfov_deg)


def piksel_ofset(u, v, W, H, h, hfov_deg, pitch_deg=90.0, yaw_deg=0.0):
    """Pikselin İHA'nın tam altındaki noktaya göre (kuzey, doğu) uzaklığı, metre.
    Işın yere ulaşmıyorsa (ufkun üstü) None döner."""
    f = odak_px(W, hfov_deg)
    a = (u - W / 2) / f          # sağa doğru
    b = (v - H / 2) / f          # aşağıya doğru (görüntüde)
    p = math.radians(pitch_deg)
    ileri = -b * math.sin(p) + math.cos(p)
    sag = a
    asagi = b * math.cos(p) + math.sin(p)
    if asagi <= 1e-9:
        return None
    t = h / asagi
    ileri_m, sag_m = t * ileri, t * sag
    y = math.radians(yaw_deg)
    dN = ileri_m * math.cos(y) - sag_m * math.sin(y)
    dE = ileri_m * math.sin(y) + sag_m * math.cos(y)
    return dN, dE


def ofset_to_latlon(lat0, lon0, dN, dE):
    lat = lat0 + math.degrees(dN / R_DUNYA)
    lon = lon0 + math.degrees(dE / (R_DUNYA * math.cos(math.radians(lat0))))
    return lat, lon


def piksel_to_latlon(u, v, W, H, lat0, lon0, h, yaw_deg, hfov_deg, pitch_deg=90.0):
    """Ana fonksiyon: piksel (u, v) -> (enlem, boylam). Yere düşmüyorsa None."""
    o = piksel_ofset(u, v, W, H, h, hfov_deg, pitch_deg, yaw_deg)
    return None if o is None else ofset_to_latlon(lat0, lon0, *o)


def latlon_to_piksel(lat, lon, W, H, lat0, lon0, h, yaw_deg, hfov_deg, pitch_deg=90.0):
    """Ters işlem: yerdeki noktanın görüntüde nereye düştüğü. Simülasyonda kullanılır."""
    dN = math.radians(lat - lat0) * R_DUNYA
    dE = math.radians(lon - lon0) * R_DUNYA * math.cos(math.radians(lat0))
    y = math.radians(yaw_deg)
    ileri = dN * math.cos(y) + dE * math.sin(y)
    sag = -dN * math.sin(y) + dE * math.cos(y)
    p = math.radians(pitch_deg)
    yc = -math.sin(p) * ileri + math.cos(p) * h
    zc = math.cos(p) * ileri + math.sin(p) * h
    if zc <= 1e-9:
        return None
    f = odak_px(W, hfov_deg)
    return W / 2 + f * sag / zc, H / 2 + f * yc / zc


def mesafe_m(lat1, lon1, lat2, lon2):
    """İki nokta arasındaki yatay mesafe (m). Kısa mesafeler için yeterince doğru."""
    dN = math.radians(lat2 - lat1) * R_DUNYA
    dE = math.radians(lon2 - lon1) * R_DUNYA * math.cos(math.radians((lat1 + lat2) / 2))
    return math.hypot(dN, dE)


if __name__ == "__main__":
    # Hızlı kendini sınama
    W, H, hf = 1920, 1080, 84.0
    print("60 m irtifada GSD:", round(gsd(60, W, hf), 4), "m/piksel")
    print("Görüntü merkezi (İHA'nın tam altı):", piksel_to_latlon(960, 540, W, H, 40.55, 34.95, 60, 0, hf))
    print("Görüntünün üst kenarı, İHA kuzeye bakıyor -> enlem artmalı:",
          piksel_to_latlon(960, 0, W, H, 40.55, 34.95, 60, 0, hf))
