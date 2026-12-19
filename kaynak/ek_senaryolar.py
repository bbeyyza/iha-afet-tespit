"""Ek konum benzetimi senaryoları (danışman geri bildirimi B.3, B.4).
Kuş bakışı (90°), 60 ve 120 m irtifa; temel hatalar Tablo 4.1 ile aynı."""
import json, math, random
from konum import latlon_to_piksel, mesafe_m, ofset_to_latlon, piksel_to_latlon
W, H, HFOV, PITCH = 1920, 1080, 84.0, 90.0
LAT0, LON0 = 40.55, 34.95
HATA = {"gps_m": 2.0, "irtifa_m": 0.5, "yaw_deg": 2.0, "pitch_deg": 1.0, "piksel": 3.0}
DENEME, IRT = 3000, [60, 120]

def ist(l):
    s = sorted(l); n = len(s)
    return {"ortalama_m": round(sum(s) / n, 2), "yuzde95_m": round(s[int(n * 0.95) - 1], 2), "ornek": n}

def tek_kare(rnd, h, zemin_sigma=0.0, gecikme_s=0.0, hiz=10.0):
    yaw = rnd.uniform(0, 360); u, v = rnd.uniform(0, W), rnd.uniform(0, H)
    dz = rnd.gauss(0, zemin_sigma) if zemin_sigma else 0.0          # hedefin zemini, varsayılan düz zeminden dz yukarıda
    gercek = piksel_to_latlon(u, v, W, H, LAT0, LON0, h - dz, yaw, HFOV, PITCH)
    if gercek is None: return None
    dN = rnd.gauss(0, HATA["gps_m"]); dE = rnd.gauss(0, HATA["gps_m"])
    if gecikme_s:                                                   # telemetri kareden gecikme_s önceki konumu veriyor
        d = -hiz * gecikme_s
        dN += d * math.cos(math.radians(yaw)); dE += d * math.sin(math.radians(yaw))
    lat_o, lon_o = ofset_to_latlon(LAT0, LON0, dN, dE)
    t = piksel_to_latlon(u + rnd.gauss(0, HATA["piksel"]), v + rnd.gauss(0, HATA["piksel"]), W, H, lat_o, lon_o,
                         h + rnd.gauss(0, HATA["irtifa_m"]), yaw + rnd.gauss(0, HATA["yaw_deg"]), HFOV,
                         PITCH + rnd.gauss(0, HATA["pitch_deg"]))
    return None if t is None else mesafe_m(*gercek, *t)

def iz_ortalamasi(rnd, h, kare=20, sabit_gps=True, adim_m=1.0):
    """Sabit bir hedef, İHA düz çizgide uçarken kare boyunca görülür; konumlar ortalanır."""
    yaw = rnd.uniform(0, 360)
    hedef = ofset_to_latlon(LAT0, LON0, rnd.uniform(-10, 10), rnd.uniform(-10, 10))
    bN, bE = rnd.gauss(0, HATA["gps_m"]), rnd.gauss(0, HATA["gps_m"])
    lats, lons, tek = [], [], []
    for k in range(kare):
        s = (k - kare / 2) * adim_m
        latd, lond = ofset_to_latlon(LAT0, LON0, s * math.cos(math.radians(yaw)), s * math.sin(math.radians(yaw)))
        uv = latlon_to_piksel(*hedef, W, H, latd, lond, h, yaw, HFOV, PITCH)
        if uv is None or not (0 <= uv[0] < W and 0 <= uv[1] < H): continue
        gN, gE = (bN, bE) if sabit_gps else (rnd.gauss(0, HATA["gps_m"]), rnd.gauss(0, HATA["gps_m"]))
        lat_o, lon_o = ofset_to_latlon(latd, lond, gN, gE)
        t = piksel_to_latlon(uv[0] + rnd.gauss(0, HATA["piksel"]), uv[1] + rnd.gauss(0, HATA["piksel"]), W, H,
                             lat_o, lon_o, h + rnd.gauss(0, HATA["irtifa_m"]), yaw + rnd.gauss(0, HATA["yaw_deg"]),
                             HFOV, PITCH + rnd.gauss(0, HATA["pitch_deg"]))
        if t is None: continue
        lats.append(t[0]); lons.append(t[1]); tek.append(mesafe_m(*hedef, *t))
    if not lats: return None
    return mesafe_m(*hedef, sum(lats) / len(lats), sum(lons) / len(lons)), sum(tek) / len(tek)

def calis(f, h, **k):
    rnd = random.Random(11)
    return ist([e for e in (f(rnd, h, **k) for _ in range(DENEME)) if e is not None])

sonuc = {}
for h in IRT:
    r = {"temel": calis(tek_kare, h),
         "zemin_2m": calis(tek_kare, h, zemin_sigma=2.0),
         "zemin_5m": calis(tek_kare, h, zemin_sigma=5.0),
         "gecikme_0_2s": calis(tek_kare, h, gecikme_s=0.2)}
    for ad, sabit in (("ort20_bagimsiz_gps", False), ("ort20_sabit_gps", True)):
        rnd = random.Random(13); ort, tk = [], []
        for _ in range(DENEME):
            x = iz_ortalamasi(rnd, h, sabit_gps=sabit)
            if x: ort.append(x[0]); tk.append(x[1])
        r[ad] = ist(ort); r[ad]["tek_kare_ortalama_m"] = round(sum(tk) / len(tk), 2)
    sonuc[str(h)] = r
json.dump(sonuc, open("/home/claude/rapor/ek_sim.json", "w"), indent=2)
print(json.dumps(sonuc, indent=1))
