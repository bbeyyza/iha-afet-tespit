"""
sistem.py – Uçtan uca işleme hattı

Video + uçuş telemetrisi  ->  kişi tespiti  ->  takip  ->  hasar (sahne) sınıflandırması
                          ->  coğrafi konum  ->  sayım  ->  CSV / GeoJSON / işaretli video

Kullanım (Colab veya kendi bilgisayarınızda):
    python sistem.py --video demo.mp4 --kisi-model kazazede.pt --hasar-model hasar.pt \
                     --telemetri ucus.csv --cikti sonuc/

Telemetri dosyası yoksa sabit (varsayılan) telemetri kullanılır ve bu durum ozet.json'a yazılır:
    python sistem.py --video demo.mp4 --kisi-model kazazede.pt --varsayilan-telemetri \
                     --enlem 40.55 --boylam 34.95 --irtifa 40 --yaw 0 --pitch 45 --hfov 84

Telemetri CSV sütunları:  zaman_s, enlem, boylam, irtifa_m, yaw_deg, pitch_deg
Ara kareler için telemetri doğrusal olarak enterpole edilir.

Üretilen dosyalar (--cikti klasörü):
    tespitler.csv      kare kare tüm izlenen tespitler ve yer konumları
    hedefler.csv       her iz için tek satır: ortanca konum, güven, görülme süresi, sayılıp sayılmadığı
    hedefler.geojson   sayılan hedefler (CBS yazılımlarında ve panelde açılır)
    hasar.csv          saniyede bir sahne sınıfı ve olasılığı
    ozet.json          ayarlar, sayım, hız ve varsayımlar
    isaretli.mp4       kutular, iz numaraları, sayaç ve sahne sınıfı çizilmiş video
"""
import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from konum import mesafe_m, piksel_to_latlon  # noqa: E402

HASAR_TR = {"collapsed_building": "Yıkık bina", "fire": "Yangın", "flooded_areas": "Sel",
            "traffic_incident": "Trafik kazası", "normal": "Normal"}


# --------------------------------------------------------------------------- telemetri
class Telemetri:
    """Zamana göre İHA konumu ve kamera açısı. CSV'den okunur ya da sabit verilir."""

    ALANLAR = ["enlem", "boylam", "irtifa_m", "yaw_deg", "pitch_deg"]

    def __init__(self, satirlar, varsayilan=False):
        self.t = np.array([s["zaman_s"] for s in satirlar], float)
        self.d = {a: np.array([s[a] for s in satirlar], float) for a in self.ALANLAR}
        self.varsayilan = varsayilan

    @classmethod
    def csv_den(cls, yol):
        import pandas as pd
        df = pd.read_csv(yol).sort_values("zaman_s")
        eksik = {"zaman_s", *cls.ALANLAR} - set(df.columns)
        if eksik:
            raise ValueError(f"Telemetri dosyasında eksik sütun: {sorted(eksik)}")
        return cls(df.to_dict("records"))

    @classmethod
    def sabit(cls, enlem, boylam, irtifa, yaw, pitch, hiz_ms=0.0, sure_s=3600.0):
        """Sabit irtifa ve yönde, isteğe bağlı sabit hızla düz uçuş."""
        dN = hiz_ms * sure_s * math.cos(math.radians(yaw))
        dE = hiz_ms * sure_s * math.sin(math.radians(yaw))
        enlem2 = enlem + math.degrees(dN / 6378137.0)
        boylam2 = boylam + math.degrees(dE / (6378137.0 * math.cos(math.radians(enlem))))
        s = [{"zaman_s": 0.0, "enlem": enlem, "boylam": boylam, "irtifa_m": irtifa, "yaw_deg": yaw, "pitch_deg": pitch},
             {"zaman_s": sure_s, "enlem": enlem2, "boylam": boylam2, "irtifa_m": irtifa, "yaw_deg": yaw, "pitch_deg": pitch}]
        return cls(s, varsayilan=True)

    def an(self, t):
        """t saniyesindeki telemetri (doğrusal enterpolasyon; yaw açısı 360° sarmalanarak)."""
        o = {a: float(np.interp(t, self.t, self.d[a])) for a in self.ALANLAR if a != "yaw_deg"}
        yaw = np.unwrap(np.radians(self.d["yaw_deg"]))
        o["yaw_deg"] = math.degrees(float(np.interp(t, self.t, yaw))) % 360
        return o


# --------------------------------------------------------------------------- modeller
class KisiTespit:
    """YOLO kişi modeli; isteğe bağlı olarak her N karede bir SAHI dilimli çıkarım."""

    def __init__(self, agirlik, guven=0.1, imgsz=1280, sahi_her=0, dilim=640, cihaz=None):
        from ultralytics import YOLO
        import torch
        self.cihaz = cihaz or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.yolo = YOLO(agirlik)
        self.guven, self.imgsz, self.sahi_her, self.dilim = guven, imgsz, sahi_her, dilim
        self.sahi = None
        if sahi_her:
            from sahi import AutoDetectionModel
            for tur in ("ultralytics", "yolov8"):
                try:
                    self.sahi = AutoDetectionModel.from_pretrained(model_type=tur, model_path=agirlik,
                                                                   confidence_threshold=guven, device=self.cihaz,
                                                                   image_size=dilim)
                    break
                except Exception:
                    continue

    def __call__(self, kare, kare_no):
        """Dönüş: (N, 4) xyxy kutular ve (N,) güvenler."""
        if self.sahi is not None and kare_no % self.sahi_her == 0:
            from sahi.predict import get_sliced_prediction
            s = get_sliced_prediction(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB), self.sahi,
                                      slice_height=self.dilim, slice_width=self.dilim,
                                      overlap_height_ratio=0.2, overlap_width_ratio=0.2, verbose=0)
            p = [o for o in s.object_prediction_list if o.category.id == 0]
            if not p:
                return np.zeros((0, 4)), np.zeros(0)
            return (np.array([o.bbox.to_xyxy() for o in p], float), np.array([o.score.value for o in p], float))
        r = self.yolo(kare, conf=self.guven, imgsz=self.imgsz, classes=[0], device=self.cihaz,
                      half=self.cihaz.startswith("cuda"), verbose=False)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()


def _ul_yap(cls, a, fps):
    """Ultralytics sürümleri arasında kurucu imzası değişebildiği için kare hızı uygun adla verilir."""
    import inspect
    prm = inspect.signature(cls.__init__).parameters
    for k in ("frame_rate", "fps"):
        if k in prm:
            return cls(a, **{k: int(round(fps))})
    return cls(a)


class Takipci:
    """Takipçi sarmalayıcısı.
    botsort   : BoT-SORT + kamera hareketi telafisi (GMC) – test dizilerinde en yüksek IDF1 (varsayılan)
    bytetrack : ByteTrack (supervision) – daha hızlı, kimlik değişimi daha fazla
    Ayarlar (eşik 0,6, tampon 30 kare) BC defterinde ayar dizilerinde seçilmiştir."""

    def __init__(self, fps, tur="botsort", esik=0.6, tampon=30, gmc=True):
        self.tur = tur
        if tur == "bytetrack":
            import supervision as sv
            self.sv = sv
            self.t = sv.ByteTrack(track_activation_threshold=esik, lost_track_buffer=tampon, frame_rate=int(round(fps)))
            return
        import types
        import yaml
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.utils.checks import check_yaml
        a = yaml.safe_load(open(check_yaml("botsort.yaml")))
        a.update(track_high_thresh=esik, new_track_thresh=esik, track_low_thresh=0.1, track_buffer=tampon,
                 with_reid=False, gmc_method=a.get("gmc_method", "sparseOptFlow") if gmc else "none")
        self.t = _ul_yap(BOTSORT, types.SimpleNamespace(**a), fps)

    def __call__(self, kutular, guvenler, kare=None):
        bos = (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))
        if self.tur == "bytetrack":
            sv = self.sv
            d = sv.Detections(xyxy=kutular.astype(np.float32), confidence=guvenler.astype(np.float32),
                              class_id=np.zeros(len(kutular), int))
            d = self.t.update_with_detections(d)
            if d.tracker_id is None or len(d) == 0:
                return bos
            return d.xyxy, d.confidence, d.tracker_id.astype(int)
        from ultralytics.engine.results import Boxes
        veri = (np.concatenate([kutular, guvenler[:, None], np.zeros((len(kutular), 1))], 1).astype(np.float32)
                if len(kutular) else np.zeros((0, 6), np.float32))
        o = np.asarray(self.t.update(Boxes(veri, kare.shape[:2]), kare))
        if len(o) == 0:
            return bos
        return o[:, :4], o[:, 5], o[:, 4].astype(int)


class HasarSiniflandirici:
    def __init__(self, agirlik, cihaz=None):
        from ultralytics import YOLO
        self.m = YOLO(agirlik)
        self.cihaz = cihaz

    def __call__(self, kare):
        r = self.m(kare, imgsz=224, verbose=False, device=self.cihaz)[0]
        olas = r.probs.data.cpu().numpy()
        return {self.m.names[i]: float(p) for i, p in enumerate(olas)}


# --------------------------------------------------------------------------- yardımcılar
def izleri_birlestir(hedefler, yaricap_m=2.0, en_fazla_bosluk_s=3.0):
    """Konum tabanlı birleştirme: kısa süre kaybolup yeni numarayla geri gelen kişiyi tek sayar.
    Zamanda çakışmayan, biri bittikten en fazla 'en_fazla_bosluk_s' saniye sonra başlayan ve
    ortanca konumları 'yaricap_m' metreden yakın olan izler aynı kişiye atanır."""
    sira = sorted(hedefler, key=lambda h: h["ilk_s"])
    grup = {}
    for i, h in enumerate(sira):
        grup[h["takip_id"]] = h["takip_id"]
        for g in reversed(sira[:i]):
            if g["son_s"] < h["ilk_s"] <= g["son_s"] + en_fazla_bosluk_s and \
                    mesafe_m(g["enlem"], g["boylam"], h["enlem"], h["boylam"]) <= yaricap_m:
                grup[h["takip_id"]] = grup[g["takip_id"]]
                break
    return grup


def geojson_yaz(hedefler, yol):
    oz = [{"type": "Feature",
           "geometry": {"type": "Point", "coordinates": [round(h["boylam"], 7), round(h["enlem"], 7)]},
           "properties": {k: h[k] for k in ("kisi_id", "takip_id", "guven", "kare_sayisi", "ilk_s", "son_s")}}
          for h in hedefler]
    with open(yol, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": oz}, f, ensure_ascii=False, indent=1)


def renk(i):
    np.random.seed(int(i) * 7 + 3)
    return tuple(int(c) for c in np.random.randint(60, 255, 3))


def yazi(img, metin, xy, olcek=0.6, renk_=(255, 255, 255), kalin=1, zemin=(0, 0, 0)):
    (w, h), b = cv2.getTextSize(metin, cv2.FONT_HERSHEY_SIMPLEX, olcek, kalin)
    x, y = xy
    cv2.rectangle(img, (x - 2, y - h - 4), (x + w + 2, y + b), zemin, -1)
    cv2.putText(img, metin, (x, y), cv2.FONT_HERSHEY_SIMPLEX, olcek, renk_, kalin, cv2.LINE_AA)


def ascii_tr(s):
    """OpenCV yazı tipi Türkçe karakter çizemez; video üzerindeki yazılar için sadeleştirir."""
    return s.translate(str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU"))


# --------------------------------------------------------------------------- ana hat
def calistir(video, cikti, tespit, takip, telemetri, hfov=84.0, hasar=None, hasar_her_s=1.0,
             en_az_sure_s=1.7, birlestir_m=2.0, max_kare=None, video_yaz=True, ilerleme=True):
    os.makedirs(cikti, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    en_az_kare = max(1, int(round(en_az_sure_s * fps)))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    toplam = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_kare:
        toplam = min(toplam, max_kare) if toplam else max_kare

    gecici = os.path.join(cikti, "_gecici.mp4")
    vw = cv2.VideoWriter(gecici, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)) if video_yaz else None

    satirlar, hasar_satir = [], []
    iz_kare = defaultdict(list)
    goruldu = set()
    son_hasar, hasar_adim = None, max(1, int(round(hasar_her_s * fps)))
    sure_tespit = sure_takip = sure_hasar = 0.0
    k = 0
    t_bas = time.time()
    while True:
        ok, kare = cap.read()
        if not ok or (max_kare and k >= max_kare):
            break
        t = k / fps
        tel = telemetri.an(t)

        t0 = time.time(); kutular, guvenler = tespit(kare, k); sure_tespit += time.time() - t0
        t0 = time.time(); kutular, guvenler, kimlik = takip(kutular, guvenler, kare); sure_takip += time.time() - t0

        if hasar is not None and k % hasar_adim == 0:
            t0 = time.time(); olas = hasar(kare); sure_hasar += time.time() - t0
            en = max(olas, key=olas.get)
            son_hasar = (en, olas[en])
            hasar_satir.append({"zaman_s": round(t, 2), "sinif": HASAR_TR.get(en, en), "olasilik": round(olas[en], 4),
                                **{HASAR_TR.get(a, a): round(p, 4) for a, p in olas.items()}})

        for (x1, y1, x2, y2), g, i in zip(kutular, guvenler, kimlik):
            u, v = (x1 + x2) / 2, y2            # kişinin ayak noktası (kutunun alt ortası)
            ll = piksel_to_latlon(u, v, W, H, tel["enlem"], tel["boylam"], tel["irtifa_m"],
                                  tel["yaw_deg"], hfov, tel["pitch_deg"])
            if ll is None:
                continue
            satirlar.append({"kare": k, "zaman_s": round(t, 3), "takip_id": int(i), "guven": round(float(g), 4),
                             "x1": round(float(x1), 1), "y1": round(float(y1), 1), "x2": round(float(x2), 1),
                             "y2": round(float(y2), 1), "enlem": round(ll[0], 7), "boylam": round(ll[1], 7)})
            iz_kare[int(i)].append((t, ll[0], ll[1], float(g)))

        if vw is not None:
            goruldu.update(i for i in iz_kare if len(iz_kare[i]) >= en_az_kare)
            for (x1, y1, x2, y2), i in zip(kutular.astype(int), kimlik):
                c = renk(i)
                cv2.rectangle(kare, (x1, y1), (x2, y2), c, 2)
                yazi(kare, str(int(i)), (x1, max(12, y1 - 3)), 0.45, (0, 0, 0), 1, c)
            yazi(kare, f"Kare {k}  |  Anlik kisi: {len(kimlik)}  |  Sayilan: {len(goruldu)}", (10, 28), 0.7)
            if son_hasar:
                yazi(kare, ascii_tr(f"Sahne: {HASAR_TR.get(son_hasar[0], son_hasar[0])} ({son_hasar[1]:.2f})"), (10, 58), 0.7)
            etiket = "VARSAYILAN telemetri" if telemetri.varsayilan else "Telemetri"
            yazi(kare, f"{etiket}: {tel['enlem']:.5f}, {tel['boylam']:.5f}  h={tel['irtifa_m']:.0f} m  "
                       f"yaw={tel['yaw_deg']:.0f}  pitch={tel['pitch_deg']:.0f}", (10, H - 12), 0.55)
            vw.write(kare)
        k += 1
        if ilerleme and k % 50 == 0:
            print(f"\r{k}/{toplam or '?'} kare", end="", flush=True)
    cap.release()
    if ilerleme:
        print()
    gecen = time.time() - t_bas

    # İz özetleri: ortanca konum (karelere yayılmış konum hatasını azaltır)
    hedefler = []
    for i, v in iz_kare.items():
        a = np.array(v)
        hedefler.append({"takip_id": i, "enlem": float(np.median(a[:, 1])), "boylam": float(np.median(a[:, 2])),
                         "guven": round(float(a[:, 3].mean()), 4), "kare_sayisi": len(v),
                         "ilk_s": round(float(a[:, 0].min()), 2), "son_s": round(float(a[:, 0].max()), 2),
                         "konum_yayilimi_m": round(float(np.median([mesafe_m(np.median(a[:, 1]), np.median(a[:, 2]), x, y)
                                                                    for x, y in a[:, 1:3]])), 2)})
    sayilan = [h for h in hedefler if h["kare_sayisi"] >= en_az_kare]
    grup = izleri_birlestir(sayilan, birlestir_m) if birlestir_m else {h["takip_id"]: h["takip_id"] for h in sayilan}
    kisi_no = {g: n + 1 for n, g in enumerate(sorted(set(grup.values())))}
    for h in hedefler:
        h["sayildi"] = h["takip_id"] in grup
        h["kisi_id"] = kisi_no[grup[h["takip_id"]]] if h["sayildi"] else None
        h["sinif"] = 0
        h["enlem"], h["boylam"] = round(h["enlem"], 7), round(h["boylam"], 7)

    import pandas as pd
    pd.DataFrame(satirlar).to_csv(os.path.join(cikti, "tespitler.csv"), index=False)
    pd.DataFrame(hedefler).sort_values("takip_id").to_csv(os.path.join(cikti, "hedefler.csv"), index=False)
    geojson_yaz([h for h in hedefler if h["sayildi"]], os.path.join(cikti, "hedefler.geojson"))
    if hasar_satir:
        pd.DataFrame(hasar_satir).to_csv(os.path.join(cikti, "hasar.csv"), index=False)

    ozet = {"video": str(video), "kare": k, "fps_video": round(fps, 2), "cozunurluk": f"{W}x{H}",
            "isleme_fps": round(k / gecen, 2) if gecen else None,
            "ms_kare": {"tespit": round(1000 * sure_tespit / max(k, 1), 1), "takip": round(1000 * sure_takip / max(k, 1), 1),
                        "hasar": round(1000 * sure_hasar / max(len(hasar_satir), 1), 1) if hasar_satir else None},
            "iz_sayisi": len(hedefler), "en_az_sure_s": en_az_sure_s, "en_az_kare": en_az_kare, "sayilan_iz": len(sayilan),
            "birlestirme_yaricapi_m": birlestir_m, "sayilan_kisi": len(kisi_no),
            "sahne_sinifi": (Counter(h["sinif"] for h in hasar_satir).most_common(1)[0][0] if hasar_satir else None),
            "telemetri": "varsayılan (sabit, gerçek uçuş verisi değil)" if telemetri.varsayilan else "dosyadan",
            "hfov_deg": hfov,
            "varsayimlar": ["Zemin düzdür", "Kişinin yer konumu kutunun alt ortasından hesaplanır",
                            "İz konumu karelerdeki konumların ortancasıdır"]}
    with open(os.path.join(cikti, "ozet.json"), "w", encoding="utf-8") as f:
        json.dump(ozet, f, ensure_ascii=False, indent=2)

    if vw is not None:
        vw.release()
        son = os.path.join(cikti, "isaretli.mp4")
        r = os.system(f'ffmpeg -y -loglevel error -i "{gecici}" -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p "{son}"')
        if r == 0:
            os.remove(gecici)
        else:
            os.replace(gecici, son)
    return ozet


def main():
    a = argparse.ArgumentParser(description="İHA videosunda kişi tespiti, takip, hasar sınıflandırması ve konumlandırma")
    a.add_argument("--video", required=True)
    a.add_argument("--kisi-model", required=True)
    a.add_argument("--hasar-model")
    a.add_argument("--cikti", default="sonuc")
    a.add_argument("--telemetri", help="zaman_s, enlem, boylam, irtifa_m, yaw_deg, pitch_deg sütunlu CSV")
    a.add_argument("--varsayilan-telemetri", action="store_true")
    a.add_argument("--enlem", type=float, default=40.5506)
    a.add_argument("--boylam", type=float, default=34.9556)
    a.add_argument("--irtifa", type=float, default=40.0)
    a.add_argument("--yaw", type=float, default=0.0)
    a.add_argument("--pitch", type=float, default=90.0, help="90 = tam aşağı (kuş bakışı)")
    a.add_argument("--hiz", type=float, default=0.0, help="varsayılan telemetride düz uçuş hızı (m/s)")
    a.add_argument("--hfov", type=float, default=84.0)
    a.add_argument("--takipci", choices=["botsort", "bytetrack"], default="botsort")
    a.add_argument("--esik", type=float, default=0.6, help="takipçinin iz başlatma/eşleştirme eşiği")
    a.add_argument("--gmc-kapali", action="store_true", help="kamera hareketi telafisini kapatır (daha hızlı)")
    a.add_argument("--imgsz", type=int, default=1280)
    a.add_argument("--sahi-her", type=int, default=0, help="her N karede bir SAHI (0 = kapalı)")
    a.add_argument("--en-az-sure", type=float, default=1.7, help="sayılmak için izin en az görünme süresi (s)")
    a.add_argument("--birlestir-m", type=float, default=2.0)
    a.add_argument("--max-kare", type=int)
    a.add_argument("--video-yazma", action="store_true")
    o = a.parse_args()
    if o.telemetri:
        tel = Telemetri.csv_den(o.telemetri)
    elif o.varsayilan_telemetri:
        tel = Telemetri.sabit(o.enlem, o.boylam, o.irtifa, o.yaw, o.pitch, o.hiz)
    else:
        a.error("--telemetri veya --varsayilan-telemetri verilmelidir")
    cap = cv2.VideoCapture(o.video); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; cap.release()
    ozet = calistir(o.video, o.cikti, KisiTespit(o.kisi_model, 0.1, o.imgsz, o.sahi_her),
                    Takipci(fps, o.takipci, o.esik, gmc=not o.gmc_kapali), tel,
                    hfov=o.hfov, hasar=HasarSiniflandirici(o.hasar_model) if o.hasar_model else None,
                    en_az_sure_s=o.en_az_sure, birlestir_m=o.birlestir_m, max_kare=o.max_kare,
                    video_yaz=not o.video_yazma)
    print(json.dumps(ozet, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
