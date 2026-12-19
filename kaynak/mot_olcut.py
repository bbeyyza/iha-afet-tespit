"""mot_olcut.py – Çoklu nesne takibi ölçütleri (MOTA, IDF1, kimlik değişimi, sayım).

Girdi: her kare için (kimlikler, kutular) çiftleri. Kutular [x1, y1, x2, y2] piksel.
Eşleşme ölçütü: IoU >= 0,5 (CLEAR-MOT ve IDF1 tanımlarındaki standart eşik).
"""
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrisi(a, b):
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    kesisim = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    alan_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    alan_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return kesisim / (alan_a[:, None] + alan_b[None, :] - kesisim + 1e-9)


def degerlendir(gercek, tahmin, esik=0.5, en_az_kare=3):
    """gercek, tahmin: {kare_no: (kimlik_listesi, kutu_dizisi)} sözlükleri."""
    n_gt = n_pr = tp = fp = fn = idsw = 0
    son_eslesme = {}
    ortak = defaultdict(int)
    iz_kare = defaultdict(int)
    gercek_kimlikler = set()
    for k in sorted(gercek):
        gi, gb = gercek[k]
        pi, pb = tahmin.get(k, ([], np.zeros((0, 4))))
        gi, pi = list(gi), list(pi)
        n_gt += len(gi)
        n_pr += len(pi)
        gercek_kimlikler.update(gi)
        for p in pi:
            iz_kare[p] += 1
        eslesen = []
        if gi and pi:
            M = iou_matrisi(gb, pb)
            for a, b in zip(*np.where(M >= esik)):
                ortak[(gi[a], pi[b])] += 1
            r, c = linear_sum_assignment(-M)
            eslesen = [(a, b) for a, b in zip(r, c) if M[a, b] >= esik]
        tp += len(eslesen)
        fn += len(gi) - len(eslesen)
        fp += len(pi) - len(eslesen)
        for a, b in eslesen:
            g, p = gi[a], pi[b]
            if g in son_eslesme and son_eslesme[g] != p:
                idsw += 1
            son_eslesme[g] = p
    idtp = 0.0
    if ortak:
        gl = sorted({g for g, _ in ortak}); pl = sorted({p for _, p in ortak})
        gx = {g: i for i, g in enumerate(gl)}; px = {p: i for i, p in enumerate(pl)}
        C = np.zeros((len(gl), len(pl)))
        for (g, p), n in ortak.items():
            C[gx[g], px[p]] = n
        r, c = linear_sum_assignment(-C)
        idtp = float(C[r, c].sum())
    iz_sayisi = sum(1 for n in iz_kare.values() if n >= en_az_kare)
    return {
        "gercek_kutu": n_gt, "tahmin_kutu": n_pr,
        "kesinlik": round(tp / (tp + fp), 3) if tp + fp else 0.0,
        "duyarlilik": round(tp / (tp + fn), 3) if tp + fn else 0.0,
        "MOTA": round(1 - (fn + fp + idsw) / n_gt, 3) if n_gt else 0.0,
        "IDF1": round(2 * idtp / (n_gt + n_pr), 3) if n_gt + n_pr else 0.0,
        "kimlik_degisimi": idsw,
        "gercek_kisi": len(gercek_kimlikler),
        "sayilan_kisi": iz_sayisi,
        "sayilan_gercek_orani": round(iz_sayisi / len(gercek_kimlikler), 2) if gercek_kimlikler else 0.0,
    }
