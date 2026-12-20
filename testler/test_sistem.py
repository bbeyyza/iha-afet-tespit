import sys, json, numpy as np, cv2, pandas as pd
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "kaynak"))
import sistem
from konum import latlon_to_piksel, mesafe_m
W,H,fps,N=1344,756,30,120
# yerde sabit 3 kişi; İHA kuzeye 5 m/s uçuyor, 40 m, kuş bakışı
lat0,lon0=40.55,34.95
tel=sistem.Telemetri.sabit(lat0,lon0,40,0,90,hiz_ms=5)
kisiler={1:(lat0+0.0001,lon0+0.00005),2:(lat0+0.00015,lon0-0.0001),3:(lat0+0.0002,lon0)}
vw=cv2.VideoWriter("v.mp4",cv2.VideoWriter_fourcc(*"mp4v"),fps,(W,H))
for k in range(N): vw.write(np.full((H,W,3),90,np.uint8))
vw.release()
def tespit(kare,k):
    t=k/fps; s=tel.an(t); B=[];G=[]
    for i,(la,lo) in kisiler.items():
        p=latlon_to_piksel(la,lo,W,H,s["enlem"],s["boylam"],40,0,84,90)
        if p and 0<=p[0]<W and 10<=p[1]<H:
            B.append([p[0]-5,p[1]-20,p[0]+5,p[1]]);G.append(0.8)
    return np.array(B,float).reshape(-1,4),np.array(G)
ids=iter(())
def takip(B,G,kare=None):  # kimliği konum sırasına göre değil, gerçek kişiye göre ver (test için)
    return B,G,np.arange(1,len(B)+1)
# gerçek kimlik: takip fonksiyonu sırayı korur; kişiler görünür kaldıkça sıra sabit
oz=sistem.calistir("v.mp4","out",tespit,takip,tel,hfov=84,en_az_sure_s=0.8,ilerleme=False)
print(json.dumps(oz,ensure_ascii=False)[:400])
h=pd.read_csv("out/hedefler.csv"); print(h[["takip_id","enlem","boylam","kare_sayisi","konum_yayilimi_m","sayildi","kisi_id"]])
for i,(la,lo) in kisiler.items():
    print(i, "en yakın hedefe uzaklık (m):", round(min(mesafe_m(la,lo,r.enlem,r.boylam) for r in h.itertuples()),3))
# birleştirme testi
hs=[{"takip_id":1,"ilk_s":0,"son_s":2,"enlem":lat0,"boylam":lon0},{"takip_id":2,"ilk_s":3,"son_s":5,"enlem":lat0+0.000005,"boylam":lon0},
    {"takip_id":3,"ilk_s":1,"son_s":4,"enlem":lat0,"boylam":lon0},{"takip_id":4,"ilk_s":2.5,"son_s":5,"enlem":lat0+0.001,"boylam":lon0}]
print("birleştirme:",sistem.izleri_birlestir(hs,2.0))
t=sistem.Telemetri([{"zaman_s":0,"enlem":0,"boylam":0,"irtifa_m":10,"yaw_deg":350,"pitch_deg":90},{"zaman_s":1,"enlem":0,"boylam":0,"irtifa_m":10,"yaw_deg":10,"pitch_deg":90}])
print("yaw sarma (0 olmalı):", round(t.an(0.5)["yaw_deg"],3)%360)
