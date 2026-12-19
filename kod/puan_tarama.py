"""Yıldız eşiği ile yakalanan/atlanacak metinlerin, her iki kodlayıcı ve sabit alt kümelerde sayımı."""
import csv,collections,math
from pathlib import Path
from statistics import NormalDist
import os
root = Path(__file__).resolve().parents[1]
source = Path(os.environ.get("ANALIZ_VERI",root/"yerel/nihai_yorum_veri_seti.csv"))
target = Path(os.environ.get("ANALIZ_CIKTI",root/"sonuclar/analiz"))
target.mkdir(parents=True, exist_ok=True)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: yield from csv.DictReader(f)
def wilson(x,n):
    if n==0:return ['','']
    z=NormalDist().inv_cdf(.975);p=x/n
    return [round(100*(x+z*z/2+i*z*math.sqrt(x*(1-p)+z*z/4))/(n+z*z),5) for i in [-1,1]]
C=collections.defaultdict(collections.Counter)
watch={s['kaynak_satır_numarası'] for s in read(source.parent/'inceleme_listesi.csv')}
for s in read(source):
    app=s['uygulama_adı'];p=int(s['puan'])
    rec={k:(s['kodlayıcı_'+k+'_duygu_kodu']=='S1.2',any(n.strip().startswith('N1.') for n in s['kodlayıcı_'+k+'_niyet_kodları'].split(';'))) for k in ['a','b']}
    rec['ikisi']=tuple(a and b for a,b in zip(rec['a'],rec['b']))
    grps=['Tümü']
    if s['kaynak_satır_numarası'] not in watch:grps.append('İnceleme adayları hariç')
    if s['aynı_metin_puan_tekrarı_mı']=='0':grps.append('Tekrar grupları hariç')
    if int(s['yorum_kelime_sayısı'])>=3:grps.append('En az üç sözcük')
    if s['mağaza']=='Google Play':grps.append('Google Play')
    if s['mağaza']=='Apple App Store':grps.append('Apple App Store')
    if '2026-03-24'<=s['yorum_tarihi'][:10]<='2026-05-16' and s['mağaza']=='Google Play':grps.append('Ortak tarihler, Google Play')
    for grp in grps:
        for unit in (app,'Tümü'):
            c=C[grp,unit]
            c['n',p]+=1
            for k,(neg,pr) in rec.items():
                if neg:c[k,'Olumsuz',p]+=1
                if pr:c[k,'Sorun',p]+=1
with (target/'t36_puan_taramasi.csv').open('w',encoding='utf-8',newline='') as f:
    wr=csv.writer(f);wr.writerow(['küme','uygulama','kodlayıcı','ölçü','n','en_yüksek_taranan_puan','taranan','toplam_etiketli','yakalanan','dışarıda_kalan','dışarıda_yüzde','Wilson_alt','Wilson_üst'])
    for (grp,unit),c in C.items():
        for k in ['a','b','ikisi']:
            for metric in ['Olumsuz','Sorun']:
                counts=[c[k,metric,p] for p in range(1,6)]
                n=sum(c['n',p] for p in range(1,6));cnt=sum(counts)
                for th in [1,2,3,4]:
                    a=sum(counts[:th]);b=cnt-a
                    wr.writerow([grp,unit,k,metric,n,th,sum(c['n',p] for p in range(1,th+1)),cnt,a,b,round(100*b/cnt,5) if cnt else '',*wilson(b,cnt)])
                    if th==2 and unit=='Tümü' and (grp=='Tümü' or k=='b' and metric=='Sorun'):print(grp,k,metric,cnt,a,b,round(100*b/cnt,2),wilson(b,cnt))
