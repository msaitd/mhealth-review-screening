"""Ek paketteki sayımlardan ana sonuçları kontrol eder. Gereksinim Python 3.10+."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

import argparse
base = Path(__file__).resolve().parents[1]


def check(value, name):
    if not value:
        raise ValueError(f"Tutarsız alan • {name}")


def read(prefix):
    file, = (base / 'analiz').glob(prefix + '_*.csv')
    with file.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream, strict=True))


def wilson(x, n):
    z = NormalDist().inv_cdf(0.975)
    p = x/n
    den = 1+z*z/n
    return tuple(100*(p+z*z/(2*n)+sign*z*math.sqrt((p*(1-p)+z*z/(4*n))/n))/den
                 for sign in (-1, 1))


def fmt(v):
    return f'{v:.2f}'.replace('.', ',')


def report(title, x, n):
    low, high = wilson(x, n)
    print(f'{title}   {x:,}/{n:,}'.replace(',', '.') +
          f'   %{fmt(100*x/n)}   %95 GA {fmt(low)}–{fmt(high)}')


def main():
    manifest = base / 'SHA256.txt'
    if manifest.is_file():
        lines = manifest.read_text(encoding='utf-8').splitlines()
        for line in lines:
            checksum, name = line.split('  ', 1)
            path = (base / name).resolve()
            check(path.is_relative_to(base), name)
            check(hashlib.sha256(path.read_bytes()).hexdigest() == checksum, name)
        print(f'{len(lines)} dosyanın SHA-256 değeri eşleşti.')
    stars = read('t31c')
    check(sorted(int(r['puan']) for r in stars) == [1,2,3,4,5], 'puan')
    def total(field, a=1, b=5):
        return sum(int(r[field]) for r in stars if a <= int(r['puan']) <= b)
    overall, = read('t28b')
    for key in ['n','N1','olumsuz','olumlu','N1_olumsuz','T1','tema','ters','aday']:
        check(total(key) == int(overall[key]), key)
    def audit(name):
        with (base/'denetim'/name).open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream, strict=True))
    counts = json.loads((base/'denetim/ikinci_kayit_kontrolu.json').read_text(encoding='utf-8-sig'))
    why, by_app = audit('ikinci_neden.csv'), audit('ikinci_uygulama.csv')
    effect = audit('ikinci_etki.csv')
    for entries in [why,by_app]:
        for rec in entries:
            check(int(rec['kayıt'])==int(rec['korunan'])+int(rec['değişen']), 'ikinci okuma')
        for col in list(entries[-1])[1:]:
            check(sum(int(rec[col]) for rec in entries[:-1])==int(entries[-1][col])==int(why[-1][col]), col)
    for col in list(effect[0])[1:]:
        check(int(effect[0][col])==sum(int(x[col]) for x in effect[1:4])==sum(int(x[col]) for x in effect[4:]),col)
    for e in effect:
        check(int(e['önce_N1'])+int(e['eklendi'])-int(e['çıktı'])==int(e['sonra_N1']),e['grup'])
    e=effect[0]
    check(counts['toplam']==total('n')==counts['karar']+counts['ek'], 'kapsam')
    check(counts['karar']==int(why[-1]['kayıt'])==int(e['incelendi']), 'karar')
    check(counts['değişti']==int(why[-1]['değişen'])==int(e['değişti']), 'düzeltme')
    check(counts['N1_değişti']==int(why[-1]['N1_eklendi'])+int(why[-1]['N1_kalktı'])==int(e['eklendi'])+int(e['çıktı']), 'N1 farkı')
    audit2 = json.loads((base/'denetim/tekrar_denetimi.json').read_text(encoding='utf-8-sig'))
    after = audit('tekrar_etkisi.csv')
    cats = audit('tekrar_nedenleri.csv')
    for key in list(after[0])[1:]:
        check(int(after[0][key])==sum(int(r[key]) for r in after[1:4])==sum(int(r[key]) for r in after[4:]),key)
    for old,new in zip(effect,after,strict=True):
        check(old['grup']==new['grup'] and old['sonra_N1']==new['önceki_N1'] and old['sonra_3_5']==new['önceki_3_5'],old['grup'])
        check(int(new['önceki_N1'])+int(new['eklendi'])-int(new['kaldırıldı'])==int(new['son_N1']),new['grup'])
    end=after[0]
    check(total('N1')==int(end['son_N1']) and total('N1',3)==int(end['son_3_5']), 'düzeltilmiş N1')
    check(sum(int(z['değişti']) for z in cats)==audit2['değişti']==int(end['düzeltildi']),'tekrar düzeltmesi')
    check(counts['karar']+audit2['incelendi']-audit2['önceki_listede']==audit2['toplam_incelenen'],'iki aşama')
    check(counts['değişti']+audit2['değişti']==audit2['ilk_koda_göre_değişti'],'net değişim')
    check(audit2['son_N1_farklı_grup']==0,'N1 tekrarı')
    print(f"İkinci okuma {counts['karar']} kayıt, {counts['değişti']} düzeltme. Tekrar incelemesi {audit2['incelendi']} kayıt, {audit2['değişti']} düzeltme.")
    cases=audit('tekrar_duyarliligi.csv')
    for rowcase,extra in zip(cases,[[],[0],[1],[0,1],[-1]],strict=True):
        amt=sum((1 if j>=0 else -1)*int(cats[j]['satır']) for j in extra)
        num=sum((1 if j>=0 else -1)*int(cats[j]['üç_ve_üstü']) for j in extra)
        n1=total('N1')+amt
        hi=total('N1',3)+num
        check(n1==int(rowcase['N1']) and hi==int(rowcase['dışarıda']) and abs(100*hi/n1-float(rowcase['yüzde']))<1e-6,rowcase['senaryo'])
    strata = read('t29b')
    apps = read('t28')
    check(len(strata) == 6 and len(apps) == 3, 'uygulama ve mağaza')
    for row in apps:
        cells = [r for r in strata if r['uyg']==row['uyg']]
        check(sum(int(r[k]) for r in cells for k in ['Olumlu','Nötr','Karışık','Olumsuz']) == int(row['n']), row['uyg'])
        check(sum(int(r['Olumsuz']) for r in cells) == int(row['olumsuz']), row['uyg'])
    scenarios = read('t36')
    keys = ('küme','uygulama','kodlayıcı','ölçü','en_yüksek_taranan_puan')
    sc = {tuple(r[k] for k in keys):r for r in scenarios}
    check(len(sc) == len(scenarios), 'tekil senaryolar')
    for key,r in sc.items():
        n,c,t,g,x = (int(r[k]) for k in ['n','taranan','toplam_etiketli','yakalanan','dışarıda_kalan'])
        check(0<=g<=c<=n and 0<=x<=n-c and g+x==t, key)
        if t:
            for field,value in zip(('dışarıda_yüzde','Wilson_alt','Wilson_üst'),(100*x/t,*wilson(x,t))):
                check(abs(value-float(r[field])) < .000006, (key,field))
    def row(th=2, method='b', outcome='Sorun', group='Tümü'):
        return sc[group, 'Tümü', method, outcome, str(th)]
    for threshold in range(1,5):
        for metric,field in [('Sorun','N1'),('Olumsuz','olumsuz')]:
            r = row(threshold, outcome=metric)
            check(total('n',1,threshold)==int(r['taranan']), 'tarama boyutu')
            check(total(field,1,threshold)==int(r['yakalanan']), 'kapsanan')
            check(total(field,threshold+1)==int(r['dışarıda_kalan']), 'dışarıda kalan')
    print(f'{len(sc)} senaryoda sayımlar ve tanımlı Wilson aralıkları tutarlı.')
    report('Sorun bildirimi',total('N1'),total('n'))
    report('1–2 yıldız taramasının dışında kalan',total('N1',3),total('N1'))
    report('1–3 yıldız taramasının dışında kalan',total('N1',4),total('N1'))
    report('Yüksek puanda olumsuz metin',total('olumsuz',4),total('n',4))
    report('Yüksek puanda sorun bildirimi',total('N1',4),total('n',4))
    for title,r in [('İki yöntemin ortak bildirimleri',row(method='ikisi')),
                    ('E5',row(method='a')),('İnceleme adayları hariç',row(group='İnceleme adayları hariç'))]:
        report('1–2 yıldız dışında • '+title,int(r['dışarıda_kalan']),int(r['toplam_etiketli']))
    repeated=json.loads((base/'denetim/tekrar_kararlari.json').read_text(encoding='utf-8'))
    check(repeated['sayım']['N1_varlığı']==0 and repeated['N1_değişken_satır']==0,'yinelenen girdiler')
    print('N1 kararı farklı tekrar grubu kalmadı. Beş duyarlılık hesabı eşleşti.')
    extra = {(r['grup'],r['olcu']): int(r['sayi']) for r in read('t37')}
    def score(key):
        return extra[key,'dis'] / extra[key,'N1'] * 100
    check(extra['tumu','n']==total('n') and extra['tumu','N1']==total('N1') and
          extra['tumu','dis']==total('N1',3), 't37 tümü')
    for key in ['f07_haric','turkce_disi_haric']:
        check(0 <= extra[key,'dis'] <= extra[key,'N1'] <= extra[key,'n'],key)
        print(f'{key}   %{fmt(score(key))}')
    cells = {k:v for (group,k),v in extra.items() if group == 'mhrs_randevu'}
    mhrs, = [r for r in read('t28') if r['uyg']=='MHRS Mobil / CDAS']
    check(cells['n']==int(mhrs['randevu'])==sum(cells[k] for k in ('ikisi','ikisi_de_yok','yalniz_teknik','yalniz_kapasite')), 'MHRS toplam')
    check(cells['ikisi']+cells['yalniz_teknik']==int(mhrs['randevu_teknik']), 'MHRS teknik')
    check(cells['ikisi']+cells['yalniz_kapasite']==int(mhrs['randevu_arz']), 'MHRS kapasite')
    print('MHRS randevu alt kümesi',cells)
    n=total('n')
    a,b,ab=(int(row(method=k)['toplam_etiketli']) for k in ('a','b','ikisi'))
    obs=(n-a-b+2*ab)/n
    exp=(a*b+(n-a)*(n-b))/(n*n)
    print(f'Sorun bildiriminde ham uyum %{fmt(obs*100)}   Cohen κ '+f'{(obs-exp)/(1-exp):.3f}'.replace('.',','))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ek", nargs="?", type=Path, default=base, help="Ek paket kök dizini")
    base = parser.parse_args().ek.resolve()
    if not (base / 'SHA256.txt').is_file():
        parser.error('Ek dosya paketini açın ve SHA256.txt içeren klasörü belirtin.')
    main()
