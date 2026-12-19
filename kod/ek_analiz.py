"""Uygulama, yıldız ve zaman ayrımları, inceleme duyarlılığı, tekrar tutarlılığı."""
from nihai_analizleri_calistir import VERI,CIKTI,kaydet, UYGULAMA_SIRASI as APPS, wilson,zaman_ayikla
from pathlib import Path
import pandas as pd,numpy as np, json,sys,platform,matplotlib,scipy,sklearn
from collections import Counter

out=CIKTI.parent; local=VERI.parent;audit=out/'denetim'
audit.mkdir(parents=True,exist_ok=True)
def save(f,o): f.write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding='utf-8')
D=pd.read_csv(VERI,keep_default_na=False,low_memory=False)
def B(c):return 'kodlayıcı_b_'+c
def A(c):return 'kodlayıcı_a_'+c
idcol='kaynak_satır_numarası'
D['gün']=zaman_ayikla(D['yorum_tarihi']).dt.normalize()
D['ay']=D.gün.dt.strftime('%Y-%m')
D['olumsuz']=D[B('duygu_kodu')].eq('S1.2')
D['olumlu']=D[B('duygu_kodu')].eq('S1.1')
D['N1']=D['sorun_bildirimi_mi_b'].astype(bool)
D['tema']=D[B('içerik_teması_var_mı')].astype(bool)
D['yüksek']=D['puan']>=4
D['düşük']=D['puan']<=2
D['ters']=D.puan_metin_çelişkisi_b.astype(bool)
D['yeniden']=D[B('yeniden_inceleme_gerekli_mi')].astype(bool)
D['aday']=D[idcol].isin(pd.read_csv(local/'inceleme_listesi.csv')[idcol])
T=[f'T{i}' for i in range(1,10)]
for c in T:
    D[c]=D[B('içerik_ana_tema_kodları')].map(lambda v: c in v.split(';'))
    D['A'+c]=D[A('içerik_kodları')].map(lambda v: c in {s.split('.')[0] for s in v.split(';')})
for c in ['T1.1','T1.6','T2.3','T2.4','T3.1','T4.1','T4.2','T4.8','T8.2']:
    D[c]=D[B('içerik_kodları')].map(lambda v: c in v.split(';'))
D['grup']=np.select([D.düşük,D.yüksek],['1-2','4-5'],default='3')
D['teknik_giriş']=D.T1 | D.T2
D['randevu']=D['T4.1'] | D['T4.2']
D['randevu_teknik']=D.randevu & D.teknik_giriş
D['randevu_arz']=D.randevu & D['T8.2']
D['A_olumsuz']=D[A('duygu_kodu')]=='S1.2'
D['ikisi_olumsuz']=D.A_olumsuz & D.olumsuz
D['ikisi_yüksek_olumsuz']=D.ikisi_olumsuz & D.yüksek
D['N1_yüksek']=D.N1 & D.yüksek
D['N1_olumsuz']=D.N1 & D.olumsuz
D['N1_olumsuz_yüksek']=D.N1 & D.olumsuz & D.yüksek
D['teknik_sorun']=D.N1 & D.T1
D['T1_T4']=D.T1 & D.T4
D['T4_T5']=D.T4 & D.T5
D['yüksek_olumsuz']=D.yüksek & D.olumsuz
D['düşük_olumlu']=D.düşük & D.olumlu
D['güncelleme_kolaylık']=D['T1.6'] & D['T3.1']
cols=['A_olumsuz','ikisi_olumsuz','ikisi_yüksek_olumsuz','olumsuz','olumlu','N1','tema','ters','yeniden','aday','düşük','yüksek','N1_yüksek','N1_olumsuz','N1_olumsuz_yüksek','teknik_sorun','yüksek_olumsuz','düşük_olumlu','teknik_giriş','randevu','randevu_teknik','randevu_arz','T1_T4','T4_T5','güncelleme_kolaylık']+T+['A'+i for i in T]+['T1.1','T1.6','T2.3','T2.4','T3.1','T4.1','T4.2','T4.8','T8.2']
def table(df,keys,file):
    gr=df.groupby(keys,sort=False)
    m=gr['puan'].agg(n='size',ort='mean',ss='std',medyan='median',q1=lambda s:s.quantile(.25),q3=lambda s:s.quantile(.75))
    vals=gr[cols].sum().astype(int)
    res=pd.concat([m,vals,vals.div(m.n,axis=0).mul(100).add_suffix('_yüzde')],axis=1).reset_index().round(5)
    kaydet(file,res)
    return res
D['tümü']='Tümü'
D['uyg']=D['uygulama_adı']
apps=pd.concat([table(D,['uyg'],'t28_uygulama'),table(D,['tümü'],'t28b_tumu').rename(columns={'tümü':'uyg'})])
print(apps[['uyg','n','ort','ss','medyan','q1','q3','olumsuz','N1','tema','T1','T2','T3','T4','T6','N1_yüksek','yüksek_olumsuz','düşük_olumlu','randevu','randevu_teknik','randevu_arz','T8.2']].to_string(index=False))
table(D,['uyg','mağaza'],'t29_katman')
katman=pd.crosstab([D.uyg,D.mağaza],D[B('duygu')]).reset_index()
kaydet('t29b_magaza_duygu',katman)
table(D,['uyg','ay'],'t30_uygulama_ay')
table(D,['uyg','mağaza','ay'],'t30b_magaza_ay')
y=table(D,['grup'],'t31_puan_metin')
print(y[['grup','n','olumsuz','olumlu','N1','T1','tema','N1_olumsuz','T2','T3','T4']].to_string(index=False))
table(D,['uyg','grup'],'t31b_uygulama_puan')
table(D,['puan'],'t31c_yildiz')
table(D[D.N1],['uyg'],'t32_sorun')
s=table(D[D.yüksek & D.olumsuz],['uyg'],'t33_yuksek_olumsuz')
print(s[['uyg','n','N1','T1','T2','T3','T4','T1.6']].to_string(index=False))
print('high neg',s[['n','N1','T1','T2','T3','T4','T1.6']].sum().to_dict())
a=[]
for key,df in [('Tümü',D),('İnceleme adayları hariç',D[~D.aday]),('Bir veya iki sözcük hariç',D[D.yorum_kelime_sayısı>2]),('Metin-puan tekrar grupları hariç',D[D.aynı_metin_puan_tekrarı_mı==0]),('Genel ifade hariç',D[D[B('birincil_niyet_kodu')]!='N6.1']),('Yalnız Google Play',D[D.mağaza=='Google Play']),('A olumsuz alt kümesi',D[D[A('duygu_kodu')]=='S1.2'])]:
    for app,sub in [('Tümü',df)]+list(df.groupby('uyg')):
        sp=sub[sub.yüksek]; neg=sp[sp.olumsuz]
        a.append([key,app,len(sub),len(sp),len(neg),100*len(neg)/len(sp),int(neg.N1.sum()),int(neg.T1.sum()),int(sp.N1.sum()),sp.N1.mean()*100,sub.N1.mean()*100,sub.olumsuz.mean()*100,sub.T1.mean()*100])
kaydet('t34_duyarlilik_yildiz',pd.DataFrame(a,columns=['küme','uygulama','n','yüksek_n','yüksek_olumsuz','yüksek_içinde_olumsuz_yüzde','yüksek_olumsuz_N1','yüksek_olumsuz_T1','yüksek_N1','yüksek_içinde_N1_yüzde','sorun_yüzde','olumsuz_yüzde','T1_yüzde']).round(5))
a=[]
for app,sub in [('Tümü',D)]+list(D.groupby('uyg')):
    for flag in ['yüksek','düşük','olumsuz','olumlu','N1','tema','ters']+T+['T1.1','T1.6','T2.3','T2.4','T3.1','T4.1','T4.2','T4.8','T8.2']:
        n=len(sub); c=int(sub[flag].sum())
        a.append([app,flag,n,c,c*100/n,*wilson(c,n)])
    for key,den,fl in [('Yüksek puanda olumsuz','yüksek','olumsuz'),('Yüksek puanda sorun','yüksek','N1'),('Düşük puanda olumlu','düşük','olumlu'),('Olumsuzda yüksek puan','olumsuz','yüksek'),('Sorunda yüksek puan','N1','yüksek'),('Randevuda T1 veya T2','randevu','teknik_giriş'),('Randevuda T8.2','randevu','T8.2'),('Yüksek olumsuzda N1','yüksek_olumsuz','N1'),('Yüksek olumsuzda T1','yüksek_olumsuz','T1')]:
        n=int(sub[den].sum()); c=int((sub[den]&sub[fl]).sum())
        if n: a.append([app,key,n,c,c*100/n,*wilson(c,n)])
kaydet('t35_oranlar',pd.DataFrame(a,columns=['uygulama','karar','payda','sayı','yüzde','Wilson_alt','Wilson_üst']).round(5))
# Tekrarlanan birebir aynı girdi (anahtar dışında yedi alan)
D['içerik_set']=D[B('içerik_kodları')].map(lambda x:';'.join(sorted(x.split(';'))))
grp=D.groupby(['uyg','mağaza','puan','anonimleştirilmiş_başlık','anonimleştirilmiş_yorum','dil_grubu'],sort=False,dropna=False)
assert D.groupby('uyg')['uygulama_anahtarı'].nunique().eq(1).all()
tab=grp[[B('birincil_niyet_kodu'),B('duygu_kodu'),'içerik_set']].nunique()
rep=tab.loc[grp.size()>1]; counts=(rep>1).sum()
info=dict(aynı_girdi_grubu=len(rep),yorum=int(grp.size()[grp.size()>1].sum()),farklı_grup={k:int(v) for k,v in counts.items()},herhangi_bir_fark=int((rep>1).any(axis=1).sum()))
print(info)
save(audit/'tekrar_tutarliligi.json',info)
save(audit/'ortam.json',dict(python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,scipy=scipy.__version__,scikit_learn=sklearn.__version__,matplotlib=matplotlib.__version__))
