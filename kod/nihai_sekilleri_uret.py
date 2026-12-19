"""Makalede 1-3 ve eklerde E1-E9. Yalnız toplu sayımlar kullanılır."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd,numpy as np
from pathlib import Path
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('ek',type=Path,help='Toplu verilerin bulunduğu ek materyal dizini')
parser.add_argument('cikti',type=Path,help='Yeni şekiller için çıktı dizini')
args=parser.parse_args()
a=args.ek/'analiz'
figs=args.cikti
if not a.is_dir() or figs.resolve()==(args.ek/'sekiller').resolve():
    parser.error('Ek materyali ve ayrı bir çıktı dizinini belirtin.')
figs.mkdir(parents=True,exist_ok=True)
def get(k):
    f=list(a.glob(k+'_*.csv'));assert len(f)==1
    return pd.read_csv(f[0])
def tr(n,k=1):return f'{n:.{k}f}'.replace('.',',')
def count(n):return f'{n:,}'.replace(',','.')
def done(f,name):
    f.savefig(figs/(name+'.png'),dpi=330,bbox_inches='tight',pad_inches=.08,facecolor='white')
    plt.close(f)
navy='#164B68';teal='#087B72';amber='#BE4D23';dark='#153340';blue='#33729C';light='#D6E4E8'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.3,'text.color':dark,'axes.labelcolor':dark,'xtick.color':dark,'ytick.color':dark,'axes.axisbelow':True,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'legend.frameon':False,'axes.titleweight':'bold','axes.titlesize':10.2,'axes.titlepad':11,'axes.labelpad':6})
names=['e-Nabız','MHRS Mobil / CDAS','Hayat Eve Sığar'];app=['e-Nabız','MHRS','Hayat Eve Sığar'];tones=[navy,amber,teal]
themes=['Teknik kalite ve güvenilirlik','Hesap ve kimlik doğrulama','Kullanılabilirlik ve tasarım','Sağlık işlevleri ve veri erişimi','Bilgi ve klinik kalite','Gizlilik, güvenlik ve etik','Erişim ve maliyet','Hizmet süreci ve destek','Katılım ve süreklilik']
def grid(ax,axis='x'):ax.grid(axis=axis,color='#dbe4e6',lw=.65)
def legend(ax,n=2,dy=1.01,fs=9):ax.legend(ncol=n,loc='lower center',bbox_to_anchor=(.5,dy),fontsize=fs,borderpad=0,handlelength=1.3,columnspacing=1.5)
r=get('t35')
f,ax=plt.subplots(figsize=(6.55,2.38))
ys=np.arange(4)[::-1]
for shift,c,lab,marker in [(.15,amber,'Olumsuz metin','o'),(-.15,navy,'Sorun bildirimi','s')]:
    key='Yüksek puanda '+('olumsuz' if shift>0 else 'sorun')
    u=r[r.karar==key].set_index('uygulama').loc[names+['Tümü']]
    v=u.yüzde.to_numpy()
    ax.errorbar(v,ys+shift,xerr=np.array([v-u.Wilson_alt,u.Wilson_üst-v]),fmt=marker,color=c,capsize=3,ms=5,lw=1.4,label=lab)
    for i,(_,row) in enumerate(u.iterrows()):ax.text(row.Wilson_üst+.48,ys[i]+shift,tr(row.yüzde),va='center',color=c,fontsize=9.1,fontweight='bold')
ax.set_yticks(ys,app+['Tümü']);ax.set_ylim(-.48,3.48);ax.axhline(.5,lw=.9,color=light);ax.set_xlim(0,29);grid(ax);legend(ax);ax.set_xlabel('Dört veya beş yıldızlı yorumlar içindeki pay (%)')
done(f,'01_yuksek_puan')
def heat(data,labels,cols,fn,size,fmt=1,limit=None):
    f,ax=plt.subplots(figsize=size)
    color=LinearSegmentedColormap.from_list('freq',['#F1F6F7','#C7E4E0','#6EBAB5','#177E84','#123E58'])
    mx=limit or np.nanmax(data)
    ax.imshow(data,aspect='auto',cmap=color,vmax=mx,vmin=0)
    ax.set_yticks(range(len(labels)),labels)
    ax.set_xticks(range(len(cols)),cols);ax.xaxis.tick_top()
    for i in range(len(data)):
        for j in range(len(data[0])):
            v=data[i,j]
            if np.isfinite(v):ax.text(j,i,tr(v,fmt),ha='center',va='center',color='white' if v>=mx*.63 else dark,fontsize=9.0,fontweight='bold' if v>=mx*.6 else 'normal')
    ax.set_xticks(np.arange(len(cols)-1)+.5,minor=True);ax.set_yticks(np.arange(len(labels)-1)+.5,minor=True)
    ax.tick_params(which='minor',length=0);ax.grid(which='minor',color='white',lw=1.7)
    done(f,fn)
m=get('t28').set_index('uyg').loc[names];ts=['T'+str(k) for k in range(1,10)]
heat(m[[k+'_yüzde' for k in ts]].to_numpy().T,themes,['e-Nabız','MHRS','HES'],'02_tema_profili',(4.5,3.25),2)
mo=get('t30');x=mo[mo.uyg==names[1]].sort_values('ay')
f,ax=plt.subplots(figsize=(6.6,2.84));ix=np.arange(5)
for k,c,lab,marker,up in [('olumsuz',amber,'Olumsuz metin','o',5.7),('T1.6',navy,'Güncelleme veya sürüm','s',-6)]:
    v=x[k].values/x.n.values*100
    ax.plot(ix,v,marker=marker,lw=2,ms=5.5,color=c,label=lab)
    for i,w in enumerate(v):ax.text(i,w+up,tr(w),color=c,ha='center',va='center',fontsize=9.1,fontweight='bold')
ax.set_xticks(ix,[k+'\nn = '+count(n) for k,n in zip(['8–28 Şubat','Mart','Nisan','Mayıs','1–15 Haziran'],x.n)]);ax.set_xlim(-.39,4.39);ax.set_ylim(0,100);grid(ax,'y');ax.set_ylabel('Aylık yorum payı (%)');legend(ax)
done(f,'03_mhrs_aylik')
def stack(arr,labs,leg,colors,name,figsize):
    f,ax=plt.subplots(figsize=figsize)
    bottom=np.zeros(len(arr))
    for j,c in enumerate(colors):
        v=arr[:,j]/arr.sum(axis=1)*100
        ax.barh(labs,v,left=bottom,color=c,height=.62,label=leg[j])
        for i,k in enumerate(v):
            if k>6.1:ax.text(bottom[i]+k/2,i,tr(k),ha='center',va='center',fontsize=8.6,color='white' if j in [0,len(colors)-1] else dark)
        bottom+=v
    ax.set_xlim(0,100);ax.invert_yaxis();legend(ax,len(colors));ax.set_xlabel('Yorumların dağılımı (%)');done(f,name)
a2=get('t02').set_index('uygulama').loc[names].map(lambda v:int(v.split()[0])).to_numpy()
stack(a2,app,[str(i)+' yıldız' for i in range(1,6)],[amber,'#EDAD8D','#D8DFE0','#91C1CC',navy],'E1_puanlar',(7,2.55))
def bar(tab,labs,title,fn,left=6):
    f,ax=plt.subplots(figsize=(7.1,.34*len(tab)+.49))
    val=tab.yaygınlık_yüzde.to_numpy();ix=np.arange(len(tab))
    ax.barh(ix,val,color=navy,height=.62,xerr=np.array([val-tab.ga_alt,tab.ga_üst-val]),error_kw={'capsize':2,'elinewidth':.8,'ecolor':amber})
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'.replace('.',',')))
    ax.set_yticks(ix,labs);ax.set_xlim(0,max(val)*1.36);ax.invert_yaxis()
    for i,v in enumerate(val):ax.text(v+max(val)*.025,i,tr(v,2)+'  ('+count(tab.yorum_sayısı.iloc[i])+')',fontsize=8.4,va='center')
    grid(ax);ax.set_xlabel(title);done(f,fn)
t=get('t05')
bar(t,t.ana_kod+'   '+t.ana_tema,'Yorum payı (%) ve yorum sayısı, %95 Wilson aralığı','E2_niyetler')
t=get('t08').head(20)
bar(t,t.alt_kod+'   '+t.alt_kategori,'Yorum payı (%) ve yorum sayısı, %95 Wilson aralığı','E3_alt_tema')
d=get('t29').set_index(['uyg','mağaza']).loc[[(i,j) for i in names for j in ['Google Play','Apple App Store']]]
ct=get('t29b').set_index(['uyg','mağaza'])
assert (ct.reindex(d.index).sum(axis=1)==d.n).all()
leg=['Olumlu','Nötr','Karışık','Olumsuz']
stack(ct.reindex(d.index)[leg].values,[i+' / '+j for i in app for j in ['Google','Apple']],leg,[navy,'#B3CDD7','#E8CB91',amber],'E4_duygu',(7,3.35))
f,(ax,bx)=plt.subplots(2,1,figsize=(8.1,4.9),sharex=True)
for nm,l,c in zip(names,app,tones):
    kk=mo[mo.uyg==nm].copy();kk.index=pd.to_datetime(kk.ay)
    kk=kk.reindex(pd.date_range(kk.index.min(),kk.index.max(),freq='MS'))
    ax.plot(kk.index,kk.n,color=c,label=l,lw=1.3,marker='o',ms=2)
    bx.plot(kk.index,kk.ort.where(kk.n>=30),color=c,lw=1.3,marker='o',ms=2)
ax.set_yscale('log');ax.set_ylabel('Yorum sayısı (log)');ax.yaxis.set_major_formatter(FuncFormatter(lambda n,_:count(int(n))))
bx.set_ylim(.98,5.02);bx.set_ylabel('Ortalama puan');bx.set_xlabel('Takvim ayı, ortalama için en az 30 yorum');legend(ax,3);grid(ax,'y');grid(bx,'y')
done(f,'E5_aylik')
m2=np.zeros((9,9));np.fill_diagonal(m2,np.nan)
for _,i in get('t21').iterrows():
    j=ts.index(i.ana_kod_1);k=ts.index(i.ana_kod_2);m2[j,k]=m2[k,j]=i.jaccard
heat(m2,[i+'  '+j for i,j in zip(ts,themes)],ts,'E6_jaccard',(6.1,4.1),3)
tb=get('t24');tab=tb.iloc[:,[2,3,4,7,8,13,14]]
heat(tab.values,themes,['Tümü','Bayraksız','F02\nhariç','F06\nhariç','F07\nhariç','İnceleme\nhariç','Düşük güven\nhariç'],'E7_duyarlilik',(8.8,4.0),2)
t=get('t12').set_index('ana_kod').loc[ts]
f,ax=plt.subplots(figsize=(6.7,3.6))
l=t.yaygınlık_yüzde_kodlayıcı_a;h=t.yaygınlık_yüzde_kodlayıcı_b
ax.hlines(range(9),l,h,color='#8AB0B8',lw=2)
ax.scatter(l,range(9),label='E5',s=30,c=navy,marker='s');ax.scatter(h,range(9),label='Tam metin (son kodlar)',s=35,c=amber)
ax.set_yticks(range(9),themes);ax.invert_yaxis();ax.set_xlim(0,30);grid(ax);legend(ax);ax.set_xlabel('Kodlayıcıya göre tema payı (%)')
done(f,'E8_karsilastirma')
t=get('t04').sort_values(['f1','alt_kod'],ascending=[False,True])
f,(ax,bx)=plt.subplots(1,2,figsize=(9,4),gridspec_kw={'width_ratios':[1.35,1]},layout='constrained')
for grp,c in [(t.head(5),teal),(t.tail(5),amber)]:
    ax.barh(grp.alt_kod+'  '+grp.alt_kategori,grp.f1,color=c,height=.66)
for j,v in enumerate(pd.concat([t.head(5),t.tail(5)]).f1):
    ax.text(v+.014,j,tr(v,3),fontsize=8,va='center',color=dark)
ax.set_xticks(np.arange(0,1.01,.2))
for side in [ax,bx]:side.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'.replace('.',',')))
from matplotlib.ticker import MaxNLocator
bx.yaxis.set_major_locator(MaxNLocator(integer=True,nbins=6))
ax.invert_yaxis();ax.set_xlim(0,1.105);grid(ax);ax.set_xlabel('Alt kod düzeyinde F1');ax.set_title('F1 dağılımının iki ucundan beşer kod')
bx.hist(t.f1,bins=np.arange(0,1.05,.1),color=navy,edgecolor='white')
bx.axvline(t.f1.mean(),ls='--',c=amber,lw=2,label='Ortalama '+tr(t.f1.mean(),3))
bx.set_xlabel('F1');bx.set_ylabel('Alt kod sayısı');bx.set_title('64 içerik kodunun dağılımı');bx.legend(loc='upper right',fontsize=8)
done(f,'E9_uyum')
print(len(list(figs.glob('*.png'))),'şekil')
