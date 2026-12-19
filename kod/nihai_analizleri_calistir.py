"""Nihai veri seti üzerinde makale bulgularının hesaplanması.

Metodolojide önceden tanımlanan bütün analizleri çalıştırır:
betimleyici istatistikler, kodlayıcılar arası uyum, çoklu etiketli tema
yaygınlığı, uygulama/mağaza karşılaştırmaları, tema birliktelikleri,
zamansal seriler ve duyarlılık analizleri.

Kullanım:
    python kod/nihai_analizleri_calistir.py
"""

from __future__ import annotations

import itertools
from datetime import datetime, timezone
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

KOK = Path(__file__).resolve().parents[1]
VERI = Path(
    os.environ.get("ANALIZ_VERI", KOK / "yerel/nihai_yorum_veri_seti.csv")
)
HIYERARSI = Path(
    os.environ.get("ANALIZ_HIYERARSI", KOK / "yontem" / "kod_kitabi.csv")
)
CIKTI = Path(os.environ.get("ANALIZ_CIKTI", KOK / "sonuclar" / "analiz"))

UYGULAMA_SIRASI = ["e-Nabız", "MHRS Mobil / CDAS", "Hayat Eve Sığar"]
ozet: dict[str, object] = {}


# --------------------------------------------------------------------------- #
# Yardımcılar
# --------------------------------------------------------------------------- #
def kaydet(ad: str, tablo: pd.DataFrame) -> pd.DataFrame:
    CIKTI.mkdir(parents=True, exist_ok=True)
    tablo.to_csv(CIKTI / f"{ad}.csv", index=False, encoding="utf-8")
    return tablo


def kod_seti(deger) -> list[str]:
    if not isinstance(deger, str) or not deger.strip():
        return []
    return [p.strip() for p in deger.split(";") if p.strip()]


def wilson(basari: int, toplam: int) -> tuple[float, float]:
    """Wilson skor %95 güven aralığı."""
    if toplam == 0:
        return (float("nan"), float("nan"))
    z = 1.959963984540054
    p = basari / toplam
    payda = 1 + z**2 / toplam
    merkez = (p + z**2 / (2 * toplam)) / payda
    yayilim = z * math.sqrt(p * (1 - p) / toplam + z**2 / (4 * toplam**2)) / payda
    return (max(0.0, merkez - yayilim) * 100, min(1.0, merkez + yayilim) * 100)


def bh_duzeltme(p_degerleri: list[float]) -> list[float]:
    """Benjamini-Hochberg yanlış keşif oranı düzeltmesi."""
    n = len(p_degerleri)
    if n == 0:
        return []
    sirali = sorted(range(n), key=lambda i: p_degerleri[i])
    duzeltilmis = [0.0] * n
    onceki = 1.0
    for sira, indeks in enumerate(reversed(sirali), start=1):
        k = n - sira + 1
        deger = min(onceki, p_degerleri[indeks] * n / k)
        duzeltilmis[indeks] = deger
        onceki = deger
    return duzeltilmis


def cramer_v(tablo: np.ndarray) -> tuple[float, float, float, int]:
    ki2, p, sd, _ = stats.chi2_contingency(tablo)
    n = tablo.sum()
    v = math.sqrt(ki2 / (n * (min(tablo.shape) - 1))) if min(tablo.shape) > 1 else float("nan")
    return ki2, p, v, sd


def dunn_testi(gruplar: dict[str, np.ndarray]) -> pd.DataFrame:
    """Kruskal-Wallis sonrası Dunn çoklu karşılaştırması (BH düzeltmeli)."""
    adlar = list(gruplar)
    tum = np.concatenate([gruplar[a] for a in adlar])
    siralar = stats.rankdata(tum)
    n = len(tum)
    konum = 0
    ortalama_sira: dict[str, float] = {}
    boyut: dict[str, int] = {}
    for ad in adlar:
        k = len(gruplar[ad])
        ortalama_sira[ad] = siralar[konum : konum + k].mean()
        boyut[ad] = k
        konum += k
    _, sayilar = np.unique(tum, return_counts=True)
    duzeltme = (sayilar**3 - sayilar).sum()
    satirlar = []
    ham_p = []
    for a, b in itertools.combinations(adlar, 2):
        varyans = ((n * (n + 1)) / 12 - duzeltme / (12 * (n - 1))) * (
            1 / boyut[a] + 1 / boyut[b]
        )
        z = (ortalama_sira[a] - ortalama_sira[b]) / math.sqrt(varyans)
        p = 2 * stats.norm.sf(abs(z))
        satirlar.append(
            {
                "karşılaştırma": f"{a} - {b}",
                "ortalama_sıra_1": round(ortalama_sira[a], 1),
                "ortalama_sıra_2": round(ortalama_sira[b], 1),
                "z": round(z, 3),
                "p": p,
            }
        )
        ham_p.append(p)
    for satir, duzeltilmis in zip(satirlar, bh_duzeltme(ham_p)):
        satir["p_bh"] = duzeltilmis
    return pd.DataFrame(satirlar)


def zaman_ayikla(seri):
    def utc(s):
        v=datetime.fromisoformat(s)
        return v.astimezone(timezone.utc).replace(tzinfo=None) if v.tzinfo else v
    return seri.map(utc)

def tarih_ayikla(seri: pd.Series) -> pd.Series:
    """Mağazalar arası karışık ISO 8601 biçimlerini UTC ölçeğine (dilimsiz kayıtlar olduğu gibi) ve takvim gününe çevirir."""
    return zaman_ayikla(seri).dt.normalize()


def kod_etiketleri() -> pd.DataFrame:
    return pd.read_csv(HIYERARSI, encoding="utf-8-sig")


# --------------------------------------------------------------------------- #
# 1. Betimleyici istatistikler
# --------------------------------------------------------------------------- #
def betimleyici(df: pd.DataFrame) -> None:
    satirlar = []
    for (uygulama, magaza), grup in df.groupby(["uygulama_adı", "mağaza"], sort=False):
        tarih = tarih_ayikla(grup["yorum_tarihi"])
        satirlar.append(
            {
                "uygulama": uygulama,
                "mağaza": magaza,
                "yorum_sayısı": len(grup),
                "en_eski_yorum": tarih.min().strftime("%d.%m.%Y"),
                "en_yeni_yorum": tarih.max().strftime("%d.%m.%Y"),
                "ortalama_puan": round(grup["puan"].mean(), 2),
                "standart_sapma": round(grup["puan"].std(ddof=1), 2),
                "medyan_puan": grup["puan"].median(),
                "ç1": grup["puan"].quantile(0.25),
                "ç3": grup["puan"].quantile(0.75),
                "düşük_puan_yüzdesi": round(
                    (grup["puan"] <= 2).mean() * 100, 1
                ),
                "yüksek_puan_yüzdesi": round((grup["puan"] >= 4).mean() * 100, 1),
            }
        )
    tablo = pd.DataFrame(satirlar)
    tablo["sıra"] = tablo["uygulama"].map({a: i for i, a in enumerate(UYGULAMA_SIRASI)})
    tablo = tablo.sort_values(["sıra", "mağaza"]).drop(columns="sıra")
    kaydet("t01_uygulama_magaza_betimleyici", tablo)

    puan_dagilimi = (
        df.groupby(["uygulama_adı", "puan"]).size().unstack(fill_value=0).reindex(UYGULAMA_SIRASI)
    )
    puan_yuzde = puan_dagilimi.div(puan_dagilimi.sum(axis=1), axis=0) * 100
    birlesik = puan_dagilimi.astype(int).astype(str) + " (" + puan_yuzde.round(1).astype(str) + ")"
    birlesik = birlesik.reset_index().rename(columns={"uygulama_adı": "uygulama"})
    kaydet("t02_puan_dagilimi", birlesik)

    ozet["toplam_yorum"] = int(len(df))
    ozet["ortalama_puan_genel"] = round(float(df["puan"].mean()), 2)
    ozet["medyan_puan_genel"] = float(df["puan"].median())
    ozet["düşük_puan_oranı"] = round(float((df["puan"] <= 2).mean() * 100), 1)


# --------------------------------------------------------------------------- #
# 2. Kodlayıcılar arası uyum
# --------------------------------------------------------------------------- #
def uyum_analizi(df: pd.DataFrame, etiketler: pd.DataFrame) -> None:
    a_niyet = df["kodlayıcı_a_birincil_niyet_kodu"].fillna("")
    b_niyet = df["kodlayıcı_b_birincil_niyet_kodu"].fillna("")
    a_duygu = df["kodlayıcı_a_duygu_kodu"].fillna("")
    b_duygu = df["kodlayıcı_b_duygu_kodu"].fillna("")

    ana = dict(zip(etiketler["alt_kod"], etiketler["ana_kod"]))
    a_niyet_ana = a_niyet.map(ana).fillna("")
    b_niyet_ana = b_niyet.map(ana).fillna("")

    tekil_kararlar = [
        {
            "karar": "Birincil niyet (alt kod, 24 sınıf)",
            "ham_uyum_yüzde": round(float((a_niyet == b_niyet).mean() * 100), 1),
            "cohen_kappa": round(float(cohen_kappa_score(a_niyet, b_niyet)), 3),
        },
        {
            "karar": "Birincil niyet (ana tema, 6 sınıf)",
            "ham_uyum_yüzde": round(float((a_niyet_ana == b_niyet_ana).mean() * 100), 1),
            "cohen_kappa": round(float(cohen_kappa_score(a_niyet_ana, b_niyet_ana)), 3),
        },
        {
            "karar": "Duygu yönelimi (4 sınıf)",
            "ham_uyum_yüzde": round(float((a_duygu == b_duygu).mean() * 100), 1),
            "cohen_kappa": round(float(cohen_kappa_score(a_duygu, b_duygu)), 3),
        },
        {
            "karar": "İçerik teması var/yok (ikili)",
            "ham_uyum_yüzde": round(
                float(
                    (
                        df["kodlayıcı_a_içerik_teması_var_mı"].astype(int)
                        == df["kodlayıcı_b_içerik_teması_var_mı"].astype(int)
                    ).mean()
                    * 100
                ),
                1,
            ),
            "cohen_kappa": round(
                float(
                    cohen_kappa_score(
                        df["kodlayıcı_a_içerik_teması_var_mı"].astype(int),
                        df["kodlayıcı_b_içerik_teması_var_mı"].astype(int),
                    )
                ),
                3,
            ),
        },
    ]
    kaydet("t03_kodlayici_uyumu_tekil_kararlar", pd.DataFrame(tekil_kararlar))
    ozet["tekil_karar_uyumu"] = tekil_kararlar

    # Çoklu içerik kodları: kod bazında kappa ve F1
    a_kodlar = df["kodlayıcı_a_içerik_kodları"].map(kod_seti)
    b_kodlar = df["kodlayıcı_b_içerik_kodları"].map(kod_seti)
    icerik_kodlari = sorted(etiketler.loc[etiketler["katman"] == "icerik", "alt_kod"])
    alt_ad = dict(zip(etiketler["alt_kod"], etiketler["alt_tema"]))

    a_kume = [set(x) for x in a_kodlar]
    b_kume = [set(x) for x in b_kodlar]
    satirlar = []
    tp_toplam = fp_toplam = fn_toplam = 0
    for kod in icerik_kodlari:
        a_var = np.fromiter((kod in s for s in a_kume), dtype=bool, count=len(a_kume))
        b_var = np.fromiter((kod in s for s in b_kume), dtype=bool, count=len(b_kume))
        tp = int((a_var & b_var).sum())
        fp = int((~a_var & b_var).sum())
        fn = int((a_var & ~b_var).sum())
        tp_toplam += tp
        fp_toplam += fp
        fn_toplam += fn
        kesinlik = tp / (tp + fp) if tp + fp else 0.0
        duyarlilik = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * kesinlik * duyarlilik / (kesinlik + duyarlilik) if kesinlik + duyarlilik else 0.0
        kappa = (
            float(cohen_kappa_score(a_var, b_var))
            if a_var.any() or b_var.any()
            else float("nan")
        )
        satirlar.append(
            {
                "alt_kod": kod,
                "alt_kategori": alt_ad.get(kod, ""),
                "kodlayıcı_a_n": int(a_var.sum()),
                "kodlayıcı_b_n": int(b_var.sum()),
                "kappa": kappa if kappa == kappa else None,
                "kesinlik": round(kesinlik, 3),
                "duyarlılık": round(duyarlilik, 3),
                "f1": f1 if tp+fp+fn else None,
            }
        )
    kod_tablo = kaydet("t04_kodlayici_uyumu_icerik_kodlari", pd.DataFrame(satirlar))

    mikro_kesinlik = tp_toplam / (tp_toplam + fp_toplam) if tp_toplam + fp_toplam else 0.0
    mikro_duyarlilik = tp_toplam / (tp_toplam + fn_toplam) if tp_toplam + fn_toplam else 0.0
    mikro_f1 = (
        2 * mikro_kesinlik * mikro_duyarlilik / (mikro_kesinlik + mikro_duyarlilik)
        if mikro_kesinlik + mikro_duyarlilik
        else 0.0
    )
    jaccard = pd.to_numeric(df["kodlayıcılar_içerik_jaccard"], errors="coerce")
    ozet["uyum"] = {
        "mikro_kesinlik": round(mikro_kesinlik, 3),
        "mikro_duyarlılık": round(mikro_duyarlilik, 3),
        "mikro_f1": round(mikro_f1, 3),
        "makro_f1": round(float(kod_tablo["f1"].mean()), 3),
        "makro_kappa": round(float(kod_tablo["kappa"].dropna().mean()), 3),
        "ortalama_içerik_jaccard": round(float(jaccard.mean()), 3),
        "içerik_kodu_taşıyan_yorumda_ortalama_jaccard": round(
            float(jaccard[(df["kodlayıcı_b_içerik_teması_var_mı"] == 1)].mean()), 3
        ),
    }


# --------------------------------------------------------------------------- #
# 3. Tema yaygınlığı
# --------------------------------------------------------------------------- #
def yaygınlık_tablosu(
    df: pd.DataFrame, sutun: str, etiketler: pd.DataFrame, katman: str, payda: int
) -> pd.DataFrame:
    ana = dict(zip(etiketler["alt_kod"], etiketler["ana_kod"]))
    ana_ad = dict(zip(etiketler["ana_kod"], etiketler["ana_tema"]))
    alt_ad = dict(zip(etiketler["alt_kod"], etiketler["alt_tema"]))
    kodlar = etiketler.loc[etiketler["katman"] == katman, "alt_kod"].tolist()

    alt_sayac: Counter[str] = Counter()
    ana_sayac: Counter[str] = Counter()
    for deger in df[sutun]:
        kod_listesi = kod_seti(deger)
        alt_sayac.update(set(kod_listesi))
        ana_sayac.update({ana[k] for k in kod_listesi if k in ana})

    satirlar = []
    for kod in kodlar:
        n = alt_sayac.get(kod, 0)
        alt_sinir, ust_sinir = wilson(n, payda)
        satirlar.append(
            {
                "ana_kod": ana.get(kod, ""),
                "ana_tema": ana_ad.get(ana.get(kod, ""), ""),
                "alt_kod": kod,
                "alt_kategori": alt_ad.get(kod, ""),
                "yorum_sayısı": n,
                "yaygınlık_yüzde": round(n / payda * 100, 2),
                "ga_alt": round(alt_sinir, 2),
                "ga_üst": round(ust_sinir, 2),
            }
        )
    return pd.DataFrame(satirlar).sort_values("yorum_sayısı", ascending=False)


def ana_tema_tablosu(
    df: pd.DataFrame, sutun: str, etiketler: pd.DataFrame, katman: str, payda: int
) -> pd.DataFrame:
    ana = dict(zip(etiketler["alt_kod"], etiketler["ana_kod"]))
    ana_ad = dict(zip(etiketler["ana_kod"], etiketler["ana_tema"]))
    ana_kodlar = (
        etiketler.loc[etiketler["katman"] == katman, "ana_kod"].drop_duplicates().tolist()
    )
    sayac: Counter[str] = Counter()
    for deger in df[sutun]:
        sayac.update({ana[k] for k in kod_seti(deger) if k in ana})
    satirlar = []
    for kod in ana_kodlar:
        n = sayac.get(kod, 0)
        alt_sinir, ust_sinir = wilson(n, payda)
        satirlar.append(
            {
                "ana_kod": kod,
                "ana_tema": ana_ad[kod],
                "yorum_sayısı": n,
                "yaygınlık_yüzde": round(n / payda * 100, 2),
                "ga_alt": round(alt_sinir, 2),
                "ga_üst": round(ust_sinir, 2),
            }
        )
    return pd.DataFrame(satirlar).sort_values("yorum_sayısı", ascending=False)


def tema_analizi(df: pd.DataFrame, etiketler: pd.DataFrame) -> None:
    n = len(df)
    icerikli = int((df["kodlayıcı_b_içerik_teması_var_mı"] == 1).sum())
    ozet["içerik_teması_atanan_yorum"] = icerikli
    ozet["içerik_teması_atanan_yüzde"] = round(icerikli / n * 100, 1)

    kaydet(
        "t05_niyet_ana_tema_yayginligi",
        ana_tema_tablosu(df, "kodlayıcı_b_niyet_kodları", etiketler, "niyet", n),
    )
    kaydet(
        "t06_niyet_alt_kod_yayginligi",
        yaygınlık_tablosu(df, "kodlayıcı_b_niyet_kodları", etiketler, "niyet", n),
    )
    kaydet(
        "t07_icerik_ana_tema_yayginligi",
        ana_tema_tablosu(df, "kodlayıcı_b_içerik_kodları", etiketler, "icerik", n),
    )
    icerik_alt = yaygınlık_tablosu(df, "kodlayıcı_b_içerik_kodları", etiketler, "icerik", n)
    icerik_alt["içerik_uygulanabilir_payda_yüzde"] = (
        icerik_alt["yorum_sayısı"] / icerikli * 100
    ).round(2)
    kaydet("t08_icerik_alt_kod_yayginligi", icerik_alt)

    icerik_ana_uygulanabilir = ana_tema_tablosu(
        df, "kodlayıcı_b_içerik_kodları", etiketler, "icerik", icerikli
    )
    kaydet("t09_icerik_ana_tema_uygulanabilir_payda", icerik_ana_uygulanabilir)

    # Duygu ve sonuç katmanı
    alt_ad = dict(zip(etiketler["alt_kod"], etiketler["alt_tema"]))
    duygu = df["kodlayıcı_b_duygu_kodu"].value_counts().rename_axis("alt_kod").reset_index(name="yorum_sayısı")
    duygu["duygu"] = duygu["alt_kod"].map(alt_ad)
    duygu["yüzde"] = (duygu["yorum_sayısı"] / n * 100).round(2)
    kaydet("t10_duygu_dagilimi", duygu[["alt_kod", "duygu", "yorum_sayısı", "yüzde"]])

    sonuc_sayac: Counter[str] = Counter()
    for sutun in ("kodlayıcı_b_davranış_kodları", "kodlayıcı_b_karşılaştırma_kodları"):
        for deger in df[sutun]:
            sonuc_sayac.update(set(kod_seti(deger)))
    satirlar = [
        {
            "alt_kod": kod,
            "alt_kategori": alt_ad.get(kod, ""),
            "yorum_sayısı": adet,
            "yüzde": round(adet / n * 100, 2),
        }
        for kod, adet in sonuc_sayac.most_common()
    ]
    kaydet("t11_davranis_ve_karsilastirma", pd.DataFrame(satirlar))

    # Kodlayıcı A ile paralel ana tema tablosu
    a_ana = ana_tema_tablosu(df, "kodlayıcı_a_içerik_kodları", etiketler, "icerik", n)
    b_ana = ana_tema_tablosu(df, "kodlayıcı_b_içerik_kodları", etiketler, "icerik", n)
    karsilastirma = a_ana.merge(
        b_ana, on=["ana_kod", "ana_tema"], suffixes=("_kodlayıcı_a", "_kodlayıcı_b")
    )
    karsilastirma["fark_yüzde_puan"] = (
        (karsilastirma["yorum_sayısı_kodlayıcı_b"] - karsilastirma["yorum_sayısı_kodlayıcı_a"])*100/n
    ).round(2)
    rho, p = stats.spearmanr(
        karsilastirma["yorum_sayısı_kodlayıcı_a"], karsilastirma["yorum_sayısı_kodlayıcı_b"]
    )
    ozet["kodlayıcılar_ana_tema_spearman"] = {"rho": round(float(rho), 3), "p": float(p)}
    kaydet("t12_kodlayicilar_ana_tema_karsilastirmasi", karsilastirma)


# --------------------------------------------------------------------------- #
# 4. Uygulama ve mağaza karşılaştırmaları
# --------------------------------------------------------------------------- #
def karsilastirmalar(df: pd.DataFrame, etiketler: pd.DataFrame) -> None:
    gruplar = {
        ad: df.loc[df["uygulama_adı"] == ad, "puan"].to_numpy()
        for ad in UYGULAMA_SIRASI
        if (df["uygulama_adı"] == ad).any()
    }
    h, p = stats.kruskal(*gruplar.values())
    n = sum(len(v) for v in gruplar.values())
    epsilon_kare = h / (n - 1)
    ozet["kruskal_wallis_puan"] = {
        "H": round(float(h), 2),
        "sd": len(gruplar) - 1,
        "p": float(p),
        "epsilon_kare": round(float(epsilon_kare), 4),
        "n": int(n),
    }
    kaydet("t13_dunn_puan_karsilastirmasi", dunn_testi(gruplar))

    # Puan grubu x uygulama
    capraz = pd.crosstab(df["uygulama_adı"], df["puan_grubu"]).reindex(UYGULAMA_SIRASI)
    ki2, p, v, sd = cramer_v(capraz.to_numpy())
    ozet["ki_kare_puan_grubu_uygulama"] = {
        "ki_kare": round(float(ki2), 1),
        "sd": int(sd),
        "p": float(p),
        "cramer_v": round(float(v), 3),
    }
    kaydet("t14_puan_grubu_uygulama", capraz.reset_index())

    # Duygu x uygulama
    capraz_duygu = pd.crosstab(df["uygulama_adı"], df["kodlayıcı_b_duygu"]).reindex(
        UYGULAMA_SIRASI
    )
    ki2, p, v, sd = cramer_v(capraz_duygu.to_numpy())
    ozet["ki_kare_duygu_uygulama"] = {
        "ki_kare": round(float(ki2), 1),
        "sd": int(sd),
        "p": float(p),
        "cramer_v": round(float(v), 3),
    }
    kaydet("t15_duygu_uygulama", capraz_duygu.reset_index())

    # Ana tema yaygınlığı x uygulama (her tema için 2xk ki-kare + BH)
    ana = dict(zip(etiketler["alt_kod"], etiketler["ana_kod"]))
    ana_ad = dict(zip(etiketler["ana_kod"], etiketler["ana_tema"]))
    icerik_ana = (
        etiketler.loc[etiketler["katman"] == "icerik", "ana_kod"].drop_duplicates().tolist()
    )
    kod_kumeleri = df["kodlayıcı_b_içerik_kodları"].map(
        lambda d: {ana[k] for k in kod_seti(d) if k in ana}
    )
    satirlar = []
    ham_p = []
    for tema in icerik_ana:
        var = kod_kumeleri.map(lambda s, t=tema: t in s)
        tablo = pd.crosstab(df["uygulama_adı"], var).reindex(UYGULAMA_SIRASI).fillna(0)
        if tablo.shape[1] < 2:
            continue
        ki2, p, v, sd = cramer_v(tablo.to_numpy())
        kayit = {"ana_kod": tema, "ana_tema": ana_ad[tema]}
        for uygulama in UYGULAMA_SIRASI:
            alt = df["uygulama_adı"] == uygulama
            kayit[uygulama] = round(float(var[alt].mean() * 100), 2)
        kayit.update({"ki_kare": round(float(ki2), 1), "sd": int(sd), "cramer_v": round(float(v), 3)})
        satirlar.append(kayit)
        ham_p.append(p)
    for kayit, duzeltilmis, ham in zip(satirlar, bh_duzeltme(ham_p), ham_p):
        kayit["p"] = ham
        kayit["p_bh"] = duzeltilmis
    kaydet("t16_icerik_ana_tema_uygulama", pd.DataFrame(satirlar))

    # Dengeli mağaza alt örneklemi: her uygulama-mağazadan eşit sayıda en yeni yorum
    df = df.copy()
    df["_tarih"] = tarih_ayikla(df["yorum_tarihi"])
    dengeli = (
        df.assign(_zaman=zaman_ayikla(df["yorum_tarihi"]))
        .sort_values(["_zaman","kaynak_satır_numarası"],ascending=[False,True])
    )
    # Analiz sonrası en küçük mağaza büyüklüğü. Her altı hücrede aynı sayı.
    sinir = int(dengeli.groupby(["uygulama_adı", "mağaza"]).size().min())
    dengeli = dengeli.groupby(["uygulama_adı", "mağaza"],sort=False).head(sinir)
    satirlar = []
    for uygulama in UYGULAMA_SIRASI:
        alt = dengeli[dengeli["uygulama_adı"] == uygulama]
        for magaza, grup in alt.groupby("mağaza"):
            satirlar.append(
                {
                    "uygulama": uygulama,
                    "mağaza": magaza,
                    "n": len(grup),
                    "ortalama_puan": round(float(grup["puan"].mean()), 2),
                    "medyan_puan": float(grup["puan"].median()),
                    "olumsuz_duygu_yüzde": round(
                        float((grup["kodlayıcı_b_duygu_kodu"] == "S1.2").mean() * 100), 1
                    ),
                    "sorun_bildirimi_yüzde": round(
                        float(grup["sorun_bildirimi_mi_b"].mean() * 100), 1
                    ),
                    "içerik_teması_yüzde": round(
                        float(grup["kodlayıcı_b_içerik_teması_var_mı"].mean() * 100), 1
                    ),
                }
            )
    kaydet("t17_dengeli_magaza_alt_orneklemi", pd.DataFrame(satirlar))

    # Mağaza karşılaştırması (dengeli küme): puan ve olumsuz duygu
    mw_satirlar = []
    for uygulama in UYGULAMA_SIRASI:
        alt = dengeli[dengeli["uygulama_adı"] == uygulama]
        google = alt.loc[alt["mağaza"] == "Google Play", "puan"]
        apple = alt.loc[alt["mağaza"] == "Apple App Store", "puan"]
        if len(google) < 2 or len(apple) < 2:
            continue
        u, p = stats.mannwhitneyu(google, apple, alternative="two-sided")
        r = 1 - (2 * u) / (len(google) * len(apple))
        mw_satirlar.append(
            {
                "uygulama": uygulama,
                "google_n": len(google),
                "apple_n": len(apple),
                "google_ortalama": round(float(google.mean()), 2),
                "apple_ortalama": round(float(apple.mean()), 2),
                "mann_whitney_u": float(u),
                "p": float(p),
                "etki_r": round(float(abs(r)), 3),
            }
        )
    if mw_satirlar:
        for satir, duzeltilmis in zip(mw_satirlar, bh_duzeltme([s["p"] for s in mw_satirlar])):
            satir["p_bh"] = duzeltilmis
    kaydet("t18_magaza_karsilastirmasi", pd.DataFrame(mw_satirlar))

    # Dönem eşleştirilmiş analiz: bütün katmanların kesişen tarih aralığı
    katman_min = df.groupby(["uygulama_adı", "mağaza"])["_tarih"].min().max()
    katman_max = df.groupby(["uygulama_adı", "mağaza"])["_tarih"].max().min()
    donem = df[(df["_tarih"] >= katman_min) & (df["_tarih"] <= katman_max)]
    ozet["dönem_eşleştirilmiş"] = {
        "başlangıç": katman_min.strftime("%d.%m.%Y"),
        "bitiş": katman_max.strftime("%d.%m.%Y"),
        "n": int(len(donem)),
    }
    satirlar = []
    for (uygulama, magaza), grup in donem.groupby(["uygulama_adı", "mağaza"]):
        satirlar.append(
            {
                "uygulama": uygulama,
                "mağaza": magaza,
                "n": len(grup),
                "ortalama_puan": round(float(grup["puan"].mean()), 2),
                "olumsuz_duygu_yüzde": round(
                    float((grup["kodlayıcı_b_duygu_kodu"] == "S1.2").mean() * 100), 1
                ),
                "sorun_bildirimi_yüzde": round(float(grup["sorun_bildirimi_mi_b"].mean() * 100), 1),
            }
        )
    kaydet("t19_donem_eslestirilmis", pd.DataFrame(satirlar))

    # Uygulamaya özgü dönem eşleştirmesi: her uygulamanın kendi iki mağaza
    # katmanının kesişen tarih aralığı. Altı katmanın ortak aralığı çok dar
    # olduğundan mağaza karşılaştırması için daha bilgilendirici bir kümedir.
    satirlar = []
    for uygulama in UYGULAMA_SIRASI:
        alt = df[df["uygulama_adı"] == uygulama]
        sinirlar = alt.groupby("mağaza")["_tarih"].agg(["min", "max"])
        if len(sinirlar) < 2:
            continue
        baslangic, bitis = sinirlar["min"].max(), sinirlar["max"].min()
        pencere = alt[(alt["_tarih"] >= baslangic) & (alt["_tarih"] <= bitis)]
        for magaza, grup in pencere.groupby("mağaza"):
            satirlar.append(
                {
                    "uygulama": uygulama,
                    "ortak_dönem_başlangıcı": baslangic.strftime("%d.%m.%Y"),
                    "ortak_dönem_bitişi": bitis.strftime("%d.%m.%Y"),
                    "mağaza": magaza,
                    "n": len(grup),
                    "ortalama_puan": round(float(grup["puan"].mean()), 2),
                    "olumsuz_duygu_yüzde": round(
                        float((grup["kodlayıcı_b_duygu_kodu"] == "S1.2").mean() * 100), 1
                    ),
                    "sorun_bildirimi_yüzde": round(
                        float(grup["sorun_bildirimi_mi_b"].mean() * 100), 1
                    ),
                }
            )
    kaydet("t19b_uygulamaya_ozgu_donem_eslestirmesi", pd.DataFrame(satirlar))


# --------------------------------------------------------------------------- #
# 5. Tema birliktelikleri
# --------------------------------------------------------------------------- #
def birliktelikler(df: pd.DataFrame, etiketler: pd.DataFrame) -> None:
    alt_ad = dict(zip(etiketler["alt_kod"], etiketler["alt_tema"]))
    ana = dict(zip(etiketler["alt_kod"], etiketler["ana_kod"]))
    ana_ad = dict(zip(etiketler["ana_kod"], etiketler["ana_tema"]))

    tekil: Counter[str] = Counter()
    ikili: Counter[tuple[str, str]] = Counter()
    ana_tekil: Counter[str] = Counter()
    ana_ikili: Counter[tuple[str, str]] = Counter()
    for deger in df["kodlayıcı_b_içerik_kodları"]:
        kodlar = sorted(set(kod_seti(deger)))
        tekil.update(kodlar)
        ikili.update(itertools.combinations(kodlar, 2))
        ana_kodlar = sorted({ana[k] for k in kodlar if k in ana})
        ana_tekil.update(ana_kodlar)
        ana_ikili.update(itertools.combinations(ana_kodlar, 2))

    satirlar = []
    for (a, b), adet in ikili.most_common():
        birlesim = tekil[a] + tekil[b] - adet
        satirlar.append(
            {
                "kod_1": a,
                "alt_kategori_1": alt_ad.get(a, ""),
                "kod_2": b,
                "alt_kategori_2": alt_ad.get(b, ""),
                "birliktelik_sayısı": adet,
                "jaccard": round(adet / birlesim, 3) if birlesim else 0.0,
            }
        )
    kaydet("t20_alt_kategori_birliktelikleri", pd.DataFrame(satirlar))

    satirlar = []
    for (a, b), adet in ana_ikili.most_common():
        birlesim = ana_tekil[a] + ana_tekil[b] - adet
        satirlar.append(
            {
                "ana_kod_1": a,
                "ana_tema_1": ana_ad.get(a, ""),
                "ana_kod_2": b,
                "ana_tema_2": ana_ad.get(b, ""),
                "birliktelik_sayısı": adet,
                "jaccard": round(adet / birlesim, 3) if birlesim else 0.0,
            }
        )
    kaydet("t21_ana_tema_birliktelikleri", pd.DataFrame(satirlar))


# --------------------------------------------------------------------------- #
# 6. Zamansal analiz
# --------------------------------------------------------------------------- #
def zamansal(df: pd.DataFrame, etiketler: pd.DataFrame) -> None:
    df = df.copy()
    df["_tarih"] = tarih_ayikla(df["yorum_tarihi"])
    df["_yıl"] = df["_tarih"].dt.year
    df["_ay"] = df["_tarih"].dt.to_period("M").astype(str)

    aylik = (
        df.groupby(["_ay", "uygulama_adı"])
        .agg(
            yorum_sayısı=("puan", "size"),
            ortalama_puan=("puan", "mean"),
            olumsuz_duygu_yüzde=(
                "kodlayıcı_b_duygu_kodu",
                lambda s: (s == "S1.2").mean() * 100,
            ),
        )
        .round(2)
        .reset_index()
        .rename(columns={"_ay": "yıl_ay", "uygulama_adı": "uygulama"})
    )
    kaydet("t22_aylik_seri", aylik)

    ana = dict(zip(etiketler["alt_kod"], etiketler["ana_kod"]))
    ana_ad = dict(zip(etiketler["ana_kod"], etiketler["ana_tema"]))
    kumeler = df["kodlayıcı_b_içerik_kodları"].map(
        lambda d: {ana[k] for k in kod_seti(d) if k in ana}
    )
    yillik = []
    for yil, indeksler in df.groupby("_yıl").groups.items():
        alt = kumeler.loc[indeksler]
        n = len(alt)
        kayit = {"yıl": int(yil), "yorum_sayısı": n, "ortalama_puan": round(float(df.loc[indeksler, "puan"].mean()), 2)}
        for tema in sorted({t for t in ana_ad if t.startswith("T")}):
            kayit[ana_ad[tema]] = round(float(alt.map(lambda s, t=tema: t in s).mean() * 100), 2)
        yillik.append(kayit)
    kaydet("t23_yillik_tema_paylari", pd.DataFrame(yillik).sort_values("yıl"))


# --------------------------------------------------------------------------- #
# 7. Duyarlılık analizleri
# --------------------------------------------------------------------------- #
def duyarlilik(df: pd.DataFrame, etiketler: pd.DataFrame) -> None:
    ana = dict(zip(etiketler["alt_kod"], etiketler["ana_kod"]))
    ana_ad = dict(zip(etiketler["ana_kod"], etiketler["ana_tema"]))
    icerik_ana = (
        etiketler.loc[etiketler["katman"] == "icerik", "ana_kod"].drop_duplicates().tolist()
    )

    gerekce = df["filtre_ölçütleri"].fillna("")
    aday = pd.read_csv(VERI.parent/"inceleme_listesi.csv")["kaynak_satır_numarası"]
    
    kumeler = {
        "Birincil analiz (tümü)": df.index,
        "Ön filtrede bayraksız": df.index[df["ön_filtre_kararı"] == "Dahil"],
        "F02 hariç (çok kısa)": df.index[~gerekce.str.contains("F02:")],
        "F03 hariç (düşük güven, Kodlayıcı A)": df.index[
            ~gerekce.str.contains("F03:")
        ],
        "B puan ve metin tersliği hariç": df.index[df["puan_metin_çelişkisi_b"] == 0],
        "F06 hariç (metin-puan tekrarı)": df.index[df["aynı_metin_puan_tekrarı_mı"] == 0],
        "F07 hariç (dil belirsiz)": df.index[~gerekce.str.contains("F07:")],
        "F04 hariç (ön filtre)": df.index[~gerekce.str.contains("F04:")],
        "F05 hariç (ön filtre)": df.index[~gerekce.str.contains("F05:")],
        "Dil etiketi Türkçe dışı hariç": df.index[df["dil_grubu"]!="Türkçe dışı"],
        "B işareti hariç": df.index[df["kodlayıcı_b_yeniden_inceleme_gerekli_mi"]==0],
        "Tüm inceleme adayları hariç": df.index[~df["kaynak_satır_numarası"].isin(aday)],
        "Kodlayıcı B düşük güven hariç": df.index[df["kodlayıcı_b_güven_düzeyi"] != "düşük"],
    }

    tema_kumeleri = df["kodlayıcı_b_içerik_kodları"].map(
        lambda d: {ana[k] for k in kod_seti(d) if k in ana}
    )
    tablo = {"ana_kod": icerik_ana, "ana_tema": [ana_ad[k] for k in icerik_ana]}
    referans = None
    ozet_satirlar = []
    for ad, indeks in kumeler.items():
        alt = tema_kumeleri.loc[indeks]
        n = len(alt)
        yuzdeler = [float(alt.map(lambda s, t=t: t in s).mean() * 100) for t in icerik_ana]
        tablo[f"{ad} (n={n:,})"] = np.round(yuzdeler,4)
        if referans is None:
            referans = yuzdeler
            rho, p = 1.0, 0.0
        else:
            rho, p = stats.spearmanr(referans, yuzdeler)
        ozet_satirlar.append(
            {
                "duyarlılık_kümesi": ad,
                "n": n,
                "birincil_kümeye_oran": round(n / len(df) * 100, 1),
                "spearman_rho": round(float(rho), 3),
                "en_büyük_mutlak_fark_yüzde_puan": round(
                    float(max(abs(a - b) for a, b in zip(referans, yuzdeler))), 2
                ),
                "olumsuz_duygu_yüzde": round(
                    float((df.loc[indeks, "kodlayıcı_b_duygu_kodu"] == "S1.2").mean() * 100), 1
                ),
                "sorun_bildirimi_yüzde": round(
                    float(df.loc[indeks, "sorun_bildirimi_mi_b"].mean() * 100), 1
                ),
                "ortalama_puan": round(float(df.loc[indeks, "puan"].mean()), 2),
            }
        )
    kaydet("t24_duyarlilik_tema_yayginligi", pd.DataFrame(tablo))
    kaydet("t25_duyarlilik_ozeti", pd.DataFrame(ozet_satirlar))

    # Puan-metin çelişkisi
    celiski = df[df["puan_metin_çelişkisi_b"] == 1]
    ozet["puan_metin_çelişkisi"] = {
        "n": int(len(celiski)),
        "yüzde": round(float(len(celiski) / len(df) * 100), 2),
        "yüksek_puan_olumsuz_metin": int(((df["puan"] >= 4) & (df["kodlayıcı_b_duygu_kodu"] == "S1.2")).sum()),
        "düşük_puan_olumlu_metin": int(((df["puan"] <= 2) & (df["kodlayıcı_b_duygu_kodu"] == "S1.1")).sum()),
    }
    satirlar = []
    for uygulama in UYGULAMA_SIRASI:
        alt = df[df["uygulama_adı"] == uygulama]
        satirlar.append(
            {
                "uygulama": uygulama,
                "n": len(alt),
                "çelişkili_yorum": int(alt["puan_metin_çelişkisi_b"].sum()),
                "çelişki_yüzdesi": round(float(alt["puan_metin_çelişkisi_b"].mean() * 100), 2),
            }
        )
    kaydet("t26_puan_metin_celiskisi", pd.DataFrame(satirlar))

    # Güven ve belirsizlik
    guven = (
        df.groupby(["kodlayıcı_b_güven_düzeyi", "kodlayıcı_b_belirsizlik_türü"])
        .size()
        .reset_index(name="yorum_sayısı")
    )
    kaydet("t27_guven_belirsizlik", guven)


def main() -> None:
    CIKTI.mkdir(parents=True, exist_ok=True)
    etiketler = kod_etiketleri()
    df = pd.read_csv(VERI, low_memory=False, keep_default_na=False)
    print(f"Veri: {df.shape}")

    betimleyici(df)
    uyum_analizi(df, etiketler)
    tema_analizi(df, etiketler)
    karsilastirmalar(df, etiketler)
    birliktelikler(df, etiketler)
    zamansal(df, etiketler)
    duyarlilik(df, etiketler)

    (CIKTI / "analiz_ozeti.json").write_text(
        json.dumps(ozet, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(ozet, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
