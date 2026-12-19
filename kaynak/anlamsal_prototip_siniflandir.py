import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


YENIDEN_KURULUM_DESENLERI = [
    r"\b(sil\w*|kaldir\w*).{0,50}\b(yukle|kur)\w*",
    r"\b(sil|kaldir)\s*,?\s*(yukle|kur)\w*",
]

VERI_SILME_DESENLERI = [
    r"\b(yanlislikla|veri|kayit|profil|sonuc|tahlil|rapor|gizle\w*).{0,35}\bsildim\w*",
    r"\bsildim\w*.{0,35}\b(yanlislikla|veri|kayit|profil|sonuc|tahlil|rapor|gizle\w*)",
]

DIGER_UYGULAMA_SILME_DESENLERI = [
    r"\b(\d+|bir kac|birkac|tane|farkli).{0,20}uygulama\w*.{0,25}sildim\w*",
    r"\bindirmek icin.{0,40}uygulama\w*.{0,25}sildim\w*",
]


KOD_KANITLARI = {
    "T1.1": [
        r"\b(acilm|acamiyorum|acamadim|kapan|donuyor|dondu|donma|"
        r"calism|hata|bozul|atiyor|beklenmeyen)\w*",
        r"\b(uygulama|sistem) cok(?:tu|uyor|er|me)\w*",
    ],
    "T1.2": [r"\b(yavas|kas[ıi]yor|gec yuklen|hizli)\w*"],
    "T1.3": [r"\b(sunucu|server|baglanti|aga baglan|network|cevrimdisi)\w*"],
    "T1.4": [r"\b(android|ios|iphone|samsung|huawei|tablet|cihaz|uyumlu|uyumsuz|telefonumda)\w*"],
    "T1.5": [r"\b(pil|sarj|batarya|depolama|ram|isin|mobil veri)\w*"],
    "T1.6": [r"\b(guncelle|surum|versiyon|eskiden|onceki hali)\w*"],
    "T1.7": [r"\b(indirilem|indirilm|kurulam|kurulmu|yuklenm|install|guncellenmiyor)\w*"],
    "T2.1": [r"\b(kayit ol|uye ol|hesap olustur|yeni hesap)\w*"],
    "T2.2": [r"\b(giris|parola|sifre|kullanici adi)\w*"],
    "T2.3": [r"\b(sms|otp|dogrulama kod|onay kod)\w*"],
    "T2.4": [r"\b(e devlet|edevlet)\w*"],
    "T2.5": [r"\b(parmak izi|yuz tan|biyometr|iki asama)\w*"],
    "T2.6": [r"\b(oturum|cikis yaptir|tekrar giris|her seferinde giris)\w*"],
    "T2.7": [
        r"\b(cocug|cocuk|yakin|vekil|annem|babam|evlad)\w*.{0,40}\b(hesap|profil|kayit|sonuc|tahlil)\w*",
        r"\b(hesap|profil|kayit|sonuc|tahlil)\w*.{0,40}\b(cocug|cocuk|yakin|vekil|annem|babam|evlad)\w*",
    ],
    "T3.1": [r"\b(kullanimi kolay|kullanimi zor|pratik|kullanisli|karmasik)\w*"],
    "T3.2": [r"\b(bulamiyorum|nerede|menu|gezin|ulasamiyorum)\w*"],
    "T3.3": [r"\b(tasarim|arayuz|gorunum|renk|yerlesim)\w*"],
    "T3.4": [r"\b(buton|tus|tikla|dokun|kaydir|geri tus)\w*"],
    "T3.5": [r"\b(yazi boyut|kontrast|ekran okuy|goremeyen|gorme engel)\w*"],
    "T3.6": [r"\b(yasli|engelli|dijital okur|kullanmayi bilmey)\w*"],
    "T3.7": [r"\b(dil secen|turkce|ceviri|yerellestir)\w*"],
    "T4.1": [r"\b(randevu bul|randevu ara|uygun randevu|bos randevu)\w*"],
    "T4.2": [r"\b(randevu al|randevu onay|randevu iptal|randevu degistir)\w*"],
    "T4.3": [r"\b(tahlil|laboratuvar|test sonuc|kan sonuc)\w*"],
    "T4.4": [r"\b(recete|ilac|rapor|istirahat)\w*"],
    "T4.5": [r"\b(rontgen|radyoloji|\bmr\b|tomografi|ultrason|goruntu)\w*"],
    "T4.6": [r"\b(asi|alerji|asi kart)\w*"],
    "T4.7": [r"\b(muayene|tani|hastalik gecmis|saglik gecmis)\w*"],
    "T4.8": [r"\b(hes kod|covid|korona|temasli|karantina|riskli)\w*"],
    "T4.9": [r"\b(bildirim gel|bildirim gelm|hatirlatma|haber verm|uyari gel)\w*"],
    "T4.10": [r"\b(pdf|indirip|disari aktar|paylas|doktoruma gonder)\w*"],
    "T4.11": [r"\b(entegra|senkron|hastaneden gel|sisteme dus)\w*"],
    "T4.12": [r"\b(aile profil|aile yonet|saglik profil)\w*"],
    "T5.1": [r"\b(yanlis|hatali)\w*.{0,25}\b(saglik bilgi|tahlil|sonuc|kayit|tani)\w*"],
    "T5.2": [r"\b(eksik|tam degil|gorunmuyor)\w*.{0,25}\b(tahlil|sonuc|kayit|recete|rapor|tani)\w*"],
    "T5.3": [r"\b(gecik|guncel degil|hala dusmedi|gun oldu|zamaninda)\w*.{0,25}\b(tahlil|sonuc|kayit|recete|rapor)\w*"],
    "T5.4": [r"\b(anlasil|yorumla|referans aral|aciklama)\w*"],
    "T5.5": [r"\b(bilimsel kaynak|kanita dayali|uzman kaynagi|bilimsel dayanak)\w*"],
    "T5.6": [r"\b(faydali|yararli|saglik takib|isimi kolay)\w*"],
    "T5.7": [r"\b(saglik riski|hasta guven|zarar|tehlik|yanlis tedavi)\w*"],
    "T6.1": [r"\b(konum izni|kamera izni|rehber izni|mikrofon izni|gereksiz izin|izin ist|izin ver)\w*"],
    "T6.2": [r"\b(gizlilik|mahrem|ozel saglik|kisisel veri)\w*"],
    "T6.3": [r"\b(hesabima gir|yetkisiz|hesap cal|ele gecir)\w*"],
    "T6.4": [r"\b(ucuncu taraf|sirketlerle paylas|veri paylas)\w*"],
    "T6.5": [r"\b(onayim|rizam|onam|veri sil|izni geri)\w*"],
    "T6.6": [r"\b(seffaf|neden topl|nasil islen|sorumlu kim)\w*"],
    "T6.7": [r"\b(bakanliga guven|kuruma guven|devlete guven)\w*"],
    "T6.8": [r"\b(gozetim|fisle|zorunlu takip|ozgurluk|etik)\w*"],
    "T7.1": [r"\b(ucret|abonelik|odeme|para|iade)\w*"],
    "T7.2": [r"\b(internetim yok|eski telefon|mobil veri|depolama yet)\w*"],
    "T7.3": [r"\b(ilimde yok|sehrimde yok|bu hastanede yok|ulkede yok)\w*"],
    "T7.4": [r"\b(cocuklar icin|yaslilar icin|hamileler icin|hasta grubu)\w*"],
    "T7.5": [r"\b(esitsiz|herkesin telefonu|interneti olmayan|dijital ucurum)\w*"],
    "T8.1": [r"\b(doktor|hekim|hemsire|saglik personel|hastane calisan)\w*"],
    "T8.2": [
        r"\b(kontenjan|kapasite|doktor yok|bos randevu yok|"
        r"hicbir randevu|randevu bulunmuyor|randevu bulam)\w*"
    ],
    "T8.3": [r"\b(ceza|sevk|kural|politika|yonetmelik)\w*"],
    "T8.4": [r"\b(destek|musteri hizmet|geri bildirim|cevap verm)\w*"],
    "T8.5": [r"\b(uygulamayla ilgisi yok|hastane sistemi|merkezi sistem)\w*"],
    "T9.1": [r"\b(kisisellestir|tema sec|tercih ayar)\w*"],
    "T9.2": [r"\b(gunluk|takip|gecmis|onceki kayit|olcum)\w*"],
    "T9.3": [r"\b(motivasyon|hedef|duzenli kullan|ilac hatirlat)\w*"],
    "T9.4": [r"\b(katilim|etkilesim|hedef kitle)\w*"],
    "T9.5": [r"\b(kullanmaya devam|hep kullan|kullanacagim)\w*"],
    "T9.6": [
        r"\b(uygulama|program|app|mhrs|enabiz|e nabiz|hes)\w*.{0,35}\b(sildim|silecegim|kaldirdim|kaldiracagim)\w*",
        r"\b(sildim|kaldirdim)\w*.{0,35}\b(uygulama|program|app|mhrs|enabiz|e nabiz|hes)\w*",
        r"\b(silecegim|kaldiracagim|artik kullanm|biraktim)\w*",
    ],
}

KOD_KARSIT_KANITLARI = {
    "T9.6": [
        r"\b(uygulamadan at|kendi kendine kapan|acilm|hata)\w*",
        *VERI_SILME_DESENLERI,
        *DIGER_UYGULAMA_SILME_DESENLERI,
        *YENIDEN_KURULUM_DESENLERI,
    ],
    "T1.7": [r"\b(kaldirdim|kaldiracagim|sildim|silecegim)\w*"],
    "T3.2": [r"\b(acilmiyor|giris yapam|uygulamadan at)\w*"],
    "T2.1": [r"\b(beklenmeyen hata|uygulama hata|uygulama acilm)\w*"],
    "T4.1": [r"\b(randevu aldim|randevu iptal|randevu onay)\w*"],
    "T8.2": [r"\b(ekran acilm|buton calism|uygulama hata)\w*"],
}

DAVRANIS_KANITLARI = {
    "S2.1": [r"\b(memnunum|memnun kaldim|cok begendim)\w*"],
    "S2.2": [r"\b(memnun degilim|memnun kalmadim|pismanim)\w*"],
    "S2.3": [r"\b(tavsiye ederim|oneriyorum|herkes kullansin)\w*"],
    "S2.4": [r"\b(tavsiye etmem|onermiyorum|indirmeyin|uzak durun)\w*"],
    "S2.5": [r"\b(kullanmaya devam|kullanacagim|hep kullan)\w*"],
    "S2.6": [
        r"\b(uygulama|program|app|mhrs|enabiz|e nabiz|hes)\w*.{0,35}\b(sildim|silecegim|kaldirdim|kaldiracagim)\w*",
        r"\b(sildim|kaldirdim)\w*.{0,35}\b(uygulama|program|app|mhrs|enabiz|e nabiz|hes)\w*",
        r"\b(silecegim|kaldiracagim|artik kullanm|biraktim)\w*",
    ],
}

KARSILASTIRMA_KANITLARI = {
    "S3.1": [r"\b(eski surum|onceki surum|onceki hali|eskiden|guncellemeden once|yeni surum)\w*"],
    "S3.2": [r"\b(web|tarayici|internet sitesi)\w*"],
    "S3.3": [r"\b(baska uygulama|diger uygulama|mhrs yerine|e nabiz yerine|hes yerine)\w*"],
}

OLUMLU_DUYGU = [
    r"\b(iyi|guzel|harika|mukemmel|faydali|yararli|begendim|memnun|tesekkur)\w*",
]
OLUMSUZ_DUYGU = [
    r"\b(kotu|berbat|rezalet|ise yaram|calism|acilm|hata|sorun|memnun degil|duzelt)\w*",
]
KARSITLIK_BAGLACI = [r"\b(ama|fakat|lakin|ancak|oysa|ragmen|simdi ise)\b"]


def eslesme_sayisi(metin: str, desenler: list[str]) -> int:
    return sum(bool(re.search(desen, metin)) for desen in desenler)


def metin_anahtari(metin: str) -> str:
    return hashlib.sha256(str(metin).encode("utf-8")).hexdigest()


def ortalama_havuzlama(
    son_gizli_durum: torch.Tensor,
    dikkat_maskesi: torch.Tensor,
) -> torch.Tensor:
    maskeli = son_gizli_durum.masked_fill(
        ~dikkat_maskesi[..., None].bool(), 0.0
    )
    return maskeli.sum(dim=1) / dikkat_maskesi.sum(dim=1)[..., None]


@torch.inference_mode()
def metinleri_gomme(
    metinler: list[str],
    tokenizer,
    model,
    batch_boyutu: int = 64,
) -> np.ndarray:
    parcalar = []
    for baslangic in range(0, len(metinler), batch_boyutu):
        batch = metinler[baslangic : baslangic + batch_boyutu]
        kodlanmis = tokenizer(
            [f"passage: {metin}" for metin in batch],
            max_length=256,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(model.device)
        cikti = model(**kodlanmis)
        gommu = ortalama_havuzlama(
            cikti.last_hidden_state, kodlanmis["attention_mask"]
        )
        parcalar.append(F.normalize(gommu, p=2, dim=1).cpu().numpy())
    return np.concatenate(parcalar).astype("float32")


def prototip_metinlerini_hazirla(
    hiyerarsi: pd.DataFrame,
    prototipler: pd.DataFrame,
) -> tuple[list[str], list[str], list[str]]:
    meta = hiyerarsi.set_index("alt_kod").to_dict("index")
    denetimler = {
        "T0.0": (
            "İçerik teması yok",
            "Belirli konu belirtilmemiş",
            "Genel övgü, genel eleştiri, tek söz, emoji veya konu dışı metin",
        ),
        "S2.0": (
            "Memnuniyet ve davranış yok",
            "Davranış sonucu belirtilmemiş",
            "Memnuniyet, tavsiye, devam etme veya bırakma açıkça ifade edilmiyor",
        ),
        "S3.0": (
            "Karşılaştırma yok",
            "Karşılaştırma belirtilmemiş",
            "Sürüm, web veya başka uygulama karşılaştırması yapılmıyor",
        ),
    }
    kodlar = []
    metinler = []
    tipler = []
    for satir in prototipler.itertuples(index=False):
        if satir.alt_kod in meta:
            bilgi = meta[satir.alt_kod]
            tanim = (
                f"{bilgi['ana_tema']}. {bilgi['alt_tema']}. "
                f"{bilgi['kisa_tanim']}."
            )
        else:
            ana, alt, kisa = denetimler[satir.alt_kod]
            tanim = f"{ana}. {alt}. {kisa}."
        for metin in [tanim, satir.ornek_1, satir.ornek_2]:
            kodlar.append(satir.alt_kod)
            metinler.append(str(metin))
            tipler.append("olumlu")
        kodlar.append(satir.alt_kod)
        metinler.append(str(satir.karistirilmamali))
        tipler.append("karşıt")
    return kodlar, metinler, tipler


def kod_puanlarini_birlestir(
    yorum_gommuleri: np.ndarray,
    prototip_gommuleri: np.ndarray,
    prototip_kodlari: list[str],
    prototip_tipleri: list[str],
) -> tuple[np.ndarray, list[str]]:
    kod_sirasi = list(dict.fromkeys(prototip_kodlari))
    puanlar = np.empty(
        (len(yorum_gommuleri), len(kod_sirasi)), dtype="float32"
    )
    for sira, kod in enumerate(kod_sirasi):
        olumlu_indeksler = [
            i for i, prototip_kodu in enumerate(prototip_kodlari)
            if prototip_kodu == kod and prototip_tipleri[i] == "olumlu"
        ]
        karsit_indeksler = [
            i for i, prototip_kodu in enumerate(prototip_kodlari)
            if prototip_kodu == kod and prototip_tipleri[i] == "karşıt"
        ]
        benzerlik = yorum_gommuleri @ prototip_gommuleri[olumlu_indeksler].T
        # Somut örneklerden birine güçlü benzerlik, soyut tanım ortalamasında
        # kaybolmamalı; en iyi iki prototipin dengeli birleşimi kullanılır.
        sirali = np.sort(benzerlik, axis=1)
        olumlu_puan = 0.7 * sirali[:, -1] + 0.3 * sirali[:, -2]
        karsit_puan = (
            yorum_gommuleri @ prototip_gommuleri[karsit_indeksler].T
        ).max(axis=1)
        puanlar[:, sira] = olumlu_puan - 0.16 * karsit_puan
    return puanlar, kod_sirasi


def en_iyi(
    puan_satiri: np.ndarray,
    indeksler: list[int],
    kod_sirasi: list[str],
) -> list[tuple[str, float]]:
    return sorted(
        (
            (kod_sirasi[indeks], float(puan_satiri[indeks]))
            for indeks in indeksler
        ),
        key=lambda oge: oge[1],
        reverse=True,
    )


def siniflandir(
    veri: pd.DataFrame,
    puanlar: np.ndarray,
    kod_sirasi: list[str],
) -> pd.DataFrame:
    kod_indeksi = {kod: sira for sira, kod in enumerate(kod_sirasi)}
    niyet_indeksleri = [
        kod_indeksi[kod] for kod in kod_sirasi if kod.startswith("N")
    ]
    icerik_indeksleri = [
        kod_indeksi[kod]
        for kod in kod_sirasi
        if kod.startswith("T") and kod != "T0.0"
    ]
    duygu_indeksleri = [
        kod_indeksi[kod]
        for kod in ["S1.1", "S1.2", "S1.3", "S1.4"]
    ]
    davranis_indeksleri = [
        kod_indeksi[kod] for kod in kod_sirasi if kod.startswith("S2.")
    ]
    karsilastirma_indeksleri = [
        kod_indeksi[kod] for kod in kod_sirasi if kod.startswith("S3.")
    ]

    kayitlar = []
    for satir_no, satir in veri.iterrows():
        skor = puanlar[satir_no].copy()
        puan = int(satir["puan"])
        kelime = int(satir["yorum_kelime_sayısı"])
        metin = str(satir["normalleştirilmiş_metin"]).lower()
        uygulama = str(satir["uygulama_adı"]).lower()
        yeniden_kurulum = bool(
            eslesme_sayisi(metin, YENIDEN_KURULUM_DESENLERI)
        )
        veri_silme = bool(eslesme_sayisi(metin, VERI_SILME_DESENLERI))
        diger_uygulama_silme = bool(
            eslesme_sayisi(metin, DIGER_UYGULAMA_SILME_DESENLERI)
        )

        kanitli_icerik_kodlari = set()
        for kod, desenler in KOD_KANITLARI.items():
            adet = eslesme_sayisi(metin, desenler)
            if adet:
                skor[kod_indeksi[kod]] += min(0.075, 0.050 * adet)
                kanitli_icerik_kodlari.add(kod)
        for kod, desenler in KOD_KARSIT_KANITLARI.items():
            if eslesme_sayisi(metin, desenler):
                skor[kod_indeksi[kod]] -= 0.070

        saglik_verisi = bool(
            re.search(
                r"\b(tahlil|laboratuvar|test sonucu|kan sonucu|recete|"
                r"rapor|tani|muayene|radyoloji|rontgen|mr|tomografi|"
                r"asi kaydi|saglik kaydi)\w*",
                metin,
            )
        )
        if saglik_verisi and re.search(
            r"\b(eksik|gorunmuyor|goremiyorum|yok|kayip)\w*", metin
        ):
            skor[kod_indeksi["T5.2"]] += 0.060
            kanitli_icerik_kodlari.add("T5.2")
        if saglik_verisi and re.search(
            r"\b(yanlis|hatali|dogru degil)\w*", metin
        ):
            skor[kod_indeksi["T5.1"]] += 0.060
            kanitli_icerik_kodlari.add("T5.1")
        if saglik_verisi and re.search(
            r"\b(gecik|guncel degil|hala dusmedi|gun oldu|zamaninda|"
            r"gec gorun)\w*",
            metin,
        ):
            skor[kod_indeksi["T5.3"]] += 0.060
            kanitli_icerik_kodlari.add("T5.3")
        if (
            "hayat eve" in uygulama
            and re.search(
                r"\b(konum|yogunluk harita|risk harita|hes kod|covid|"
                r"korona|karantina|temasli)\w*",
                metin,
            )
        ):
            skor[kod_indeksi["T4.8"]] += 0.060
            kanitli_icerik_kodlari.add("T4.8")

        teknik_kanit = bool(
            kanitli_icerik_kodlari
            & {"T1.1", "T1.2", "T1.3", "T1.4", "T1.5", "T1.6", "T1.7"}
        )
        is_akisi_kanit = bool(
            kanitli_icerik_kodlari
            & {
                "T2.1", "T2.2", "T2.3", "T2.4", "T2.5", "T2.6",
                "T2.7", "T4.1", "T4.2", "T4.3", "T4.4", "T4.5",
                "T4.6", "T4.7", "T4.8", "T4.9", "T4.10", "T4.11",
            }
        )
        veri_kanit = bool(
            kanitli_icerik_kodlari
            & {"T5.1", "T5.2", "T5.3", "T4.3", "T4.4", "T4.5", "T4.6", "T4.7"}
        ) and bool(re.search(r"\b(eksik|yanlis|yok|gecik|gorunm|dusm)\w*", metin))
        hizmet_kanit = bool(
            kanitli_icerik_kodlari
            & {"T8.1", "T8.2", "T8.3"}
        )
        if teknik_kanit:
            skor[kod_indeksi["N1.1"]] += 0.065
        if is_akisi_kanit:
            skor[kod_indeksi["N1.2"]] += 0.050
        if veri_kanit:
            skor[kod_indeksi["N1.3"]] += 0.065
        if hizmet_kanit:
            skor[kod_indeksi["N1.4"]] += 0.060
        yeni_ozellik_istegi = bool(
            re.search(
                r"\b(ekleyin|eklenmeli|ozellik gelsin|ozellik olsun|"
                r"yeni ozellik getirilsin|ekleme yapin)\w*",
                metin,
            )
        )
        iyilestirme_istegi = bool(
            re.search(
                r"\b(duzeltin|gelistirin|iyilestirin|eski haline|"
                r"duzeltilmeli|iyilestirilmeli)\w*",
                metin,
            )
        )
        if yeni_ozellik_istegi:
            skor[kod_indeksi["N2.1"]] += 0.070
        if iyilestirme_istegi:
            skor[kod_indeksi["N2.2"]] += 0.070
        ham_metin = str(satir["anonimleştirilmiş_yorum"]).lower()
        soru_var = bool(
            "?" in ham_metin
            or re.search(r"\b(nasil|nerede|neden|niye|acaba)\b", metin)
        )
        if soru_var:
            skor[kod_indeksi["N4.1"]] += 0.045
        destek_istegi = bool(
            re.search(
                r"\b(yardim|destek olun|donus yap|cevap ver|yardim edin)\w*",
                metin,
            )
        )
        if destek_istegi:
            skor[kod_indeksi["N4.4"]] += 0.060

        # Puan, yalnızca duygu yöneliminde zayıf bir ikincil kanıttır.
        if puan >= 4:
            skor[kod_indeksi["S1.1"]] += 0.012
        elif puan <= 2:
            skor[kod_indeksi["S1.2"]] += 0.012
        else:
            skor[kod_indeksi["S1.3"]] += 0.006

        olumlu_duygu_var = bool(eslesme_sayisi(metin, OLUMLU_DUYGU))
        olumsuz_duygu_var = bool(eslesme_sayisi(metin, OLUMSUZ_DUYGU))
        if olumlu_duygu_var:
            skor[kod_indeksi["S1.1"]] += 0.030
        if olumsuz_duygu_var:
            skor[kod_indeksi["S1.2"]] += 0.035
        karisik_duygu_kaniti = (
            olumlu_duygu_var
            and olumsuz_duygu_var
            and eslesme_sayisi(metin, KARSITLIK_BAGLACI)
        )
        if karisik_duygu_kaniti:
            skor[kod_indeksi["S1.4"]] += 0.075
        else:
            skor[kod_indeksi["S1.4"]] -= 0.070

        dogal_dil_yok = not re.search(
            r"[a-zçğıöşü]", metin, flags=re.IGNORECASE
        )
        if dogal_dil_yok:
            skor[kod_indeksi["N6.3"]] += 0.25
        elif kelime <= 2 and not kanitli_icerik_kodlari:
            skor[kod_indeksi["N6.2"]] += 0.045
        niyet_sirali = en_iyi(skor, niyet_indeksleri, kod_sirasi)
        genel_degerlendirme = bool(
            re.search(
                r"\b(iyi|guzel|harika|mukemmel|kotu|berbat|rezalet|"
                r"faydali|yararli|begendim|memnun)\w*",
                metin,
            )
        )
        tavsiye_var = bool(
            re.search(
                r"\b(tavsiye ederim|tavsiye etmem|oneriyorum|onermiyorum|"
                r"indirmeyin|herkes kullansin|uzak durun)\w*",
                metin,
            )
        )
        cozum_var = bool(
            re.search(
                r"\b(silip tekrar yukleyin|ayarlardan.{0,40}"
                r"(duzel|cozul|acil)|bu sekilde duzeldi|"
                r"soyle yaptim.{0,60}(duzel|cozul|acil)|cozum su)\w*",
                metin,
            )
        )
        karsilastirma_var = any(
            eslesme_sayisi(metin, desenler)
            for desenler in KARSILASTIRMA_KANITLARI.values()
        )
        niyet_kodlari = []
        if dogal_dil_yok:
            niyet_kodlari = ["N6.3"]
        elif kelime <= 3 and not kanitli_icerik_kodlari:
            niyet_kodlari = [
                "N6.1" if genel_degerlendirme else "N6.2"
            ]
        else:
            sorun_adaylari = []
            if teknik_kanit:
                sorun_adaylari.append("N1.1")
            if is_akisi_kanit:
                sorun_adaylari.append("N1.2")
            if veri_kanit:
                sorun_adaylari.append("N1.3")
            if hizmet_kanit:
                sorun_adaylari.append("N1.4")
            if sorun_adaylari:
                niyet_kodlari.append(
                    max(
                        sorun_adaylari,
                        key=lambda kod: skor[kod_indeksi[kod]],
                    )
                )

            if yeni_ozellik_istegi:
                talep_kodu = "N2.1"
                if kanitli_icerik_kodlari & {"T9.1", "T4.12"}:
                    talep_kodu = "N2.3"
                elif kanitli_icerik_kodlari & {"T4.10", "T4.11"}:
                    talep_kodu = "N2.4"
                elif kanitli_icerik_kodlari & {"T3.5", "T3.6", "T3.7"}:
                    talep_kodu = "N2.5"
                niyet_kodlari.append(talep_kodu)
            elif iyilestirme_istegi:
                niyet_kodlari.append("N2.2")

            if destek_istegi:
                niyet_kodlari.append("N4.4")
            elif soru_var and not sorun_adaylari:
                if saglik_verisi:
                    niyet_kodlari.append("N4.2")
                elif hizmet_kanit:
                    niyet_kodlari.append("N4.3")
                else:
                    niyet_kodlari.append("N4.1")

            if cozum_var:
                niyet_kodlari.append("N5.1")
            if tavsiye_var:
                niyet_kodlari.append("N5.3")
            if karsilastirma_var:
                niyet_kodlari.append("N3.4")
            if olumlu_duygu_var and olumsuz_duygu_var:
                niyet_kodlari.append("N3.3")

            if not niyet_kodlari:
                if karsilastirma_var:
                    niyet_kodlari.append("N3.4")
                elif olumlu_duygu_var and olumsuz_duygu_var:
                    niyet_kodlari.append("N3.3")
                elif olumlu_duygu_var or puan >= 4:
                    niyet_kodlari.append("N3.1")
                elif olumsuz_duygu_var or puan <= 2:
                    niyet_kodlari.append("N3.2")
                else:
                    niyet_kodlari.append(niyet_sirali[0][0])
        niyet_kodlari = list(dict.fromkeys(niyet_kodlari))[:3]

        icerik_sirali = en_iyi(skor, icerik_indeksleri, kod_sirasi)
        konu_yok = float(skor[kod_indeksi["T0.0"]])
        konu_marji = icerik_sirali[0][1] - konu_yok
        icerik_kodlari = []
        kisa_ve_konusu_belirsiz = (
            kelime <= 3 and not kanitli_icerik_kodlari
        )
        if yeniden_kurulum or veri_silme or diger_uygulama_silme:
            kanitli_icerik_kodlari.discard("T9.6")
        if kanitli_icerik_kodlari:
            kanit_sirali = [
                (kod, float(skor[kod_indeksi[kod]]))
                for kod in kanitli_icerik_kodlari
            ]
            kanit_sirali.sort(key=lambda oge: oge[1], reverse=True)
            icerik_kodlari = [
                kod
                for kod, deger in kanit_sirali
                if deger >= kanit_sirali[0][1] - 0.080
            ][:4]
            icerik_karar_turu = "bağlamsal kanıt ve anlamsal benzerlik"
        elif not kisa_ve_konusu_belirsiz and konu_marji >= 0.060:
            icerik_kodlari.append(icerik_sirali[0][0])
            icerik_karar_turu = "yalnızca güçlü anlamsal benzerlik"
        else:
            icerik_karar_turu = "belirli içerik teması yok"

        duygu_sirali = en_iyi(skor, duygu_indeksleri, kod_sirasi)
        duygu_kodu = duygu_sirali[0][0]
        pozitif = float(skor[kod_indeksi["S1.1"]])
        negatif = float(skor[kod_indeksi["S1.2"]])
        puan_metin_celiskisi = (
            (
                puan >= 4
                and duygu_kodu == "S1.2"
                and olumsuz_duygu_var
                and not olumlu_duygu_var
            )
            or (
                puan <= 2
                and duygu_kodu == "S1.1"
                and olumlu_duygu_var
                and not olumsuz_duygu_var
            )
        )

        davranis_kanitli = set()
        for kod, desenler in DAVRANIS_KANITLARI.items():
            if kod == "S2.6" and (
                yeniden_kurulum or veri_silme or diger_uygulama_silme
            ):
                continue
            if eslesme_sayisi(metin, desenler):
                skor[kod_indeksi[kod]] += 0.080
                davranis_kanitli.add(kod)
        davranis_sirali = en_iyi(skor, davranis_indeksleri, kod_sirasi)
        davranis_yok = next(
            deger for kod, deger in davranis_sirali if kod == "S2.0"
        )
        davranis_adaylari = [
            oge for oge in davranis_sirali if oge[0] != "S2.0"
        ]
        davranis_kodlari = []
        if (
            davranis_adaylari[0][0] in davranis_kanitli
            and davranis_adaylari[0][1] >= davranis_yok
        ):
            davranis_kodlari.append(davranis_adaylari[0][0])
            if (
                davranis_adaylari[1][0] in davranis_kanitli
                and
                davranis_adaylari[1][1]
                >= davranis_adaylari[0][1] - 0.012
            ):
                davranis_kodlari.append(davranis_adaylari[1][0])

        karsilastirma_kanitli = set()
        for kod, desenler in KARSILASTIRMA_KANITLARI.items():
            if eslesme_sayisi(metin, desenler):
                skor[kod_indeksi[kod]] += 0.080
                karsilastirma_kanitli.add(kod)
        karsilastirma_sirali = en_iyi(
            skor, karsilastirma_indeksleri, kod_sirasi
        )
        karsilastirma_yok = next(
            deger
            for kod, deger in karsilastirma_sirali
            if kod == "S3.0"
        )
        karsilastirma_adaylari = [
            oge for oge in karsilastirma_sirali if oge[0] != "S3.0"
        ]
        karsilastirma_kodlari = []
        if (
            karsilastirma_adaylari[0][0] in karsilastirma_kanitli
            and karsilastirma_adaylari[0][1] >= karsilastirma_yok
        ):
            karsilastirma_kodlari.append(karsilastirma_adaylari[0][0])

        marjlar = [
            niyet_sirali[0][1] - niyet_sirali[1][1],
            duygu_sirali[0][1] - duygu_sirali[1][1],
            abs(konu_marji),
        ]
        en_dusuk_marj = min(marjlar)
        if en_dusuk_marj >= 0.020:
            guven = "yüksek"
        elif en_dusuk_marj >= 0.007:
            guven = "orta"
        else:
            guven = "düşük"

        kayitlar.append(
            {
                "metin_anahtarı": satir["metin_anahtarı"],
                "anlamsal_niyet_kodları": ";".join(niyet_kodlari),
                "anlamsal_içerik_kodları": ";".join(icerik_kodlari),
                "anlamsal_duygu_kodu": duygu_kodu,
                "puan_metin_çelişkisi": int(puan_metin_celiskisi),
                "anlamsal_davranış_kodları": ";".join(
                    davranis_kodlari
                ),
                "anlamsal_karşılaştırma_kodları": ";".join(
                    karsilastirma_kodlari
                ),
                "sınıflandırma_güven_düzeyi": guven,
                "manuel_doğrulama_gerekli_mi": int(guven == "düşük"),
                "içerik_karar_türü": icerik_karar_turu,
                "içerik_kanıt_kodları": ";".join(
                    sorted(kanitli_icerik_kodlari)
                ),
                "en_iyi_içerik_kodu": icerik_sirali[0][0],
                "en_iyi_içerik_puanı": round(icerik_sirali[0][1], 6),
                "içerik_tema_yok_puanı": round(konu_yok, 6),
                "içerik_karar_marjı": round(konu_marji, 6),
                "niyet_karar_marjı": round(
                    niyet_sirali[0][1] - niyet_sirali[1][1], 6
                ),
                "duygu_karar_marjı": round(
                    duygu_sirali[0][1] - duygu_sirali[1][1], 6
                ),
                "sınıflandırma_yöntemi": (
                    "Çok dilli E5 tam metin gömmesi ve karşıt ayrımlı "
                    "Türkçe tema prototipleri"
                ),
            }
        )
    return pd.DataFrame(kayitlar)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tam metin gömmülerini Türkçe tema prototipleriyle sınıflandırır."
    )
    parser.add_argument(
        "--yorumlar",
        type=Path,
        default=Path("data/anlamsal/tum_benzersiz_yorumlar_ve_adaylar.csv"),
    )
    parser.add_argument(
        "--yorum-gommuleri",
        type=Path,
        default=Path("data/anlamsal/tum_yorum_gommuleri.npy"),
    )
    parser.add_argument(
        "--hiyerarsi",
        type=Path,
        default=Path("config/literature_theme_hierarchy.csv"),
    )
    parser.add_argument(
        "--prototipler",
        type=Path,
        default=Path("config/anlamsal_tema_prototipleri.csv"),
    )
    parser.add_argument(
        "--e5-model",
        type=Path,
        default=Path("modeller/cok-dilli-e5-kucuk"),
    )
    parser.add_argument(
        "--prototip-puanlari",
        type=Path,
        default=Path("data/anlamsal/prototip_benzerlik_puanlari.npy"),
    )
    parser.add_argument(
        "--kod-sirasi",
        type=Path,
        default=Path("data/anlamsal/prototip_kod_sirasi.csv"),
    )
    parser.add_argument(
        "--cikti",
        type=Path,
        default=Path("data/anlamsal/anlamsal_siniflandirmalar.csv"),
    )
    parser.add_argument(
        "--tam-girdi",
        type=Path,
        default=Path("makale_teslim_paketi/yorum_analiz_veri_seti.csv"),
    )
    parser.add_argument(
        "--tam-cikti",
        type=Path,
        default=Path("data/anlamsal/anlamsal_siniflandirmalar_tum.csv"),
    )
    parser.add_argument("--puanlari-yenile", action="store_true")
    args = parser.parse_args()

    veri = pd.read_csv(args.yorumlar, encoding="utf-8-sig", low_memory=False)
    yorum_gommuleri = np.load(args.yorum_gommuleri)
    if len(veri) != len(yorum_gommuleri):
        raise ValueError(
            f"Yorum ve gömmü sayıları farklı: {len(veri)} != "
            f"{len(yorum_gommuleri)}"
        )
    hiyerarsi = pd.read_csv(
        args.hiyerarsi, encoding="utf-8-sig", dtype=str
    ).fillna("")
    prototipler = pd.read_csv(
        args.prototipler, encoding="utf-8-sig", dtype=str
    ).fillna("")

    if args.puanlari_yenile or not args.prototip_puanlari.exists():
        (
            prototip_kodlari,
            prototip_metinleri,
            prototip_tipleri,
        ) = prototip_metinlerini_hazirla(hiyerarsi, prototipler)
        tokenizer = AutoTokenizer.from_pretrained(
            args.e5_model, local_files_only=True
        )
        model = AutoModel.from_pretrained(
            args.e5_model,
            dtype=torch.float16,
            local_files_only=True,
        ).to("cuda")
        model.eval()
        prototip_gommuleri = metinleri_gomme(
            prototip_metinleri, tokenizer, model
        )
        puanlar, kod_sirasi = kod_puanlarini_birlestir(
            yorum_gommuleri,
            prototip_gommuleri,
            prototip_kodlari,
            prototip_tipleri,
        )
        args.prototip_puanlari.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.prototip_puanlari, puanlar)
        pd.DataFrame({"alt_kod": kod_sirasi}).to_csv(
            args.kod_sirasi, index=False, encoding="utf-8-sig"
        )
    else:
        puanlar = np.load(args.prototip_puanlari)
        kod_sirasi = pd.read_csv(
            args.kod_sirasi, encoding="utf-8-sig"
        )["alt_kod"].tolist()

    if puanlar.shape != (len(veri), len(kod_sirasi)):
        raise ValueError(
            f"Puan matrisi boyutu geçersiz: {puanlar.shape}"
        )
    sonuc = siniflandir(veri, puanlar, kod_sirasi)
    sonuc = veri[
        [
            "metin_anahtarı",
            "kaynak_satır_numarası",
            "uygulama_adı",
            "mağaza",
            "puan",
            "anonimleştirilmiş_yorum",
            "normalleştirilmiş_metin",
            "yorum_kelime_sayısı",
        ]
    ].merge(
        sonuc,
        on="metin_anahtarı",
        how="left",
        validate="one_to_one",
    )
    sonuc.to_csv(args.cikti, index=False, encoding="utf-8-sig")
    print(f"Yazıldı: {args.cikti} ({len(sonuc):,} benzersiz yorum)")
    print(
        sonuc["sınıflandırma_güven_düzeyi"]
        .value_counts(dropna=False)
        .to_string()
    )

    tam_gerekli = [
        "kaynak_satır_numarası",
        "uygulama_adı",
        "mağaza",
        "puan",
        "anonimleştirilmiş_yorum",
        "normalleştirilmiş_metin",
        "yorum_kelime_sayısı",
    ]
    tam_veri = pd.read_csv(
        args.tam_girdi,
        encoding="utf-8-sig",
        usecols=tam_gerekli,
        low_memory=False,
    ).fillna(
        {
            "anonimleştirilmiş_yorum": "",
            "normalleştirilmiş_metin": "",
            "yorum_kelime_sayısı": 0,
        }
    )
    tam_veri["metin_anahtarı"] = tam_veri[
        "normalleştirilmiş_metin"
    ].map(metin_anahtari)
    benzersiz_indeks = pd.Series(
        np.arange(len(veri)), index=veri["metin_anahtarı"]
    )
    esleme = tam_veri["metin_anahtarı"].map(benzersiz_indeks)
    if esleme.isna().any():
        raise ValueError(
            f"{int(esleme.isna().sum())} tam veri satırı gömmüyle eşleşmedi"
        )
    tam_puanlar = puanlar[esleme.astype(int).to_numpy()]
    tam_siniflandirma = siniflandir(
        tam_veri.reset_index(drop=True),
        tam_puanlar,
        kod_sirasi,
    )
    # Aynı metin anahtarı birden çok puan veya uygulamada bulunabildiği için
    # doğrudan yatay birleştirme yerine satır sırası korunur.
    tam_sonuc = pd.concat(
        [
            tam_veri.reset_index(drop=True),
            tam_siniflandirma.drop(
                columns=["metin_anahtarı"], errors="ignore"
            ).reset_index(drop=True),
        ],
        axis=1,
    )
    tam_sonuc.to_csv(
        args.tam_cikti, index=False, encoding="utf-8-sig"
    )
    print(f"Yazıldı: {args.tam_cikti} ({len(tam_sonuc):,} yorum)")


if __name__ == "__main__":
    main()
