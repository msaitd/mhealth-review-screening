import argparse
import csv
import re
import unicodedata
from pathlib import Path

import pandas as pd


CATEGORY_DEFINITIONS = [
    {
        "key": "technical_error_crash",
        "label_tr": "Teknik hata / açılmama / çökme",
        "description": "Uygulamanın hata vermesi, açılmaması, çökmesi veya işlem tamamlayamaması.",
        "priority": 10,
        "patterns": [
            r"\bhata\b", r"hata ver", r"acilmiyor", r"calismiyor", r"cokuyor", r"atik?yor",
            r"beyaz ekran", r"siyah ekran", r"beklenmeyen", r"sunucu", r"baglanti hatasi",
            r"internet yok", r"islem yap", r"islem tamamlan", r"cevap vermiyor",
            r"acilmio", r"yuklenmiyor", r"yuklemiyor", r"kurulmuyor", r"olmuyor",
            r"acilmayan", r"giremiyorum", r"giremiyoruz", r"girilmiyor", r"kullanmiyorum", r"kullanamiyorum",
        ],
    },
    {
        "key": "login_verification",
        "label_tr": "Giriş / doğrulama / şifre / kod",
        "description": "Giriş, e-Devlet, şifre, SMS, doğrulama kodu veya hesap erişimi sorunu.",
        "priority": 20,
        "patterns": [
            r"giris", r"oturum", r"sifre", r"parola", r"e devlet", r"edevlet",
            r"dogrulama", r"sms", r"\bkod\b", r"kodu gel", r"kod gel", r"kod gonder",
            r"hesap", r"uye", r"kimlik", r"tc kimlik", r"eslesme saglanamadi",
            r"giremiyorum", r"giris yap", r"giris yok",
        ],
    },
    {
        "key": "appointment_access",
        "label_tr": "Randevu erişimi / MHRS süreci",
        "description": "Randevu alma, bulma, onaylama, iptal etme veya hekim/hastane randevusu süreci.",
        "priority": 30,
        "patterns": [
            r"randevu", r"mhrs", r"hekim", r"doktor", r"poliklinik", r"muayene",
            r"hastane", r"slot", r"sira", r"onayla", r"iptal", r"alo 182",
            r"randevuyu", r"randevum", r"randevu alam", r"randevu bul",
        ],
    },
    {
        "key": "health_record_access",
        "label_tr": "Sağlık kaydı / sonuç / rapor erişimi",
        "description": "Tahlil, tetkik, reçete, rapor, aşı, test sonucu veya sağlık kaydı görüntüleme.",
        "priority": 40,
        "patterns": [
            r"tahlil", r"tetkik", r"sonuc", r"rapor", r"recete", r"ilac", r"asi",
            r"asi kart", r"test sonucu", r"pcr", r"radyoloji", r"goruntu", r"mr\b",
            r"kan sonucu", r"laboratuvar", r"e nabiz", r"enabiz",
        ],
    },
    {
        "key": "hes_covid_operations",
        "label_tr": "HES / COVID işlemleri",
        "description": "HES kodu, risk haritası, COVID, temaslılık, karantina veya pandemi süreci.",
        "priority": 50,
        "patterns": [
            r"\bhes\b", r"hes kod", r"covid", r"korona", r"corona", r"pandemi",
            r"karantina", r"temasli", r"risk harita", r"izolasyon", r"hayat eve sigar",
            r"pcr", r"asi kart",
        ],
    },
    {
        "key": "performance_battery",
        "label_tr": "Performans / yavaşlık / pil",
        "description": "Yavaşlık, donma, kasma, takılma, şarj veya pil tüketimi.",
        "priority": 60,
        "patterns": [
            r"yavas", r"donuyor", r"donma", r"kasiyor", r"takiliyor", r"gec aciliyor",
            r"bekletiyor", r"pil", r"sarj", r"batarya", r"isin", r"cok gec",
            r"guc tuket", r"arka planda", r"arkada calis",
        ],
    },
    {
        "key": "update_version_problem",
        "label_tr": "Güncelleme / sürüm sorunu",
        "description": "Güncelleme sonrası bozulma, eski-yeni sürüm karşılaştırması veya versiyon sorunu.",
        "priority": 70,
        "patterns": [
            r"guncelleme", r"guncelledim", r"guncel", r"surum", r"versiyon",
            r"eski surum", r"yeni surum", r"eskisi", r"onceki", r"update",
            r"\beski\b", r"eskiden", r"daha iyiydi", r"yeni hali", r"yeni arayuz",
        ],
    },
    {
        "key": "usability_interface",
        "label_tr": "Kullanılabilirlik / arayüz",
        "description": "Arayüz, menü, kullanım kolaylığı, karmaşıklık veya tasarım deneyimi.",
        "priority": 80,
        "patterns": [
            r"arayuz", r"menu", r"kullanisli", r"kullanimi zor", r"zor kullani",
            r"karmasik", r"tasarim", r"ekran", r"anlasil", r"pratik", r"kolay",
            r"zorlan", r"zorlastir", r"zorlasti", r"imkansiz", r"islevsiz",
        ],
    },
    {
        "key": "privacy_security",
        "label_tr": "Gizlilik / güvenlik / izinler",
        "description": "Kişisel veri, güvenlik, gizlilik, konum, bluetooth veya izin kaygısı.",
        "priority": 90,
        "patterns": [
            r"gizlilik", r"guvenlik", r"kisisel veri", r"mahremiyet", r"izin",
            r"konum", r"bluetooth", r"takip", r"veriler", r"guvenilir",
        ],
    },
    {
        "key": "notification_reminder",
        "label_tr": "Bildirim / hatırlatma",
        "description": "Bildirim, hatırlatma, mesaj veya uyarı deneyimi.",
        "priority": 100,
        "patterns": [
            r"bildirim", r"hatirlat", r"uyari", r"mesaj", r"mail", r"alarm",
        ],
    },
    {
        "key": "service_quality_system",
        "label_tr": "Sağlık hizmeti / sistem deneyimi",
        "description": "Uygulama dışındaki sağlık hizmeti, hastane, doktor, sıra veya kamu hizmeti deneyimi.",
        "priority": 110,
        "patterns": [
            r"saglik bakan", r"hastane", r"doktor", r"hekim", r"muayene", r"poliklinik",
            r"devlet hast", r"saglik sistemi", r"hasta", r"hizmet", r"alo 182",
        ],
    },
    {
        "key": "feature_request",
        "label_tr": "Özellik isteği / öneri",
        "description": "Yeni özellik, iyileştirme talebi veya öneri.",
        "priority": 120,
        "patterns": [
            r"eklen", r"olmali", r"olsun", r"gelmeli", r"gelsin", r"isterim",
            r"istiyoruz", r"oner", r"tavsiye", r"gelistir", r"parmak izi",
            r"eksik", r"bolum yok", r"bolumu yok",
        ],
    },
    {
        "key": "question_information",
        "label_tr": "Soru / bilgi arayışı",
        "description": "Kullanıcının uygulama veya sağlık süreci hakkında soru sorması.",
        "priority": 130,
        "patterns": [
            r"nasil", r"nerede", r"nerden", r"ne zaman", r"neden", r"var mi",
            r"yok mu", r"mi acaba", r"bilen", r"yardim",
        ],
    },
    {
        "key": "positive_experience",
        "label_tr": "Olumlu deneyim / memnuniyet",
        "description": "Memnuniyet, teşekkür, fayda, kolaylık veya olumlu değerlendirme.",
        "priority": 140,
        "patterns": [
            r"tesekkur", r"\bguzel\b", r"cok guzel", r"guzeldi", r"guzel bir",
            r"\biyi\b", r"cok iyi", r"iyi bir", r"iyiydi", r"iyidir",
            r"harika", r"mukemmel", r"basarili", r"faydali", r"memnun", r"super",
            r"begendim", r"begeniyorum", r"begendik", r"elinize saglik",
            r"\bkolay\b", r"kolaydi", r"kolayca", r"pratik", r"muthis", r"fevkalade", r"yararli",
            r"tesekur", r"basarilar", r"olmazsa olmaz", r"sorunsuz", r"sikinti yok",
            r"sikinti cekmeden", r"calisiyor",
        ],
    },
    {
        "key": "negative_general",
        "label_tr": "Genel olumsuz değerlendirme",
        "description": "Belirgin teknik ayrıntı vermeyen genel olumsuzluk veya memnuniyetsizlik.",
        "priority": 150,
        "patterns": [
            r"kotu", r"berbat", r"rezalet", r"sacma", r"cop", r"ise yaram",
            r"yaramiyor", r"yaramaz", r"gereksiz", r"memnun degil", r"begenmedim",
            r"begenem", r"tras", r"sinir", r"sikintili", r"sikinti var", r"sikinti yas",
            r"sikinti cekiyorum", r"igren", r"degmez", r"olmamis", r"halta yaramaz",
            r"kabul etmiyoruz", r"psikoloji", r"zorla", r"iyi degil", r"guzel degil",
            r"faydali degil", r"hic .* degil", r"hic begen", r"malasef", r"maalesef", r"yazik",
        ],
    },
    {
        "key": "short_unclear",
        "label_tr": "Kısa / anlaşılmayan yorum",
        "description": "Emoji, isim, tek kelimelik veya bağlamı analiz için yeterli olmayan yorum.",
        "priority": 900,
        "patterns": [],
    },
]


PROBLEM_CATEGORIES = {
    "technical_error_crash",
    "login_verification",
    "appointment_access",
    "health_record_access",
    "hes_covid_operations",
    "performance_battery",
    "update_version_problem",
    "usability_interface",
    "privacy_security",
    "notification_reminder",
    "service_quality_system",
}


TURKISH_SIGNAL_TERMS = [
    "uygulama",
    "giris",
    "randevu",
    "saglik",
    "guncelleme",
    "acilmiyor",
    "calismiyor",
    "hata",
    "kod",
    "sifre",
    "mhrs",
    "nabiz",
    "hes",
    "tahlil",
    "sonuc",
    "rapor",
]


POSITIVE_HINT_PATTERNS = [
    r"tesekkur", r"\bguzel\b", r"cok guzel", r"guzeldi", r"guzel bir",
    r"\biyi\b", r"cok iyi", r"iyi bir", r"iyiydi", r"iyidir", r"harika", r"mukemmel", r"basarili",
    r"faydali", r"memnun", r"super", r"begendim", r"elinize saglik",
    r"\bkolay\b", r"kolaydi", r"kolayca", r"pratik", r"muthis", r"fevkalade", r"yararli", r"sorunsuz",
    r"sikinti yok", r"sikinti cekmeden", r"olmazsa olmaz",
]


NEGATIVE_HINT_PATTERNS = [
    r"kotu", r"berbat", r"rezalet", r"sacma", r"\bcop\b", r"ise yaram",
    r"yaramiyor", r"yaramaz", r"gereksiz", r"memnun degil", r"begenmedim",
    r"begenem", r"hic begen", r"igren", r"degmez", r"olmamis", r"halta yaramaz",
    r"kabul etmiyoruz", r"iyi degil", r"guzel degil", r"faydali degil",
    r"hic .* degil", r"zorla", r"malasef", r"maalesef", r"yazik",
]


def normalize_for_match(text: str) -> str:
    text = str(text or "").casefold()
    text = text.translate(str.maketrans("çğıöşüâîû", "cgiosuaiu"))
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def anonymize_text(text: str) -> str:
    text = str(text or "")
    text = re.sub(r"https?://\S+|www\.\S+", "[URL]", text)
    text = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", "[E-POSTA]", text)
    text = re.sub(r"\b(?:\+?90|0)?5\d{9}\b", "[TELEFON]", text)
    text = re.sub(r"\b\d{11}\b", "[KIMLIK_NO]", text)
    text = re.sub(r"\b\d{4}\s?\d{4}\s?\d{4}\s?\d{4}\b", "[KART_NO]", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def rating_sentiment(rating: float) -> str:
    if rating <= 2:
        return "olumsuz"
    if rating == 3:
        return "notr"
    if rating >= 4:
        return "olumlu"
    return "belirsiz"


def text_sentiment_hint(match_text: str) -> str:
    positive = any(re.search(pattern, match_text) for pattern in POSITIVE_HINT_PATTERNS)
    negative = any(re.search(pattern, match_text) for pattern in NEGATIVE_HINT_PATTERNS)
    if positive and negative:
        return "mixed"
    if positive:
        return "positive"
    if negative:
        return "negative"
    return "neutral"


def rating_text_conflict(rating_sentiment_value: str, text_sentiment_value: str) -> int:
    if text_sentiment_value == "mixed":
        return 1
    if rating_sentiment_value == "olumsuz" and text_sentiment_value == "positive":
        return 1
    if rating_sentiment_value == "olumlu" and text_sentiment_value == "negative":
        return 1
    return 0


def language_group(language_detected, match_text: str, word_count: int) -> str:
    language = str(language_detected or "").strip().lower()
    if language == "tr":
        return "turkish"
    if not language:
        return "undetected_short" if word_count < 3 else "undetected"
    if any(term in match_text.split() for term in TURKISH_SIGNAL_TERMS):
        return "probable_turkish"
    return "non_turkish"


def text_quality_label(primary: str, word_count: int, is_duplicate_text_rating: int) -> str:
    if word_count == 0:
        return "emoji_or_no_words"
    if primary == "short_unclear" or word_count <= 2:
        return "very_short"
    if is_duplicate_text_rating:
        return "usable_duplicate_text_rating"
    if primary == "other_general":
        return "usable_uncategorized"
    return "usable_categorized"


def score_categories(match_text: str) -> dict[str, int]:
    scores = {}
    for category in CATEGORY_DEFINITIONS:
        score = sum(1 for pattern in category["patterns"] if re.search(pattern, match_text))
        if score:
            scores[category["key"]] = score
    return scores


def choose_primary(scores: dict[str, int], rating: float) -> str:
    if not scores:
        return "other_general"

    problem_scores = {key: value for key, value in scores.items() if key in PROBLEM_CATEGORIES}
    if rating <= 3 and problem_scores:
        return sorted(
            CATEGORY_DEFINITIONS,
            key=lambda item: (-problem_scores.get(item["key"], 0), item["priority"]),
        )[0]["key"]

    if rating <= 2 and "negative_general" in scores:
        return "negative_general"

    has_problem = bool(problem_scores)
    if rating >= 4 and "positive_experience" in scores and not has_problem and "negative_general" not in scores and "feature_request" not in scores:
        return "positive_experience"

    ranked = sorted(
        CATEGORY_DEFINITIONS,
        key=lambda item: (-scores.get(item["key"], 0), item["priority"]),
    )
    return ranked[0]["key"] if scores.get(ranked[0]["key"], 0) else "other_general"


def categorize_row(row: pd.Series) -> pd.Series:
    text = row.get("text_clean") or row.get("text") or ""
    match_text = normalize_for_match(text)
    scores = score_categories(match_text)
    rating = float(row.get("rating_numeric", row.get("rating", 0)) or 0)
    primary = choose_primary(scores, rating)
    word_count = len(match_text.split()) if match_text else 0
    if primary == "other_general" and word_count <= 2:
        primary = "short_unclear"
    is_duplicate_text_rating = int(row.get("is_duplicate_text_rating", 0) or 0)
    lang_group = language_group(row.get("language_detected", ""), match_text, word_count)
    text_quality = text_quality_label(primary, word_count, is_duplicate_text_rating)
    rating_sentiment_value = rating_sentiment(rating)
    text_sentiment_value = text_sentiment_hint(match_text)
    is_text_mining_eligible = int(
        word_count >= 3
        and primary != "short_unclear"
        and not is_duplicate_text_rating
        and lang_group in {"turkish", "probable_turkish", "undetected"}
    )
    all_keys = [cat["key"] for cat in CATEGORY_DEFINITIONS if cat["key"] in scores]
    if not all_keys:
        all_keys = [primary]

    labels = {cat["key"]: cat["label_tr"] for cat in CATEGORY_DEFINITIONS}
    labels["other_general"] = "Diğer / belirsiz"

    return pd.Series(
        {
            "review_text_anonymized": anonymize_text(text),
            "text_normalized": match_text,
            "language_group": lang_group,
            "text_quality": text_quality,
            "is_text_mining_eligible": is_text_mining_eligible,
            "text_sentiment_hint": text_sentiment_value,
            "rating_text_sentiment_conflict": rating_text_conflict(rating_sentiment_value, text_sentiment_value),
            "category_primary": primary,
            "category_primary_tr": labels[primary],
            "category_all": ";".join(all_keys),
            "category_all_tr": ";".join(labels[key] for key in all_keys),
            "category_count": len(all_keys),
            "is_problem_report": int(any(key in PROBLEM_CATEGORIES for key in all_keys)),
            "sentiment_by_rating": rating_sentiment_value,
            "review_char_count": len(str(text)),
            "review_word_count": word_count,
        }
    )


def write_category_definitions(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["category_key", "category_tr", "description", "priority"])
        writer.writeheader()
        for category in CATEGORY_DEFINITIONS:
            writer.writerow(
                {
                    "category_key": category["key"],
                    "category_tr": category["label_tr"],
                    "description": category["description"],
                    "priority": category["priority"],
                }
            )
        writer.writerow(
            {
                "category_key": "other_general",
                "category_tr": "Diğer / belirsiz",
                "description": "Kural tabanlı kategori sözlüğüyle eşleşmeyen veya çok genel yorum.",
                "priority": 999,
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a clean per-review categorized analysis dataset.")
    parser.add_argument("--input", type=Path, default=Path("data/processed/reviews_clean.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/reviews_analysis_dataset.csv"))
    parser.add_argument("--summary-out", type=Path, default=Path("data/processed/category_summary.csv"))
    parser.add_argument("--definitions-out", type=Path, default=Path("data/processed/category_definitions.csv"))
    args = parser.parse_args()

    df = pd.read_csv(args.input, low_memory=False)
    df["rating_numeric"] = pd.to_numeric(df["rating_numeric"], errors="coerce")
    df["review_date_parsed"] = pd.to_datetime(df["review_date"], errors="coerce", utc=True)
    df["review_year"] = df["review_date_parsed"].dt.year
    df["review_month"] = df["review_date_parsed"].dt.tz_convert(None).dt.to_period("M").astype(str)

    category_df = df.apply(categorize_row, axis=1)
    out = pd.concat([df, category_df], axis=1)

    category_keys = [category["key"] for category in CATEGORY_DEFINITIONS] + ["other_general"]
    for key in category_keys:
        out[f"cat_{key}"] = out["category_all"].str.split(";").map(lambda values, key=key: int(key in values))

    keep_columns = [
        "source_row_number",
        "app_key",
        "app_name",
        "store",
        "store_app_id",
        "review_id",
        "review_date",
        "review_year",
        "review_month",
        "rating_numeric",
        "rating_group",
        "sentiment_by_rating",
        "title",
        "review_text_anonymized",
        "text_clean",
        "text_normalized",
        "language_detected",
        "language_group",
        "thumbs_up",
        "app_version",
        "_source_file",
        "is_duplicate_review_id",
        "duplicate_text_rating_count",
        "is_duplicate_text_rating",
        "text_quality",
        "is_text_mining_eligible",
        "text_sentiment_hint",
        "rating_text_sentiment_conflict",
        "category_primary",
        "category_primary_tr",
        "category_all",
        "category_all_tr",
        "category_count",
        "is_problem_report",
        "review_char_count",
        "review_word_count",
    ] + [f"cat_{key}" for key in category_keys]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out[keep_columns].to_csv(args.out, index=False, encoding="utf-8-sig")

    summary = (
        out.groupby(["app_name", "store", "category_primary", "category_primary_tr", "sentiment_by_rating"], dropna=False)
        .agg(review_count=("review_id", "count"), mean_rating=("rating_numeric", "mean"))
        .reset_index()
        .sort_values(["app_name", "store", "review_count"], ascending=[True, True, False])
    )
    summary.to_csv(args.summary_out, index=False, encoding="utf-8-sig")
    write_category_definitions(args.definitions_out)
    print(f"Wrote categorized dataset to {args.out}")
    print(f"Wrote category summary to {args.summary_out}")
    print(f"Wrote category definitions to {args.definitions_out}")


if __name__ == "__main__":
    main()
