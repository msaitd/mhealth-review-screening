"""Ek sayımlar. Yorum gövdesi, kimliği veya kanıt parçaları çıktı dosyasına yazılmaz."""
import argparse
from collections import Counter
import csv
from pathlib import Path


def summarize(rows):
    results = {key: Counter() for key in ('tumu', 'f07_haric', 'turkce_disi_haric', 'mhrs_randevu')}
    for row in rows:
        rating = int(row['puan'])
        if rating not in range(1, 6):
            raise ValueError('Yıldız puanı 1 ile 5 arasında olmalıdır.')
        intents = set(row['kodlayıcı_b_niyet_kodları'].split(';'))
        problem = bool(intents & {'N1.1', 'N1.2', 'N1.3', 'N1.4'})
        lang = row['dil_grubu'] != 'Türkçe dışı'
        unflagged = 'F07:' not in row['filtre_ölçütleri']
        for key, keep in [('tumu', True), ('f07_haric', unflagged), ('turkce_disi_haric', lang)]:
            if keep:
                results[key].update(n=1, N1=int(problem), dis=int(problem and rating > 2))
        if row['uygulama_adı'] != 'MHRS Mobil / CDAS':
            continue
        topics = set(row['kodlayıcı_b_içerik_kodları'].split(';'))
        if not topics & {'T4.1', 'T4.2'}:
            continue
        tech = any(k.startswith(('T1.', 'T2.')) for k in topics)
        capacity = 'T8.2' in topics
        group = ('ikisi_de_yok', 'yalniz_kapasite', 'yalniz_teknik', 'ikisi')[2 * tech + capacity]
        results['mhrs_randevu'].update(['n',group])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if args.input.resolve() == args.out.resolve():
        parser.error('Girdi ve çıktı farklı olmalıdır.')
    with args.input.open(encoding='utf-8-sig', newline='') as stream:
        metrics = summarize(csv.DictReader(stream, strict=True))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['grup', 'olcu', 'sayi'])
        for group, values in metrics.items():
            for key, value in sorted(values.items()):
                writer.writerow([group, key, value])


if __name__ == '__main__':
    main()
