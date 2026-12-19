"""Yalnızca yapay örnekler kullanılır. Çalışmadaki yorumlara erişim gerekmez."""
import unittest
from ek_sayim import summarize


def row(stars, intent='N1.1', topics='', lang='Türkçe', flags='', app='MHRS Mobil / CDAS'):
    return {'puan': str(stars), 'kodlayıcı_b_niyet_kodları': intent,
            'kodlayıcı_b_içerik_kodları': topics, 'uygulama_adı': app,
            'filtre_ölçütleri': flags, 'dil_grubu': lang}


class ScreeningTests(unittest.TestCase):
    def test_threshold_and_secondary_intent(self):
        metrics = summarize([row(2), row(3, 'N3.2;N1.4'), row(4, 'N1.1;N1.2'), row(5, 'N3.2')])
        self.assertEqual(dict(metrics['tumu']), {'n':4, 'N1':3, 'dis':2})

    def test_language_scenarios(self):
        m = summarize([row(3, flags='F07: dil'), row(2, lang='Türkçe dışı')])
        self.assertEqual(m['f07_haric']['dis'], 0)
        self.assertEqual(m['turkce_disi_haric']['dis'], 1)

    def test_overlapping_topics(self):
        m = summarize([row(5,topics='T4.2;T2.2;T8.2'),row(1,topics='T4.1;T1.2'),
                       row(3,topics='T4.2;T8.2'),row(4,topics='T4.2'),
                       row(1,topics='T4.2;T2.2', app='Other'),row(1,topics='T2.2')])
        self.assertEqual(dict(m['mhrs_randevu']), {'n':4,'ikisi':1,'yalniz_teknik':1,
                                                 'yalniz_kapasite':1,'ikisi_de_yok':1})

    def test_invalid_rating(self):
        with self.assertRaises(ValueError):
            summarize([row(6)])


if __name__ == '__main__':
    unittest.main()
