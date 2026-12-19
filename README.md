# mHealth review screening

Python tools for analysing star ratings and problem reports in mobile health app reviews. The analysis treats each review as one observation. It separates negative sentiment from a report of a technical, workflow, data or service problem.

## Quick check without study data

Run the tests from the repository root with Python 3.10 or later. These examples use synthetic codes only.

~~~shell
python -B -m unittest discover -s kod -p "test_*.py" -v
~~~

## Verify the study supplement

Extract the supplementary archive to a separate directory named *ek* so that *ek/SHA256.txt* exists. The first command checks the file manifest, reconciles aggregate counts, recomputes defined Wilson intervals and compares coding and screening scenarios. It requires only the Python standard library. The next two commands recreate 12 figures in a new directory. The pinned analysis environment used Python 3.14.11.

~~~shell
python kod/toplu_kontrol.py ek
python -m pip install -r requirements.txt
python kod/nihai_sekilleri_uret.py ek sonuclar/sekiller
~~~

The supplement is distributed separately. It contains aggregate counts and a codebook. Raw review text, quotations, source identifiers, dates at the individual level and model sessions are excluded. No network access is needed for the checks or figures after installing dependencies.

## Interpretation

For a threshold k, divide the number of problem-coded reviews with ratings above k by the total number of problem-coded reviews. A review with any N1.1–N1.4 intent counts once. A different denominator applies to the share of all reviews that would need to be screened. The comparison between two automated methods measures agreement. It cannot establish coding accuracy or the number of confirmed software failures.

## Reanalysis with restricted inputs

The four commands below require the original, row-level coded table and a list of reviews selected for reassessment. Keep these files outside version control. The first three commands accept ANALIZ_VERI for the coded CSV path and ANALIZ_CIKTI for the output directory. The first also accepts ANALIZ_HIYERARSI for the codebook. The defaults are *yerel/nihai_yorum_veri_seti.csv*, *sonuclar/analiz* and *yontem/kod_kitabi.csv*. The codebook can be copied from the supplement. The file *inceleme_listesi.csv* belongs beside the coded CSV.

~~~shell
python kod/nihai_analizleri_calistir.py
python kod/ek_analiz.py
python kod/puan_tarama.py
python kod/ek_sayim.py yerel/nihai_yorum_veri_seti.csv sonuclar/analiz/t37_ek_sayim.csv
~~~

The scripts reproduce statistics from saved coding decisions. Regenerating the original model sessions is outside this workflow. The output of restricted reanalysis includes small groups and needs a disclosure review before sharing.

### Source-stage scripts

The *kaynak* directory documents collection, cleaning and the multilingual E5 comparison. Its scripts require separate inputs. Collection uses google-play-scraper and tqdm. The prototype classifier needs torch, transformers, a local multilingual-e5-small model, ordered input tables and embeddings. See each script for the required columns and paths. These tools are separate from the aggregate workflow. Running collection today will not reconstruct the historical sample.

## Türkçe kullanım

Yalnız kodları sınamak için ilk komutu çalıştırın. Makalenin ek arşivini *ek* dizinine açtıktan sonra *toplu_kontrol.py* ile tabloları doğrulayabilir, *nihai_sekilleri_uret.py* ile üç ana ve dokuz ek şekli yeniden oluşturabilirsiniz. Kod kitabı, tablo açıklamaları ve veri kısıtları ek materyalde yer alır. A çok dilli E5 yöntemini, B ise son tam metin kodlarını ifade eder. Bireysel yorumlar ve kimlik eşleştirmeleri bu depoda paylaşılmaz.
