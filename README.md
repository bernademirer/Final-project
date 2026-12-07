# ACNE04 ile akne şiddeti sınıflandırması ve lezyon tespiti

Bitirme projesi. ACNE04 yüz fotoğraflarında iki iş:

1. **Şiddet sınıflandırması:** 4 sınıf, Hayashi ölçeği (0 hafif: 1–5 lezyon, 1 orta: 6–20, 2 şiddetli: 21–50, 3 çok şiddetli: 51+).
2. **Lezyon tespiti:** tek sınıflı YOLOv8n. Bulunan kutuların sayısından şiddet de türetilir.

Ana ölçüt **macro-F1**. Sınıflar dengesiz olduğu için doğruluk tek başına kullanılmaz.

## Veri ve bölünme

- Kaynak: ACNE04 (Wu ve ark., ICCV 2019), Hugging Face `Layered-Labs/ACNE04`. 1.457 görüntü, 18.983 lezyon kutusu.
- Test kümesi makalenin **fold 0** test ayrımıdır (292 görüntü). Doğrulama kümesi eğitim tarafından ayrılmıştır (%15, katmanlı, tohum 42).
- Eğitim 990, doğrulama 175, test 292 görüntü. Ayrım `data/splits.csv` dosyasında **kilitlidir**. `veri_isleme.py` bu dosyayı bir kez üretmiştir; yeniden çalıştırmayın.
- Görüntüler depoda yoktur. Her notebook onları Hugging Face'ten `data/images/` altına indirir.

## Klasörler

| Yol | İçerik |
|---|---|
| `configs/ortak.yaml` | Bütün koşularda ortak ayarlar (AdamW, lr 1e-4, batch 16, en fazla 30 epoch, sabır 5, tohum 42) |
| `docs/` | Deney protokolleri ve hoca notu |
| `src/train.py`, `src/evaluate.py` | Eğitim ve test ölçümü. `evaluate.py` görüntü başına tahminleri `results/tahmin_*.csv` dosyasına da yazar |
| `src/kazanan.py` | Aşama 1 kazananını yalnız doğrulama macro-F1 ile seçer |
| `src/yolo_hazirla.py`, `src/sayimdan_siddet.py` | YOLO etiketleri, tespit ölçümü, sayımdan şiddet |
| `src/sekiller.py`, `src/ablasyon_ozet.py` | Rapor figürleri ve ablasyon tablosu |
| `src/istatistik.py` | Bootstrap %95 güven aralığı ve McNemar testi (GPU gerekmez) |
| `src/hata_ornekleri.py` | Hata listesi, hataların Hayashi sınırlarına uzaklığı, örnek figürü |
| `src/gradcam.py` | Grad-CAM ısı haritaları |
| `colab_*.ipynb` | Colab T4 üzerinde koşular (aşağıda) |
| `results/` | Ölçümler (`results.csv`, `asama2_ozet.csv`, `yolo_tespit.csv`), karışıklık matrisleri, figürler |

## Deneyler

| Deney | Protokol | Notebook |
|---|---|---|
| Aşama 1: ResNet50 ve EfficientNet-B0, 224 px, hafif artırma | `docs/protokol.md` | `colab_resnet50.ipynb`, `colab_kisi2.ipynb` |
| Artırma karşılaştırması: kazanan modelde artırmalı ve artırmasız | `docs/protokol.md` | `colab_resnet50.ipynb` |
| YOLOv8n tespit ve sayımdan şiddet | `docs/hoca_notu.md` | `colab_kisi2.ipynb` |
| Aşama 2: 4 model, 384 px, güçlü artırma, dengeli örnekleme, TTA | `docs/protokol_asama2.md` | `colab_asama2.ipynb` |
| Ablasyon: Aşama 2 değişikliklerinin tek tek etkisi | `docs/protokol_ablasyon.md` | `colab_ablasyon.ipynb` |
| Analiz: güven aralıkları, hata örnekleri, Grad-CAM | (yeni deney değil) | `colab_analiz.ipynb` |

Kurallar: model seçimi yalnız doğrulama macro-F1 ile yapılır. Test her yapılandırma için bir kez ölçülür. Aşama 2 ve ablasyon, Aşama 1 test skorları görüldükten sonra tasarlanmış **ek deneylerdir** ve ayrı raporlanır.

## Sonuçlar (test, fold 0, tek tohum)

| Model / koşu | Test macro-F1 | Doğruluk |
|---|---|---|
| ResNet50, Aşama 1 (**protokol kazananı**) | 0,731 | 0,757 |
| EfficientNet-B0, Aşama 1 | 0,751 | 0,774 |
| ResNet50, artırmasız | 0,647 | 0,661 |
| Aşama 2 seçimi: EfficientNet-B0 + TTA (doğrulamada en iyi) | 0,677 | 0,699 |
| Aşama 2, ConvNeXt-Tiny + TTA | 0,797 | 0,832 |
| Aşama 2, DenseNet121 + TTA | 0,782 | 0,808 |
| Aşama 2, ResNet50 + TTA | 0,744 | 0,781 |
| YOLOv8n lezyon sayımından şiddet | 0,171 | 0,384 |

YOLOv8n tespit başarımı: mAP@0.5 = 0,312 (`results/yolo_tespit.csv`).

Okurken dikkat:
- **Belirsizlik büyük.** 292 test görüntüsüyle tek bir modelin macro-F1'inin %95 bootstrap aralığı yaklaşık ±0,06 genişliğindedir (ResNet50: 0,672–0,788). 0,03'ten küçük farklar gürültü sayılır.
- **Doğrulama sıralaması testle uyuşmadı.** Aşama 2'de doğrulamada en iyi model (EfficientNet-B0 + TTA, 0,833) testte en düşük skoru aldı. Test skoruna bakıp model seçmek veri sızıntısı olacağından ConvNeXt-Tiny "kazanan" olarak sunulmaz.
- Makale 5 katlı ortalamada %78,42 doğruluk bildirir. Buradaki ölçüm yalnız fold 0 ve tek tohum üzerindedir; doğrudan karşılaştırılamaz.

Ayrıntı ve yorumlar: `docs/hoca_notu.md`.

## Çalıştırma

Eğitim Colab T4 GPU'da yapılır; yerel makinede `train.py` yalnız `--limit-batches` ile kısa duman testi çalıştırır.

```bash
pip install -r requirements.txt
python src/train.py --model resnet50 --aug on
python src/evaluate.py --model resnet50 --weights results/resnet50_best.pt --split test --write-csv
python src/istatistik.py                         # results/tahmin_*.csv üzerinden
python src/hata_ornekleri.py --tahmin results/tahmin_resnet50.csv
python src/gradcam.py --model resnet50 --weights results/resnet50_best.pt --tahmin results/tahmin_resnet50.csv
python src/sekiller.py
```

Ağırlık dosyaları (`.pt`) `.gitignore` ile depo dışında tutulur. İstisna: `efficientnet_b0_best.pt` ve `yolov8n_best.pt` önceden eklenmiştir.

## Sınırlar

Tek fold ve tek tohum. Çok şiddetli sınıfta yalnız 26 test görüntüsü var; bu sınıfta tek bir görüntü recall'u yaklaşık 4 puan oynatır. Bu çalışma klinik bir karar aracı değildir.
