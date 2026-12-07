## Amaç
Hazır ACNE04 üzerinde dört sınıflı şiddet sınıflandırması ve tek sınıflı lezyon tespiti.

## Veri ve bölünme
ACNE04, 1.457 yüz fotoğrafı ve 18.983 lezyon kutusu içerir. Kaynak Wu ve arkadaşları, ICCV 2019.
Şiddet Hayashi aralığıdır: 0 hafif (1–5), 1 orta (6–20), 2 şiddetli (21–50), 3 çok şiddetli (51 ve üzeri).
Sınıf sayıları: 513, 633, 182, 129.
Ölçüm makalenin fold 0 ayrımıdır: 1.165 eğitim tarafı, 292 test. Doğrulama yalnız 1.165’in içinden, tohum 42 ve katmanlı %15 ile ayrılmıştır.

| Küme | Hafif (0) | Orta (1) | Şiddetli (2) | Çok şiddetli (3) | Toplam |
|---|---|---|---|---|---|
| Eğitim | 348 | 430 | 124 | 88 | 990 |
| Doğrulama | 62 | 76 | 22 | 15 | 175 |
| Test | 103 | 127 | 36 | 26 | 292 |

Kaynak: data/split_ozet.csv. Test dökümü makaledeki fold 0 testiyle aynıdır.
Çok şiddetli sınıf testte yalnız 26 görüntüdür; bu sınıfın recall değeri tek bir görüntüyle yaklaşık 4 puan oynar ve oynak okunmalıdır.

## Deney düzeni
Çalışma üç aşamadan oluşur. Bütün koşular ImageNet ağırlığıyla başlar ve configs/ortak.yaml'daki ortak ayarları kullanır: AdamW, öğrenme oranı 1e-4, ağırlık azaltma 0,01, batch 16, en fazla 30 epoch, doğrulama macro-F1’i 5 epoch iyileşmezse durma, tohum 42, çapraz entropi.

1. **Aşama 1 (ana deney, docs/protokol.md):** ResNet50 ve EfficientNet-B0; 224 piksel, hafif artırma (yatay çevirme, en fazla 10° döndürme). Kazanan, doğrulama macro-F1’i ile seçilir. Kazananın artırmasız ikinci koşusu, artırmanın etkisini ölçer.
2. **Aşama 2 (ek deney, docs/protokol_asama2.md):** dört mimari (ResNet50, EfficientNet-B0, ConvNeXt-Tiny, DenseNet121); 384 piksel, güçlü artırma ve sınıf dengeli örnekleme birlikte uygulanır, ayrıca TTA (yatay çevirme ortalaması) ölçülür.
3. **Ablasyon (ek deney, docs/protokol_ablasyon.md):** Aşama 2’deki üç değişiklik, her modelde temel ayara tek tek eklenir.

Aşama 2 ve ablasyon, Aşama 1 test skorları görüldükten sonra tasarlanmıştır. Bu yüzden ayrı raporlanır ve Aşama 1’in sonucunun yerine geçmez. Her aşamada seçim yalnız doğrulama kümesiyle yapılır; test her yapılandırma için bir kez ölçülür.

Ölçüt macro-F1’dir. Doğruluk tek başına karar ölçütü değildir, çünkü orta sınıf (633 görüntü) doğruluğu yukarı çeker.

**Belirsizlik.** Test skorları için 292 görüntü yerine koyarak 2.000 kez yeniden örneklenmiş, %95 bootstrap aralığı hesaplanmıştır (src/istatistik.py). Tek bir modelin test macro-F1 aralığı yaklaşık ±0,06 genişliğindedir. Bu nedenle 0,03’ten küçük farklar gürültü kabul edilir.

## Sınıflandırma sonuçları

| Model (Aşama 1) | Doğrulama macro-F1 | Test macro-F1 [%95 aralık] | Doğruluk | Recall 0 / 1 / 2 / 3 | En iyi epoch |
|---|---|---|---|---|---|
| **ResNet50 (seçilen)** | **0,789** | **0,731** [0,672 – 0,788] | 0,757 | 0,82 / 0,75 / 0,50 / 0,92 | 4 |
| EfficientNet-B0 | 0,768 | 0,751 | 0,774 | 0,81 / 0,79 / 0,56 / 0,88 | 10 |

Kaynak: results/results.csv, results/*_val.json. Figür: results/sekil_macro_f1.png.

ResNet50 doğrulamada daha iyi olduğu için protokol gereği seçilmiştir (results/kazanan.txt). Testte EfficientNet-B0 0,02 önde görünür, ama bu fark gürültü sınırının altındadır ve seçimi değiştirmez.

En zayıf sınıf **şiddetli (2)** sınıfıdır: ResNet50’de 36 görüntünün yarısı doğru bilinmiştir. Hatalar iki komşu sınıfa dağılır: 10 görüntü orta, 8 görüntü çok şiddetli tahmin edilmiştir.

## Artırma karşılaştırması

Aynı model (ResNet50) ve aynı ayarlarla, tek fark eğitimde artırmanın açık ya da kapalı olmasıdır.

| | Artırmalı | Artırmasız | Fark |
|---|---|---|---|
| Test macro-F1 [%95 aralık] | 0,731 [0,672 – 0,788] | 0,647 [0,587 – 0,710] | **+0,084** |
| Doğruluk | 0,757 | 0,661 | +0,096 |
| Recall, hafif (0) | 0,816 | 0,505 | **+0,311** |
| Recall, orta (1) | 0,748 | 0,811 | −0,063 |
| Recall, şiddetli (2) | 0,500 | 0,417 | +0,083 |
| Recall, çok şiddetli (3) | 0,923 | 0,885 | +0,038 |
| Doğrulama macro-F1 | 0,789 | 0,730 | +0,059 |

Kaynak: results/results.csv (resnet50, kazanan_aug_off). Figür: results/sekil_karisiklik.png.

Artırma, test macro-F1’ini 0,084 artırmıştır. Bu, gürültü eşiğinin (0,03) yaklaşık üç katıdır ve doğrulamada da aynı yöndedir. Etkinin büyük kısmı hafif sınıftan gelir. Artırma olmadan 103 hafif görüntünün 50’si orta tahmin edilmiştir (artırmalı koşuda 18). Yani artırmasız model az lezyonlu yüzleri orta sınıfa itme eğilimindedir. Orta sınıf recall’unun artırmasız koşuda biraz yüksek olması da aynı eğilimin sonucudur.

Not: artırmasız koşu 3. epoch’ta en iyi doğrulama skoruna ulaşıp erken durmuştur. Bu, artırma olmadan modelin hızla aşırı öğrendiğiyle tutarlıdır. Ancak karşılaştırma tek tohumludur.

## Hata örnekleri

ResNet50’nin 292 test görüntüsündeki 71 hatasının **70’i komşu sınıfa kaymadır** (örneğin orta yerine hafif). İki sınıf atlayan tek hata, şiddetli tahmin edilen bir hafif görüntüdür. Hiçbir görüntü hafiften çok şiddetliye ya da tersine kaymamıştır. Kaynak: results/cm_resnet50.png.

Bu örüntü etiketin nasıl tanımlandığıyla uyumludur. Şiddet sınıfı, lezyon sayısının Hayashi aralığına konmasıyla elde edilir. Örneğin 20 lezyonlu bir yüz "orta", 21 lezyonlu bir yüz "şiddetli" sayılır, ama görsel olarak neredeyse aynıdır. Bu nedenle sınır yakınındaki hataların bir kısmı modelden değil, sürekli bir sayının kesikli sınıflara bölünmesinden kaynaklanır.

*Doldurulacak (colab_analiz.ipynb çalıştırıldıktan sonra):*
- Hata oranının sınıra uzaklığa göre dağılımı (results/hata_sinir_resnet50.csv). Sınırda (0–1 lezyon uzaklık) hata oranı belirgin biçimde yüksekse yukarıdaki yorum desteklenir.
- 10 hata örneğinin kısa okuması (results/sekil_hata_ornekleri_resnet50.png). Her görüntü için: ışık ve açı, makyaj veya saç, lezyonların küçüklüğü, sayının sınıra yakınlığı.
- Grad-CAM (results/sekil_gradcam_resnet50.png): modelin doğru tahminlerde lezyonlu bölgelere, hatalarda ise arka plana veya saça bakıp bakmadığı.

## Aşama 2 (ek deney)

| Model | Doğrulama macro-F1 (TTA’lı) | Test macro-F1 | Test macro-F1, TTA’lı [%95 aralık] | Aşama 1 test |
|---|---|---|---|---|
| ResNet50 | 0,797 | 0,703 | 0,744 | 0,731 |
| **EfficientNet-B0 (seçilen)** | **0,833** | 0,681 | **0,677** [0,609 – 0,741] | 0,751 |
| ConvNeXt-Tiny | 0,804 | 0,788 | 0,797 [0,730 – 0,852] | — |
| DenseNet121 | 0,821 | 0,764 | 0,782 | — |

Kaynak: results/asama2_ozet.csv, results/asama2_kazanan.txt. Figür: results/sekil_asama2.png.

**Protokolün seçtiği model testte en düşük skoru almıştır.** EfficientNet-B0 + TTA doğrulamada en yüksek skoru aldığı için seçilmiştir, ama testte dört model içinde sonuncudur. Testte en yüksek skor ConvNeXt-Tiny’dedir. Bu sonuç olduğu gibi raporlanır. Test skoruna bakıp ConvNeXt-Tiny’yi kazanan saymak, test kümesini model seçiminde kullanmak (veri sızıntısı) olur.

Yorum: 175 görüntülük doğrulama kümesi, birbirine yakın modelleri sıralamak için yeterli değildir. Aşama 1’de de doğrulama ResNet50’yi, test ise EfficientNet-B0’ı öne koymuştu. Doğrulamadaki farklar (0,797–0,833) test aralıklarının genişliğinden (≈ ±0,06) küçüktür. Daha güvenilir bir seçim için birden çok fold ya da tohum gerekir (bkz. Sınırlar).

Aşama 2’nin birleşik değişiklikleri Aşama 1’deki iki modeli iyileştirmemiştir: ResNet50 0,731’den 0,703’e, EfficientNet-B0 0,751’den 0,681’e düşmüştür. TTA dört modelin üçünde test skorunu artırmıştır (en çok ResNet50’de, +0,041); EfficientNet-B0’da etkisi yoktur. Nedeni ablasyonda ayrılmıştır.

## Ablasyon (ek deney)

> Not: Bu bölümdeki sayılar ekibin son durum raporundan alınmıştır. results/ablasyon_ozet.csv depoya eklendiğinde karşılaştırılıp doğrulanacaktır. "Hepsi" sütunu Aşama 2 koşusudur ve results/asama2_ozet.csv ile aynıdır.

Her modelde temel ayara (224 piksel, hafif artırma, normal örnekleme) yalnız bir değişiklik eklenmiştir. Ölçüt test macro-F1’i (TTA’sız). Parantez içi: temelden fark.

| Model | Temel | +384 piksel | +Güçlü artırma | +Dengeli örnekleme | Hepsi (Aşama 2) |
|---|---|---|---|---|---|
| ResNet50 | 0,712 | 0,685 (−0,027) | 0,738 (+0,026) | 0,721 (+0,009) | 0,703 (−0,009) |
| EfficientNet-B0 | 0,749 | 0,780 (**+0,031**) | 0,719 (−0,030) | 0,668 (**−0,081**) | 0,681 (**−0,068**) |
| ConvNeXt-Tiny | 0,754 | 0,718 (**−0,036**) | 0,678 (**−0,076**) | 0,758 (+0,004) | 0,788 (**+0,034**) |
| DenseNet121 | 0,736 | 0,735 (−0,001) | 0,745 (+0,009) | 0,752 (+0,016) | 0,764 (+0,028) |

Kalın: farkı 0,03’ü aşanlar. Figür: results/sekil_ablasyon.png.

Okuma kuralı (protokolde önceden yazıldığı gibi): bir değişiklik ancak modellerin çoğunda aynı yönde, 0,03’ü aşan bir etki gösterirse yorumlanır.

- **Hiçbir değişiklik bu ölçütü karşılamamıştır.** Üç değişikliğin de genel bir iyileştirme olduğu söylenemez.
- **Belirgin etkiler modele özgüdür.** En büyük tekil etki, dengeli örneklemenin EfficientNet-B0’ı 0,081 düşürmesidir. EfficientNet-B0’ın Aşama 2’deki düşüşünün (−0,068) büyük olasılıkla ana nedeni budur. ConvNeXt-Tiny ise güçlü artırmadan zarar görmüştür (−0,076).
- **384 piksel** karışık sonuç vermiştir: EfficientNet-B0’da kazanç, ConvNeXt-Tiny’de kayıp, diğer ikisinde nötr.
- **Gürültünün büyüklüğü:** "Temel" koşusu Aşama 1 ile aynı ayarlardadır; tek fark karma hassasiyettir (AMP). Buna rağmen ResNet50’nin test skoru 0,731’den 0,712’ye düşmüştür. Yalnız yeniden koşmak bile skoru yaklaşık 0,02 oynatmaktadır. Bu, 0,03 eşiğinin gerekçesidir.

Bu bölüm bir model seçimi yapmaz; amaç değişikliklerin etkisini ayırmaktır.

## Lezyon tespiti
Tek sınıflı (lezyon) YOLOv8-Nano, 640 piksel girdi ve 50 epoch ile eğitilmiştir. Test kümesinde mAP@0.5 değeri 0,3118’dir (results/yolo_tespit.csv).
Güven eşiği 0,25 üstündeki kutular sayılıp Hayashi aralığına konduğunda, bu sayımdan üretilen şiddet gerçek level ile karşılaştırılmıştır: doğruluk 0,3836, macro-F1 0,1712. Hafif sınıf recall’u 1,0000, orta 0,0709, şiddetli ve çok şiddetli 0,0000’dır; dedektör lezyonları eksik saydığı için tahminler hafif sınıfta toplanmıştır.
292 test görüntüsünün 71’inde eşiğin üstünde hiç kutu çıkmamış, bu görüntüler kural gereği hafif sayılmıştır.

Olası nedenler:
- **Eşik ayarlanmamıştır.** Güven eşiği 0,25’te sabittir. Sayım için en uygun eşik, doğrulama kümesinde seçilebilirdi. 71 görüntüde hiç kutu çıkmaması, eşiğin bu dedektör için yüksek olduğunu düşündürür.
- **Zayıf dedektör.** mAP@0.5 = 0,31 düşüktür. En küçük YOLO modeli (nano) kullanılmıştır. Lezyonlar düşük kontrastlı, sınırları belirsiz ve çoğu zaman bitişiktir; kutu etiketleri de bu yüzden tutarsız olabilir.
- **Çözünürlük ana neden görünmüyor.** Görüntülerin %85’i 3.000 pikselden büyüktür, ama 640 piksele küçültüldüğünde bile lezyon kutularının görüntü başına ortalama genişliği tipik olarak ≈25 pikseldir (data/boxes.jsonl’dan hesaplanmıştır). Yine de bazı görüntülerde bu ortalama 8 piksele kadar iner; oradaki lezyonlar etkilenebilir.

Sayımdan şiddet yaklaşımı bu haliyle doğrudan sınıflandırıcıların (macro-F1 0,68–0,80) çok gerisindedir. İyileştirme yolları: güven eşiğini doğrulama kümesinde seçmek; daha büyük bir YOLO modeli; daha yüksek girdi boyutu (1.024 piksel).

## Sınırlar
- **Tek fold, tek tohum.** Bütün sonuçlar fold 0 test kümesi ve tohum 42 iledir. Tek bir modelin test macro-F1’inin %95 aralığı ≈ ±0,06 genişliğindedir. Modeller arasındaki farkların çoğu bu aralığın içindedir.
- **Küçük doğrulama kümesi.** 175 görüntülük doğrulama kümesi, iki aşamada da test sıralamasıyla uyuşmamıştır.
- **Az örnekli sınıf.** Çok şiddetli sınıfta 26 test görüntüsü vardır.
- **Etiket tanımı.** Şiddet, lezyon sayısının sınırlarla kesilmesinden gelir; sınıra yakın görüntüler doğası gereği belirsizdir.
- **Sonradan tasarlanan deneyler.** Aşama 2 ve ablasyon, Aşama 1 test skorları görüldükten sonra tasarlanmıştır.
- Bu çalışma klinik bir karar aracı değildir.

## İlgili çalışmalar
Wu ve arkadaşları (ICCV 2019), ACNE04 üzerinde tek etiketli öğrenmede 5-fold ortalama %78,42 doğruluk bildirmiştir. Bu çalışmanın ölçümü fold 0 üzerindedir.
Aşama 1’de seçilen ResNet50’nin fold 0 doğruluğu %75,7’dir. Tek fold ile 5-fold ortalaması doğrudan karşılaştırılamaz; bu nedenle "makaleden iyi" ya da "kötü" sonucu çıkarılmaz.

## Gelecek çalışma
- **5-fold çapraz doğrulama ve birden çok tohum:** makaleyle karşılaştırılabilir sonuç ve daha güvenilir model seçimi.
- **Sıralı sınıflandırma ya da lezyon sayısı regresyonu:** sınıflar sıralı olduğu ve hataların neredeyse tamamı komşu sınıfa kaydığı için, sınıflandırma yerine sıralı kayıp veya sayı tahmini doğal bir sonraki adımdır.
- **Dış veri (Aşama 3, planlandı):** protokol, etiket eşleme şablonu ve ACNE04 testiyle sızıntı kontrolü hazırlanmıştır. Lisans belirsizliği ve eşleme sorunları çözülmeden eğitim yapılmamıştır.
