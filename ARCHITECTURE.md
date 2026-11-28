# ARCHITECTURE.md — CMP4509 Term Project

Makale: Zhang et al., *Understanding Deep Learning Requires Rethinking Generalization* (arXiv:1611.03530, ICLR 2017). Sign-up listesinde #6.

Bu dosyadaki kararlar kilitlidir. Sapmak gerekirse önce grupta konuşulur, sonra buraya yazılır.

## 1. Makalenin iddiası (tek paragraf)

Standart ağlar (CNN, MLP) CIFAR-10'da **rastgele etiketleri bile train'de neredeyse %100 ezberleyebilir**. Demek ki "ağ genelleme yaptığı için iyi" açıklaması tek başına yetmez: kapasite her şeyi ezberlemeye yetiyor, genelleme başka bir şeyden geliyor. Ayrıca weight decay, dropout, data augmentation gibi açık regularizer'lar ne gerekli ne de yeterli.

## 2. Neyi yeniden üretiyoruz

| Kod | Deney | Makaledeki yeri | Ne gösteriyor |
|---|---|---|---|
| E1 | Randomization testleri: gerçek etiket, rastgele etiket, karıştırılmış piksel, rastgele piksel, Gauss gürültüsü | Fig 1a, 1b | Hepsi train'de fit edilir; rastgele olanlar sadece daha geç yakınsar |
| E2 | Etiket bozulma oranı süpürmesi (0, 0.2, 0.4, 0.6, 0.8, 1.0) | Fig 1c | Bozulma arttıkça test hatası düzgünce artar |
| E3 | Açık regularizer'lar açık/kapalı | Tablo 1 | Regularizer olmadan da genelleme olabilir; regularizer ile de rastgele etiket ezberlenebilir |
| E4 | Theorem 1'in yapıcı ispatı (kapılı uzantı, bkz. §7) | Bölüm 4 | 2n+d parametreli ağ, n örneğe her etiketi fit eder |

Hedef "makaledeki sayıları tutturmak" değil. İddianın bizim ölçeğimizde tutup tutmadığını, tutmuyorsa nedenini raporlamak. Her ölçek küçültmesi raporda belirtilir.

## 3. Kilitlenen teknik kararlar

- **Dil/çatı:** PyTorch.
- **Veri:** CIFAR-10. Tamamı GPU/cihaz belleğine yüklenir, DataLoader kullanılmaz.
- **Modeller:** (a) küçük, BatchNorm'lu CNN (Inception/ResNet benzeri, tam Inception değil), (b) 1 gizli katmanlı MLP (512 birim).
- **Seed:** her konfigürasyon en az 3 seed. Raporda mean ± std.
- **Cihaz:** kodda tek yerde seçilir: `cuda` → `mps` → `cpu`. Başka yerde cihaz adı yazılmaz.
- **Geliştirme:** lokal. **Teslim edilen notebook'lar** Colab veya Kaggle'da baştan sona çalışmak zorunda (duyuru şartı). Final koşuları orada doğrulanır.
- **Checkpoint:** düzenli aralıkla kaydedilir, koşu kaldığı yerden devam edebilir.
- **Raporlama:** her koşunun sonuçları (epoch bazlı train/test loss ve accuracy) bir CSV/JSON'a yazılır. Şekiller bu dosyalardan üretilir, elle sayı girilmez.
- **Config:** her deneyin parametreleri (model, optimizer, lr, epoch, bozulma oranı, seed) tek bir config nesnesinden gelir. Aynı parametre iki yerde tanımlanmaz.

## 4. ML tuzakları (otomatik kontrol edilecekler)

1. **Bozulma sadece train'e uygulanır.** Test seti her zaman temiz kalır.
2. **Bozulma seed'e bağlı ve sabittir.** Aynı seed iki kez çalışırsa aynı permütasyon çıkar. Etiket bozulması epoch başına yeniden üretilmez, bir kez yapılır.
3. **Train accuracy, bozulmuş etiketlere göre ve augmentation'sız ölçülür.** Aksi halde ezberi yanlış ölçeriz.
4. **E1, E2 ve E4'te augmentation, dropout, weight decay kapalı.** Sadece E3'te bunlar sistematik açılır/kapanır.
5. **Yakınsama süresi karşılaştırması için lr ve schedule tüm koşullarda aynı.** Aksi halde "rastgele etiket daha yavaş" bulgusu schedule'dan gelir.
6. **Class imbalance:** CIFAR-10 dengeli, ama rastgele etiket üretiminin de sınıfları dengeli dağıttığını bir assert ile doğrularız.
7. **Validation ayrımı:** hiperparametre ayarı yaparsak test setinde yapmayız. Train'den ayrılmış validation kullanılır. Makale zaten test setini sadece raporlamak için kullanıyor.

## 5. Dizin yapısı (repodaki güncel hali)

```
rethinking-generalization-dl/
  ARCHITECTURE.md      bu dosya
  README.md            nasıl çalıştırılır + analiz notları
  requirements.txt     torch dışındaki bağımlılıklar
  src/
    utils.py           cihaz seçimi, seed, JSON okuma/yazma
    data.py            CIFAR yükleme + bozucular (etiket, piksel, gürültü)
    models.py          SmallCNN ve MLP
    train.py           tek bir koşu: config alır, JSON yazar (+ CLI)
    run_experiments.py E1 + E2'yi topluca koşar
    evaluate.py        seed'ler üzerinden mean ± sample std; --e3 ile E3 tablosu
    plot.py            öğrenme eğrisi ve bozulma süpürmesi PDF'leri
    constructive.py    E4: Theorem 1 yapıcı çözümü
    diagnose_dying_relu.py  α=1.0 hatasının teşhis koşuları
  tests/               data, models, pipeline, constructive ve e3 testleri
  results/             E1/E2: 27 koşu (9 koşul × 3 seed, cnn_*.json)
                       E3: 18 koşu (6 satır × 3 seed, e3_*.json)
    diagnostics/       teşhis koşularının JSON çıktısı (seed 42)
  figures/             5 PDF: 3 E1/E2 şekli ve 2 E3 şekli (e3_*.pdf, `python -m src.plot --e3`)
  notebooks/           boş (yalnızca .gitkeep)
  report/              main.tex, references.bib, e3_table.tex (evaluate.py üretir)
```

Plan: notebook'lar mantık içermez, sadece `src/` fonksiyonlarını çağırır ve şekil çizer. Böylece lokalde ve Colab/Kaggle'da aynı kod çalışır. Notebook'lar henüz yazılmadı.

### 5.1 Model boyutları

| Model | Parametre | Durum |
|---|---|---|
| SmallCNN: 4 conv + BatchNorm bloğu, `Linear(16384→256)` → `BatchNorm1d(256)` → ReLU → `Linear(256→10)` | 5.159.242 | Güncel varsayılan; E3 koşuları |
| SmallCNN, başlıkta BatchNorm yok (`head_bn=False`, `--no-head-bn`) | 5.158.730 | Kayıtlı E1/E2 koşuları (`cnn_*.json`) ve teşhis koşuları |
| MLP: 1 gizli katman, 512 birim | 1.578.506 | Kodda var, kayıtlı sonuç yok |

SmallCNN, makalenin CIFAR-10'da kullandığı small Inception'dan (1.649.402) yaklaşık 3,1 kat **büyüktür**.

### 5.2 Uygulama durumu

| Kod | Durum | Bilinen eksikler |
|---|---|---|
| E1 | Uygulandı, koşuldu (40 epoch) | α=1.0'da eğitim başarısız (%10). Piksel/gürültü koşuları da α=1.0 ile yapıldı; üç girdi bozucunun tanımı makaleden farklı |
| E2 | Uygulandı, koşuldu (40 epoch) | α=0.6 ve 0.8 yakınsamadı; α=1.0 koşuları E1'deki başarısız koşularla aynı |
| E3 | Uygulandı, koşuldu (40 epoch, 18 koşu; bkz. §5.3) | Rastgele etiket + augmentation (makale Tablo 4) matriste yok |
| E4 | Uygulandı | 10 çıkışlı: `d + 11n` parametre (n=1000 için 14.072). Kod ve testler hâlâ `2n + d` (5.072) raporluyor |
| Colab/Kaggle notebook'ları | **Bekliyor** | `notebooks/` boş |

α=1.0 hatasının nedeni (yalnızca seed 42'de ölçüldü): sınıflandırıcı başlığındaki 256 ReLU biriminin tamamı ilk epoch'un sonunda ölü, loss ln 10 ≈ 2,3026'da kalıyor. Aynı seed ile teşhis koşularında başlığa `BatchNorm1d(256)` eklemek veya `lr=0.001` kullanmak ezberlemeyi sağladı. Koşular `python -m src.diagnose_dying_relu` ile tekrarlanabilir.

Başlıktaki `BatchNorm1d(256)` düzeltmesi artık `models.py` içinde varsayılan. Kayıtlı E1/E2 sonuçları bu düzeltmeden **önce** üretildi ve yeniden koşulmadı; yalnızca α=0.0 ve α=1.0 temelleri yeni modelle E3 satır 1 ve 5 olarak tekrar koşuldu. Bu yüzden E3 sayıları E2 süpürmesiyle doğrudan karşılaştırılamaz (E2'nin α=0.2–0.8 koşuları yeni modelle bekliyor).

### 5.3 E3 protokolü

Tek komut: `python -m src.train --mode e3` (var olan sonuç dosyalarını atlar; `--rows`, `--overwrite`). Tablo: `python -m src.evaluate --e3 --latex report/e3_table.tex`.

| Satır | Etiket | Crop | Weight decay |
|---|---|---|---|
| 1 | temiz (α=0.0) | kapalı | 0 |
| 2 | temiz | açık | 0 |
| 3 | temiz | kapalı | 5e-4 |
| 4 | temiz | açık | 5e-4 |
| 5 | rastgele (α=1.0) | kapalı | 0 |
| 6 | rastgele | kapalı | 5e-4 |

- Matris `train.py` içindeki `E3_ROWS`, `E3_WEIGHT_DECAY`, `E3_EPOCHS`, `E3_SEEDS` sabitlerinde tanımlı; `evaluate.py` aynı tanımı kullanır.
- Tüm satırlarda aynı: SmallCNN (başlıkta BatchNorm), SGD momentum 0.9, sabit lr 0.01, batch 128, 40 epoch, seed 42/123/456. `evaluate.py` bu ayarlar farklıysa veya bir seed eksikse hata verir.
- Augmentation: yalnızca random crop; 4 piksel reflect padding, her görüntü için ayrı 32×32 kesit, cihaz üzerinde batch halinde (`data.random_crop`). Yatay çevirme yok. Crop RNG'si ayrı olduğundan mini-batch sırası augmentation'dan etkilenmez.
- Weight decay 5e-4 sabit, test setinde ayarlanmadı. Optimizer'daki **tüm** parametrelere uygulanır (bias ve BatchNorm dahil).
- Dropout yok: makale CIFAR-10 deneylerinde dropout kullanmıyor (yalnızca ImageNet'te Inception V3).
- Metrikler her epoch sonunda eval modunda: train loss/acc augmentation'sız görüntülerde ve bozulmuş etiketlere göre; test loss/acc temiz test setinde. Raporlanan değer son epoch'tur, test setine göre epoch seçilmez. Mini-batch ortalamaları `running_train_*` alanlarında.
- Tabloda ayrıca her koşunun son 10 epoch test accuracy ortalaması var (`test_acc_last10`). Bu sütun sonuçlar görüldükten sonra eklendi; ana değer son epoch'tur.
- Gözlem: weight decay açıkken (satır 3, 4) sabit lr altında eğitim dalgalı; satır 3'te bir seed son epoch'ta %75,5, diğer ikisi %83,0 ve %82,7. Neden araştırılmadı.
- Dead-ReLU oranı: 256 başlık ReLU biriminden, eğitim setindeki **hiçbir** görüntüde pozitif çıkmayanların oranı. Teşhis koşularındaki tanımdan (512 probe görüntüsü) farklıdır.

## 6. İş bölümü

Sahiplik ayrı, anlama ortak: sunumda bireysel soru geliyor, üç kişi de **tüm projeyi ve türetimleri** açıklayabilmeli.

| Kişi | Sahip olduğu | Neden böyle |
|---|---|---|
| **A** | `data.py`, `models.py`, `train.py` (ortak kütüphane) + E1 | Diğer herkes buna bağımlı. Önce bu çıkmalı. |
| **B** | E2 (bozulma süpürmesi) + test/train gap analizi | A'nın kütüphanesi üstüne kurulur, kendi başına bir deney. |
| **C** | E3 (regularizer tablosu) + Theorem 1 türetimi + E4 (kapılı) + LaTeX rapor iskeleti | Teori ve yazım işi tek elde toplanır, ama herkes okur. |

Kurallar:
- A kütüphanenin arayüzünü (config alanları, CSV formatı) ilk iş olarak yazıp B ve C'ye verir. Sonradan değiştirilirse herkese haber verilir.
- Herkes kendi deneyinin sonuçlarını diğer ikisine anlatır. Slayt öncesi karşılıklı "bana türet" turu yapılır.
- Rapor bölümleri paylaşılır, ama LaTeX'i tek kişi birleştirir (çakışma olmasın diye).

## 7. Kapılı uzantı: Theorem 1 yapıcı ispatı (E4)

Çekirdek deneyler (E1–E3) 3 seed ile bitmeden başlanmaz. Çekirdek gecikirse düşürülür.

Yapı: rastgele `a ∈ R^d`, `z_i = a·x_i` sıralı; `b_1 < z_1 < b_2 < z_2 < … < b_n < z_n` olacak şekilde bias'lar; `A_ij = max(z_i − b_j, 0)` alt üçgenseldir ve tersinirdir; `A w = y` çözülür. Ağ `c(x) = Σ_j w_j · max(a·x − b_j, 0)`, parametre sayısı `2n + d`.

Kontroller:
- `z_i` hepsi farklı olmalı (assert). Aynı girdi iki farklı etikete sahipse kurulum imkânsız.
- `A` kötü koşullanabilir: float64 kullan, kalan hatayı (residual) raporla.
- Çözülen ağın test doğruluğunu da ölç. Beklenti: rastgele düzeyde. Bu "kapasite ≠ genelleme" noktasını gösterir.
- İsteğe bağlı: aynı boyutlu ağı SGD ile eğit, ağırlık normlarını karşılaştır (makalenin Bölüm 5'ine bağlanır).

### 7.1 Kilitli kararlardan sapmalar (2026-11-26 itibarıyla kod)

§3, §4, §7 ve §10'daki kararlar olduğu gibi bırakıldı. Aşağıdakiler kodun bunlardan ayrıldığı noktalardır. Bu sapmaların grupta konuşulup onaylandığına dair repoda kayıt yok; **grup onayı bekliyor**.

| Karar | Koddaki durum |
|---|---|
| §3 Model: Inception/ResNet benzeri küçük CNN | Inception modülü veya residual bağlantı içermeyen düz CNN; makalenin small Inception'ından büyük |
| §3 Model: MLP | Kodda var, koşulmadı |
| §3 Cihaz tek yerde seçilir | `constructive.py` kendi `--device` seçeneğini (`auto`/`cuda`/`cpu`) sunuyor |
| §3 Notebook'lar Colab/Kaggle'da çalışır | Notebook yok |
| §3 Düzenli checkpoint, kaldığı yerden devam | Yalnızca isteğe bağlı son ağırlık kaydı (varsayılan kapalı, CLI seçeneği yok); resume yok |
| §3 Şekiller sonuç dosyalarından üretilir, elle sayı girilmez | Commit'lenmiş şekilleri üreten kod repoda yok (`plot.py` bu halleriyle üretmiyor); rapor tabloları elle yazılmış |
| §3 Her parametre tek yerde tanımlanır | Varsayılanlar `train.py` (iki yerde) ve `run_experiments.py` içinde tekrar ediyor; ikisi E1 girdi modlarında farklı α kullanıyor (1.0 ve 0.0). E3 matrisi tek yerde |
| §4.3 Train accuracy augmentation'sız ölçülür | Güncel kod uyuyor (E3). Kayıtlı E1/E2 dosyalarındaki `train_acc` ise epoch içi mini-batch ortalaması |
| §7 `z_i` farklılığı assert edilir | Assert yok; kod sıralı kopyada eşit değerleri kaydırıyor ama `A` orijinal `z` ile kuruluyor |
| §7 Parametre sayısı `2n + d` | 10 çıkışlı uygulama `d + 11n` |
| §7, §10.1 E4 her zaman CPU + float64 | float64 korunuyor, ancak GPU destekleniyor; raporlanan koşular CUDA'da |
| §7 Çekirdek (E1–E3) bitmeden E4'e başlanmaz | E4, E3'ten önce uygulandı |
| §7 İsteğe bağlı SGD ağırlık normu karşılaştırması | Yapılmadı (isteğe bağlıydı) |

## 8. Teslim kontrol listesi

Aşağıdakilerden biri eksikse proje **0 puan**:
- [ ] Kendi public GitHub repomuz var ve reproduction kodunu içeriyor.
- [ ] Rapor **kurs LaTeX şablonuyla** yazıldı.
- [ ] Rapor **PDF** olarak teslim edildi.

Ayrıca:
- [ ] Repo linki raporda var.
- [ ] README çalıştırma talimatını içeriyor.
- [ ] Notebook'lar Colab/Kaggle'da baştan sona çalıştı ve rapordaki sayı/şekilleri üretti.
- [ ] Her ölçek küçültmesi raporda belirtildi.
- [ ] Her konfigürasyon çoklu seed ile, mean ± std olarak raporlandı.
- [ ] Sunum: 8–10 slayt, makale özeti çok kısa, ağırlık reproduction sonuçlarında. Okuma yok.

## 9. Açık kalan şeyler

- Rapor uzunluğu ve puan dağılımı hoca tarafından henüz açıklanmadı. Açıklanınca bu dosya güncellenir.
- Kurs LaTeX şablonu (`CMP4509_report_template.zip`) Teams'ten indirilip `report/` altına konacak.

## 10. Platform uyumluluğu (Mac / Windows / Colab / Kaggle)

Ekipte farklı işletim sistemleri olabilir; Colab/Kaggle Linux'tur. Kurallar:

1. **float64 MPS'te yok.** E4 (`constructive.py`) cihazdan bağımsız her zaman `device="cpu"`, `dtype=torch.float64` ile koşar.
2. **Yollar:** `pathlib.Path` kullan, string birleştirme yok. Dosya açarken `encoding="utf-8"`.
3. **Torch kurulumu platforma özgüdür.** `requirements.txt`'e torch yazılmaz. README, pytorch.org'dan kendi platformunun komutunu almayı söyler. Windows'ta NVIDIA GPU varsa CUDA'lı wheel kurulmalı, yoksa sessizce CPU'ya düşer. `requirements.txt` sadece platformdan bağımsız paketleri (numpy, pandas, matplotlib vb.) sabitler.
4. **Sonuçlar cihazlar arasında bire bir aynı çıkmaz** (MPS/CUDA/CPU farklı kernel). Bir konfigürasyonun tüm seed'leri aynı cihazda koşulur. Raporda hangi sonucun hangi platformda üretildiği yazılır.
5. **MPS eksik operasyonlar:** README'de `PYTORCH_ENABLE_MPS_FALLBACK=1` belirtilir.
6. **Satır sonları:** repo kökünde `.gitattributes` (`* text=auto`).
7. **Smoke test:** README'de tek komutla 1 epoch + küçük alt küme koşusu bulunur (ör. `python -m src.train --config smoke`). Kütüphane ilk çıktığında B ve C bunu **kendi makinesinde** çalıştırır; uyumsuzluk ilk gün yakalanır.
