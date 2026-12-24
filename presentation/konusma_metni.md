# 5 Dakikalık Savunma Konuşma Metni ve Jüri Soru-Cevap Kartı

**Toplam hedef süre:** 4 dk 50 sn – 5 dk 00 sn (7 slayt, 55 saniyelik canlı demo dahil).
**Kurulum (sunumdan 2 dk önce):**
1. Terminalde canlı demoyu başlat: `uv run uvicorn src.demo.server:app --host 127.0.0.1 --port 8000`
2. Tarayıcıda iki sekme aç:
   - Sekme 1: `presentation/fc_nca_5min_sunum.html` (`F` tam ekran, prova için `T` sayaç ve `N` notlar; PDF gerekiyorsa `Ctrl+P` → PDF olarak kaydet).
   - Sekme 2: `http://127.0.0.1:8000` (canlı demo hazır açık dursun; WSTS sekmesini bir kez önceden tıklayıp cache'i ısıtmak 0.2 sn'ye düşürür).

---

## Saniye Saniye Konuşma Metni

### Slayt 1: Kapak (0:00 – 0:25 | 25 sn)
> Merhaba hocalarım. Bugün orman yangını yayılım tahmininde fiziksel yakıt kısıtlarını doğrudan güncelleme kuralının içine gömen **FC-NCA** mimarimi sunacağım. Temel sorumuz şu: Derin sinir ağları yangının kısa vadede nereye gideceğini tahmin edebiliyor; ancak yangının önüne bir şerit kestiğimizde ya da yakıtı %20'ye incelttiğimizde gerçekten fiziksel olarak güvenilir cevap verebiliyor mu?

### Slayt 2: Problem (0:25 – 1:05 | 40 sn)
> Mevcut görüntü-tabanlı modeller, özellikle 2D U-Net, burada iki yerden kırılıyor. Birincisi fiziksel tutarlılık: 266 bin parametreli U-Net ya da kısıtsız bir NCA, yakıtı sıfırın altına indirebiliyor, yanmış alanda yakıtı geri büyütebiliyor ve sıfır yakıtlı bir yangın şeridinden karşıya sızabiliyor. Kayıp fonksiyonuna yumuşak fizik cezası (PINN yaklaşımı) eklemek de bunu çözmüyor; eğitim dağılımı dışında %17.7 yakıt artışı sürüyor. İkincisi ölçeklenme: 64×64'te eğitilen GroupNorm U-Net, hiç görmediği 256×256 haritada 17 puan IoU kaybediyor. Kontrollü deneylerle bu çöküşün mimariden değil, GroupNorm istatistiklerinden kaynaklandığını izole ettik.

### Slayt 3: Özgün Mimari: FC-NCA + 8-fire (1:05 – 1:55 | 50 sn)
> Özgün yaklaşımımız **FC-NCA**, fiziksel kısıtları ceza terimi yerine doğrudan 16 bin parametrelik yerel hücresel otomat güncelleme kuralına gömüyor. Soldaki üç denklem ağırlıklar ne olursa olsun dört özelliği garanti ediyor: yakıt negatife inmez, asla artmaz, yakıt sıfırsa yanma sıfırdır ve 3×3 komşulukta ateş yoksa tutuşma olmaz.
>
> Burada kritik bir tasarım bulgumuz oldu: klasik NCA'nın 4 sabit filtresi en fazla 4 ranka sahip olduğu için 8 yönlü rüzgar ve eğim akışını ayıramayıp kısmi seyreltmede sızdı. Yalnızca ateş kanalına 8 öğrenilebilir 3×3 çekirdek (+1.1k parametre) ekleyerek bu sınırı aştık. Ayrıca iki modüler eklenti tasarladık: uzun sıçramalar için yakıt-kısıtlı **SpottingPyramid** ve yanma sonrası yakıt toparlanması olan rejimler için +131 parametrelik **yara-kapılı hibrit**.

### Slayt 4: 2×2 Çalışma ve Maskeleme İkilemi (1:55 – 2:45 | 50 sn)
> Peki haklı bir soru soralım: U-Net'ten GroupNorm'u kaldırıp dışına ikili ulaşılabilirlik maskesi koysak FC-NCA'ya gerek kalır mı? Bunu test etmek için eğitimde hiç görülmemiş bir **kısmi yakıt seyreltme** testi kurduk: şeritte yakıtı sıfırlamak yerine %50'den %20'ye indirdik.
>
> Ortaya yeni bir **maskeleme ikilemi** çıktı: U-Net'i eğitim-zamanı maskeyle (+TT) eğittiğinizde temiz simülatörde 0.897 ile en yüksek skoru alıyor ama %20 seyreltmede tamamen kırılıp arkaya sızıyor (IoU 0.322). Post-hoc maske (+PH) iki rejimi de kurtarıyor ama harici bir sarmalayıcı ve 16.5 kat daha fazla parametre, 3.9 kat daha fazla FLOPs gerektiriyor. **FC-NCA + 8-fire** ise harici maske olmadan iki rejimi birden 16 bin parametrede çözüyor ve +TT U-Net'i anlamlı biçimde geçiyor (p = 3.05×10^-5).

### Slayt 5: Gerçek Uydu Verileri (2:45 – 3:35 | 50 sn)
> Yalnızca simülatörle kalmayıp iki gerçek uydu veri setinde de test ettik.
>
> **NDWS** (1 km, 1,689 test çipi, 3 seed): Test çiplerinin %45'i bir günde 8 km'den uzağa sıçradığı için saf yerel kural 0.244 PR-AUC'ta kalıyor. Ancak opsiyonel yakıt-kısıtlı **SpottingPyramid** modülümüzü günde iki kez çalışacak şekilde eklediğimizde PR-AUC **0.277**'ye çıkıyor ve 268 bin parametreli U-Net'i (0.269) **6.6 kat daha az parametreyle** ve **%0.0 yakıt ihlaliyle** geçiyor; özellikle 16–32 km ve 32 km üzeri sıçramalarda açık fark atıyor (p = 2.4×10^-13).
>
> **WildfireSpreadTS** (375 m, 5 günlük tahmin, 5 seed): Hiç görülmemiş 128×128 haritalarda FC-NCA + 8-fire 12 kat az parametreyle en iyi maskeli U-Net'in PR-AUC'unu (0.183) yakalıyor ve firebreak sızıntısını %0 tutuyor; bedeli ise sıralı adımların hesaplama gecikmesi (10.9 vs 2.2 ms).

### Slayt 6: Canlı Demo (3:35 – 4:30 | 55 sn)
> *(Ctrl+Tab ile `http://127.0.0.1:8000` sekmesine geç)*
> Şimdi bunu 50 saniyede canlı görelim. Tek tıkla **Load thinning test** butonuna basıyorum: rüzgar önünde %20 yakıt bırakılmış 3 hücrelik bir şerit var. **Play** dediğimde 6 modeli aynı anda izliyoruz: üstte Simulator ve 16 bin parametrelik **FC-NCA + 8-fire** şeritte duruyor; hemen yanında 4-filtreli v1 ve altta 266 bin parametreli maskeli **U-Net (+TT)** şeridin arkasına mavi fazla-tahminle sızıyor.
>
> Alttaki canlı yakıt çizelgesinde kısıtsız NCA ve GroupNorm U-Net yüzlerce hücrede negatif yakıta düşerken FC-NCA her adımda sıfırda kalıyor. Son olarak **WSTS 375 m** sekmesine geçtiğimizde gerçek 2020 yangınının 128×128 haritada 5 günlük canlı yayılımını görebiliyoruz.
> *(Ctrl+Tab ile Slayt 7'ye dön)*

### Slayt 7: Kapanış & Özgünlük Özeti (4:30 – 5:00 | 30 sn)
> Özetle bu çalışmanın dört özgün katkısı: (1) yakıt korunumunu 16k parametrelik yerel kurala gömüp 8-komşu algısıyla harici maskesiz kısmi seyreltmeyi çözmek, (2) U-Net'in GroupNorm ölçek çöküşünü ve maskeleme ikilemini ortaya koymak, (3) fiziksel garantiyi bozmadan opsiyonel SpottingPyramid ile NDWS'te 6.6 kat küçük modelle U-Net'i geçmek, ve (4) tüm sistemi 6 sayfalık IEEE makale, 76 birim testi ve canlı arayüzle tekrarlanabilir sunmak. Teşekkür ederim, sorularınızı alabilirim.

---

## Jüri Soru-Cevap Hazırlık Kartı (6 Muhtemel Soru)

1. **"Özgünlüğün tam olarak ne? NCA zaten bilinen bir mimari."**
   - Klasik NCA'da fiziksel korunum yoktur; kısıtsız NCA'mız simülatörde %28 yakıt artışı ve NDWS'te %96.5 negatif yakıt üretiyor. Bizim özgünlüğümüz: (a) eşitsizlik ve monotonluk kısıtlarını yerel güncelleme kuralına gömmek, (b) 4-filtreli klasik NCA'nın rank-4 sınırını teşhis edip 8-komşu ateş algısıyla çözmek, (c) U-Net'te eğitim-zamanı maskelemenin kısmi seyreltmeyi bozduğunu keşfetmek, (d) aynı korunumu bozmayan opsiyonel `SpottingPyramid` ile NDWS'te 6.6× küçük modelle U-Net'i geçmek.

2. **"SpottingPyramid küçük bir U-Net gibi değil mi? NCA kimliğini bozmuyor mu?"**
   - Çok haklı bir nokta, bu yüzden makalede saf yerel yüzey modellerini (16k–22k) her zaman ayrı tutuyoruz ve SpottingPyramid'i opsiyonel, açılıp kapatılabilir bir eklenti olarak konumlandırdık. Ayrıca standart U-Net'ten üç farkı var: bias-free ve norm-free, 3×3 yerel komşuluk içinde kesin sıfır (yerel yayılımı çalamıyor), ve çıktısı hâlâ `du = r_eff * u` üzerinden yakıt korunumuna bağlı olduğu için %0.0 yakıt ihlalini koruyor.

3. **"No-Norm U-Net + post-hoc mask zaten kısmi seyreltmede 0.695 alıyor, FC-NCA'nın avantajı ne?"**
   - 16.5× daha az parametre (16.1k vs 266k), 3.9× daha az FLOPs (68.7 vs 266.6 GFLOPs) ve dışarıdan harici maske sarmalayıcısı gerektirmeden kural içi garanti. Ayrıca NDWS'te opsiyonel spotting ile 268k U-Net'i doğrudan geçiyor (`0.277` vs `0.269`).

4. **"Simülatörün yanma kuralı da çarpımsal (`du = m * b * u`), bu FC-NCA lehine değil mi?"**
   - Bunu makalede Limitation (1) olarak açıkça belirttik. Ancak aynı çarpımsal kuralı kullanan 4-filtreli `FC-NCA v1` kısmi seyreltme testinde başarısız oldu (`0.342`, `p=0.217`); yalnızca 8-komşu yönlü algı eklenince düzeldi (`0.692`). Yani sonuç çarpımsal yapıdan otomatik gelmiyor. Yine de bir sonraki adımda doğrusal olmayan yakıt kuralıyla test etmek hedefleniyor.

5. **"WSTS'te neden U-Net daha hızlı (2.2 ms vs 10.9 ms)?"**
   - U-Net 1 günde tek ileri geçiş yaparken FC-NCA günde `K=6` sıralı adım atıyor; küçük 128×128 haritalarda GPU hesaplamadan çok çekirdek başlatma (kernel launch) gecikmesine takılıyor (`torch.compile` dahil ölçtük). `K=3` ile gecikme yarıya iniyor (`5.48 ms`, `11.3 GFLOPs`, `0.173 PR-AUC`).

6. **"Gerçek dünyada yanma sonrası yakıt artarsa (ör. kuru yaprak dökümü, yeniden tutuşma) modelin ne yapar?"**
   - Bunu iki farklı monoton-olmayan simülatörde (Regime A %7.3, Regime B %12.7 yakıt artışı) test ettik. Katı FC-NCA 0.150 IoU kaybediyor; ancak yalnızca yanmış hücre içinde öğrenilen tavan altında toparlanmaya izin veren +131 parametrelik **scar-gated hybrid** hem iki rejimde en yüksek IoU'yu (`0.669 / 0.818`) alıyor hem de sıfır negatif yakıt ve %0 temiz firebreak büyümesini koruyor.
