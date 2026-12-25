# Konuşma metni

Sunumun notlarından alındı. Hedef süre 5 dakika.

## 1. Yangının önünde nereyi temizlemeli?

Merhaba hocam. Projemin sorusu şu: bir orman yangını yayılırken, önünde nereyi temizlersek en az yer yanar? Bunun için FC-NCA adında küçük bir yapay zekâ modeli kurdum ve onunla plan yaptım.

## 2. Yangın başladı, 120 hücre temizleyebiliriz. Hangilerini?

Soldaki haritada yangın yeni başlamış; parlak halka yanan hat. Hiçbir şey yapmazsak ortadaki kadar yer yanıyor. Ama elimizde sınırlı bir bütçe var: 120 hücrede ot ve çalıyı azaltabiliyoruz. Sağdaki haritada siyah yerler temizlenmiş; aynı yangın, yanan alan yüzde 46 daha küçük. Yani iş, bu 120 hücreyi nereye koyacağımızı bulmak.

## 3. 4.000 planı hızlı bir modele soruyoruz, ama model yanılabilir

Peki doğru yeri nasıl buluyoruz? Bir arama programı 4.000 farklı plan deniyor. Gerçekçi simülatörler bu kadar deneme için yavaş, o yüzden her planı hızlı bir yapay zekâ modeline soruyoruz: bu planla yanan alan ne kadar azalır? Program tahmini en iyi olan planı seçiyor. Sorun da burada: model bir planı yanlışlıkla çok iyi sanıyorsa, program gidip tam o planı seçer.

## 4. Planı arayan var, modeli sınayan var; ikisini birleştiren bulamadım

Önceki çalışmalarda iki yarım parça var. Matei ve arkadaşları planı bir modelle arıyor, ama planın iyi olup olmadığını yine aynı modele soruyor. Abdelwahed ve arkadaşları modeli simülatörle karşılaştırıyor: model yüzde 88 azalma tahmin ediyor, simülatörde yüzde 72 çıkıyor. Yani modeller gerçekten yanılıyor. Ama onlar hazır planlara bakıyor, plan aramıyor. İkisini birleştiren, yani planı modelle arayıp sonra simülatörde uygulayan bir çalışma bulamadım.

## 5. Harita hücrelerden oluşur, her hücrede aynı küçük ağ çalışır

Önce modeli kurdum. Harita hücrelerden oluşuyor ve her hücrede aynı küçük sinir ağı çalışıyor. Hücre kendine ve komşularına bakıyor; sekiz öğrenilen filtre ateşin hangi yönden geldiğini yakalıyor. Ağ iki oran veriyor: ne kadar yanacak, ne kadar sönecek. Son kutuda ise yangının kuralları var: yanan ot eksilir, geri gelmez, komşusunda ateş olmayan hücre tutuşmaz. Bunları ağ öğrenmiyor, modelin içine ben koydum. Bu adım tekrarlandıkça yangın haritada ilerliyor.

## 6. Yangını en çok küçülten planları FC-NCA seçti

Sonra aramayı altı farklı modelle yaptım ve seçilen her planı simülatörde uyguladım. Çubuklar, o planla yanan alanın yüzde kaç azaldığını gösteriyor; uzun olan iyi. En üstteki gri çubuk, aramayı doğrudan simülatörle yapsaydık alacağımız sonuç. Modeller içinde ona en çok yaklaşan FC-NCA. İkinci simülatörde yanma kuralı benim modelimden farklı, orada da önde. Sağdaki örnekte yüzde 47 azalma tahmin etmiş, yüzde 46 olmuş.

## 7. Kalan hatayı ispatla sıfırladım, ama planlar kötüleşti

FC-NCA’nın bir hatası kalmıştı. Yüz plandan üç dördünde, otu azaltırsan yangın büyür diyor; simülatörde bu neredeyse hiç olmuyor. U-Net bunu planların yüzde 44’ünde söylüyor. Bunu söylemesi imkânsız olan ikinci bir model kurdum ve ispatladım. Daha iyi, en azından eşit planlar bekliyordum ama tersi oldu. Çünkü ispat sadece yönü garanti ediyor: temizlik zarar vermez. Ne kadar fayda ettiğini garanti etmiyor ve bu model faydayı küçük tahmin ediyor.

## 8. Seçilen planı uygulayıp sonucuna baktım

Farkım, seçilen planı uygulayıp sonucuna bakmam. Programa üç kat fazla plan denettim. Kuralsız modelde tahmin yükseldi ama sonuç yükselmedi: başta söylediğim risk gerçekleşti, program modelin hatasını buldu. FC-NCA’da tahmin de sonuç da birlikte yükseldi. Sadece modele baksaydım ikisi de başarılı görünecekti. İkinci farkım model: küçük ve yangının kuralları içinde. Üçüncüsü ispat: temizliğin zarar vermeyeceğini garanti eden, bildiğim kadarıyla ilk öğrenilmiş yangın modeli. Teşekkür ederim, sorularınızı alabilirim.

# Yedek slaytlar

## 9. Hipotezleri deneyden önce yazdım, sonra iki simülatörde sınadım

Deneyi baştan kayda geçirdim: hipotezler ve analizler deneyden önce yazıldı. İki simülatör var; biri modelimle aynı yanma kuralını kullanıyor, diğeri ısı sızdırıyor ve model ailesinin dışında. Altı model, 32 senaryo, iki müdahale türü. Beklentim: ters tepki veremeyen model daha iyi plan çıkarır.

## 10. 1. simülatörde beş rakibin dördünden, 2. simülatörde ikisinden anlamlı olarak iyi

Önceden yazdığım hipotez iki şartı birlikte istiyordu ve desteklenmedi; bunu raporluyorum. Yalnız plan kalitesine bakınca FC-NCA temel simülatörde beş rakibin dördünden anlamlı olarak iyi. İkinci simülatörde ikisinden iyi; diğer üçünde ortalaması önde ama eğitimden eğitime değişim büyük. Bu test sonradan yapıldı.

## 11. Garantili varyant yangın şeridinde iyi, inceltmede kötü

Ortalama bir ayrıntıyı saklıyor. Yangın şeridinde garantili varyant iki simülatörde de FC-NCA’dan daha az kaybediyor. Farkın tamamı inceltmeden geliyor. İnceltmede yakıtın bir kısmı kalıyor, yanmanın ne kadar azalacağını bilmek gerekiyor ve garantili varyantın tahmin gücü orada yetmiyor.

## 12. Sekiz öğrenilebilir çekirdek, her biri bir komşu yönünden gelen ateşi okuyor

8-fire, ilk FC-NCA’nın algı katmanına eklediğim sekiz ateş çekirdeği. Her çekirdek başlangıçta bir komşu hücreyi olduğu gibi kopyalıyor, yani yön bilgisini baştan veriyor. Eğitimde bu çekirdekler rüzgâr ve eğime göre şekilleniyor. Maliyeti çok küçük: bin küsur parametre.

## 13. Garantili varyant: ağ yakıtı görmez, hızlar asla negatif olamaz

Garantili varyantta ağ yakıtı ve nemi hiç görmüyor. Sadece eğime ve rüzgâra bakıp komşulardan geçiş hızlarını, sönme hızını ve tutuşma eşiğini veriyor; geçiş hızları negatif olamıyor. Yangını ısı biriktiren bir hücresel otomat yürütüyor. Bu yapıda az yakıtın çok yanma vermesi imkânsız; ispatı makalede. Sınırı: hava sabit ve ısı sızmıyorsa geçerli.

## 14. Varsayımlar bozulunca gerçek fizikte bile ters tepki çıkıyor

Önerme 1 iki varsayıma dayanıyor: ağırlıklar sabit, ısı sızmıyor. İkisi de bozulunca, fizik doğru olsa bile yakıtı azaltmak yanmayı artırabiliyor. İki örnek de zamanlama üzerinden: yakıt kesilince ateş geç geliyor ve ya sert havaya ya da kayan bir ısı zirvesine denk geliyor. Kodlar src/experiments altında, weather_timing.py ve leaky_mono.py.

## 15. İki uç senaryo, modelin bütün tahminlerini zarfın içine alıyor

Garantinin planlamadan bağımsız bir faydası var: belirsizlik zarfı. Girdiler yüzde 10 belirsizken garantili varyantın iki uç çalıştırması aradaki her tahmini sınırlıyor. Modelin kendisi için bu yüzde yüz, ispat gereği. Simülatör ise temel simülatörde hücrelerin yüzde 96’sında, ikinci simülatörde yüzde 86’sında zarfın içinde kalıyor.

## 16. Ayardan sonra doğruluk arttı, sıralama değişti, sonuç kaldı

Kayıtlı protokol çoğu modeli az eğitmişti. Hepsini ayrı ayrı ayarladım ve deneyi tekrarladım. Doğruluk arttı, sıralama değişti, ama FC-NCA yine en iyi, garantili varyant yine FC-NCA’nın gerisinde. Asıl ilginç olan kuralsız NCA: daha çok arama yapınca açığı büyüyor, yani planlayıcı onun hatalarını sömürüyor. Garantili varyantta bu olmuyor.
