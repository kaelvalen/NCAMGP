# Demo videosu senaryosu

35 saniye, sessiz, 1280x720. 5. slaytta kendiliğinden başlar, konuşma canlı yapılır. Dosya adı `demo.mp4`; yeri slayt kaynağında işaretli.

**Amaç:** İzleyen, vaat ile sonucun farkını ve garantinin planı iyileştirmediğini tek bir yangında görsün.

**Senaryo seçimi:** İkinci simülatör, inceltme, eğitim seed'i 42, senaryo 60011. Elle seçilmedi: monoton ve 8-fire arasındaki regret farkı 32 test senaryosunun medyanına en yakın olan. Videonun köşesinde bu yazar.

| Süre | Ekranda | Söylenen |
|---|---|---|
| 0–5 sn | Tek harita. Yangın başlar, 8 adım yayılır, durur. Eş yükselti çizgileri altta. | Aynı yangın, aynı arama, iki model. |
| 5–12 sn | Ekran ikiye bölünür: solda 8-fire, sağda monoton. Şeritler hızla yer değiştirir: rastgele planlar, sonra arama. Köşede sayaç 4.000'e gider. Şeritler durur. | (sessiz, izlensin) |
| 12–20 sn | Sol yarı: 8-fire'ın içinde yangın 32 adım ilerler, "vaat %47". Yanında aynı plan simülatörde, "sonuç %46". | 8-fire'ın vaadi yüzde kırk yedi, simülatörde yüzde kırk altı. |
| 20–28 sn | Sağ yarı, aynı düzen: "vaat %18", "sonuç %29". | Garantili modelin vaadi yüzde on sekiz, sonuç yüzde yirmi dokuz. |
| 28–35 sn | Dört harita yan yana durur (slayttaki yedek görüntüyle aynı kare). | Garanti yerinde, ama model inceltmenin etkisini küçük görüyor ve daha zayıf bir plan seçiyor. |

## Çekim için gerekenler

- Haritalar, planlar ve sayılar hazır: `presentation/haritalar.npz`, `outputs/planning/heat/plans.pt`.
- Eksik: adım adım kareler ve aramanın ara planları. Koşu yalnızca son planı saklamış; arama bu tek senaryo için yeniden çalıştırılmalı. Yeniden üretilen son plan kayıtlı planla aynı çıkmazsa ara planlar "temsili" diye etiketlenir.
- Canlı demo uygulamasında planlama görünümü yok, bu yüzden ekran kaydı değil, kareler doğrudan sonuçlardan çizilir.

## Ek 9 sonrası

Video ön-kayıtlı modelleri gösterir, bu yüzden sayıları Ek 9 ile değişmez. Ayarlı modellerde monotonun inceltmedeki durumu değişirse, konuşmaya "ön-kayıtlı modellerle" ifadesi eklenir.

## Video açılmazsa

5. slaytta dört harita sabit görüntü olarak duruyor. Aynı metin onun üstüne okunur, süre değişmez.
