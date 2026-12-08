# Yaşayan ekosistem — karar noktası özeti

Erken pencere: ilk 5000 adım (ataya yakın). Geç pencere: kesmeler söndükten (t > 50000) sonraki
son %20. Kendiliğinden bölünme 1000 adım başına; avcılık payı = yemeyle alınan / (yeme + kaynak alımı).

| koşul | tohum | son adım | tükendi | birey erken → geç | hız erken → geç | avcılık erken → geç | kendiliğinden bölünme erken → geç |
|---|---|---|---|---|---|---|---|
| mu0 | 0 | 100000 | hayır | 9.66 → 319 | 0.074 → 0.0308 | 0.00205 → 0.00816 | 48 → 104 |
| mu0 | 1 | 100000 | hayır | 16.6 → 316 | 0.0829 → 0.031 | 0.0033 → 0.00831 | 79 → 96.7 |
| mu0 | 2 | 100000 | hayır | 5.88 → 307 | 0.0741 → 0.031 | 7.6e-05 → 0.00772 | 30.8 → 90.8 |
| mu0 | 3 | 100000 | hayır | 7.65 → 307 | 0.0781 → 0.0311 | 0.0012 → 0.00806 | 42.2 → 93.7 |
| mu1 | 0 | 100000 | hayır | 60.5 → 112 | 0.0974 → 0.00733 | 0.00623 → 0.0191 | 272 → 6.7 |
| mu1 | 1 | 100000 | hayır | 25.3 → 104 | 0.0873 → 0.00786 | 0.00449 → 0.0188 | 142 → 6.4 |
| mu1 | 2 | 100000 | hayır | 25.3 → 117 | 0.112 → 0.00821 | 0.00473 → 0.0186 | 225 → 10.2 |
| mu1 | 3 | 100000 | hayır | 37.5 → 46.3 | 0.0919 → 0.00924 | 0.00421 → 0.0132 | 177 → 7.95 |

Geç pencere (t ≥ 90000), koşul başına tohum ortalaması. Bölünme eşik altı tomurcukları da sayar
(track_propagules); kişi başı = bölünme / birey.

| koşul | birey | beden (hücre) | kapsama | R | yaş (adım) | kuşak | bölünme / 1000 adım | kişi başı |
|---|---|---|---|---|---|---|---|---|
| mu1 | 91 | 362 | 0.77 | 0.078 | 37702 | 7.4 | 8.5 | 0.093 |
| mu0 | 312 | 37 | 0.32 | 0.178 | 17934 | 11.2 | 92.9 | 0.298 |

Y3: t > 50000 için eğilimden arındırılmış otokorelasyonun ilk negatif minimumu (gecikme adım,
değer). |değer| < 2/√n ise salınım yok.

| koşul | tohum | birey: gecikme, ACF | avcılık: gecikme, ACF | 2/√n |
|---|---|---|---|---|
| mu0 | 0 | salınım yok (-0.00) | 18660, -0.36 | 0.028 |
| mu0 | 1 | salınım yok (-0.00) | salınım yok (-0.00) | 0.028 |
| mu0 | 2 | salınım yok (-0.00) | 5580, -0.23 | 0.028 |
| mu0 | 3 | 14070, -0.39 | salınım yok (-0.01) | 0.028 |
| mu1 | 0 | salınım yok (-0.00) | salınım yok (-0.01) | 0.028 |
| mu1 | 1 | 13270, -0.47 | 7700, -0.22 | 0.028 |
| mu1 | 2 | 17690, -0.45 | 3930, -0.21 | 0.028 |
| mu1 | 3 | 17540, -0.30 | 7730, -0.09 | 0.028 |
