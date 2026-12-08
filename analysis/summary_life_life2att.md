# Yaşayan ekosistem — karar noktası özeti

Erken pencere: ilk 5000 adım (ataya yakın). Geç pencere: kesmeler söndükten (t > 50000) sonraki
son %20. Kendiliğinden bölünme 1000 adım başına; avcılık payı = yemeyle alınan / (yeme + kaynak alımı).

| koşul | tohum | son adım | tükendi | birey erken → geç | hız erken → geç | avcılık erken → geç | kendiliğinden bölünme erken → geç |
|---|---|---|---|---|---|---|---|
| mu0 | 0 | 100000 | hayır | 21.1 → 317 | 0.0961 → 0.0302 | 0.00384 → 0.00838 | 87 → 92.9 |
| mu0 | 1 | 100000 | hayır | 33 → 320 | 0.0976 → 0.0305 | 0.00471 → 0.00774 | 156 → 89.7 |
| mu0 | 2 | 100000 | hayır | 18.4 → 315 | 0.1 → 0.0305 | 0.00243 → 0.00802 | 82.8 → 94.2 |
| mu0 | 3 | 100000 | hayır | 17.1 → 306 | 0.101 → 0.0313 | 0.00253 → 0.0083 | 69 → 97.8 |
| mu1 | 0 | 100000 | hayır | 70.8 → 107 | 0.11 → 0.00674 | 0.0223 → 0.0835 | 246 → 3.55 |
| mu1 | 1 | 100000 | hayır | 74.9 → 140 | 0.108 → 0.00898 | 0.0136 → 0.051 | 280 → 7.9 |
| mu1 | 2 | 100000 | hayır | 71.8 → 114 | 0.101 → 0.00858 | 0.029 → 0.0988 | 163 → 3.8 |
| mu1 | 3 | 100000 | hayır | 52 → 169 | 0.12 → 0.00868 | 0.00557 → 0.0637 | 289 → 8.35 |
| mu1 | 4 | 100000 | hayır | 104 → 125 | 0.0876 → 0.00963 | 0.0156 → 0.0728 | 292 → 8.15 |
| mu1 | 5 | 100000 | hayır | 95.9 → 147 | 0.0907 → 0.00834 | 0.0284 → 0.0946 | 209 → 5.4 |
| mu1 | 6 | 100000 | hayır | 69.6 → 127 | 0.083 → 0.00827 | 0.0198 → 0.0827 | 197 → 6.7 |
| mu1 | 7 | 100000 | hayır | 85.3 → 114 | 0.0933 → 0.00743 | 0.0309 → 0.0642 | 235 → 3.65 |

Geç pencere (t ≥ 90000), koşul başına tohum ortalaması. Bölünme eşik altı tomurcukları da sayar
(track_propagules); kişi başı = bölünme / birey.

| koşul | birey | beden (hücre) | kapsama | R | yaş (adım) | kuşak | bölünme / 1000 adım | kişi başı |
|---|---|---|---|---|---|---|---|---|
| mu1 | 123 | 228 | 0.73 | 0.082 | 28551 | 15.9 | 4.9 | 0.040 |
| mu0 | 316 | 36 | 0.31 | 0.178 | 18507 | 13.1 | 92.8 | 0.294 |

Y3: t > 50000 için eğilimden arındırılmış otokorelasyonun ilk negatif minimumu (gecikme adım,
değer). |değer| < 2/√n ise salınım yok.

| koşul | tohum | birey: gecikme, ACF | avcılık: gecikme, ACF | 2/√n |
|---|---|---|---|---|
| mu0 | 0 | salınım yok (-0.01) | 2980, -0.13 | 0.028 |
| mu0 | 1 | salınım yok (-0.00) | salınım yok (-0.03) | 0.028 |
| mu0 | 2 | salınım yok (-0.00) | 7290, -0.08 | 0.028 |
| mu0 | 3 | 5730, -0.12 | 4680, -0.17 | 0.028 |
| mu1 | 0 | 19180, -0.44 | 10470, -0.47 | 0.028 |
| mu1 | 1 | 12950, -0.36 | salınım yok (-0.03) | 0.028 |
| mu1 | 2 | 18570, -0.28 | salınım yok (-0.00) | 0.028 |
| mu1 | 3 | 14590, -0.46 | 14510, -0.40 | 0.028 |
| mu1 | 4 | 13340, -0.32 | salınım yok (-0.01) | 0.028 |
| mu1 | 5 | 17610, -0.41 | 6450, -0.22 | 0.028 |
| mu1 | 6 | 15840, -0.37 | salınım yok (-0.00) | 0.028 |
| mu1 | 7 | 18210, -0.22 | 11150, -0.20 | 0.028 |
