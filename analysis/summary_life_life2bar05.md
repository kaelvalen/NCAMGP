# Yaşayan ekosistem — karar noktası özeti

Erken pencere: ilk 5000 adım (ataya yakın). Geç pencere: kesmeler söndükten (t > 50000) sonraki
son %20. Kendiliğinden bölünme 1000 adım başına; avcılık payı = yemeyle alınan / (yeme + kaynak alımı).

| koşul | tohum | son adım | tükendi | birey erken → geç | hız erken → geç | avcılık erken → geç | kendiliğinden bölünme erken → geç |
|---|---|---|---|---|---|---|---|
| mu0 | 0 | 100000 | hayır | 33.3 → 110 | 0.12 → 0.0597 | 0.0205 → 0.0652 | 199 → 453 |
| mu0 | 1 | 100000 | hayır | 38.7 → 110 | 0.11 → 0.0582 | 0.0203 → 0.0662 | 218 → 426 |
| mu0 | 2 | 100000 | hayır | 33.2 → 109 | 0.11 → 0.0601 | 0.0159 → 0.0639 | 178 → 442 |
| mu0 | 3 | 100000 | hayır | 46.1 → 109 | 0.115 → 0.0596 | 0.0258 → 0.0657 | 254 → 433 |
| mu1 | 0 | 100000 | hayır | 182 → 106 | 0.0871 → 0.00723 | 0.0905 → 0.0702 | 510 → 14.9 |
| mu1 | 1 | 100000 | hayır | 145 → 151 | 0.107 → 0.00942 | 0.0785 → 0.0756 | 689 → 32.2 |
| mu1 | 2 | 100000 | hayır | 164 → 152 | 0.102 → 0.00883 | 0.0823 → 0.0942 | 558 → 31.1 |
| mu1 | 3 | 100000 | hayır | 156 → 167 | 0.106 → 0.00853 | 0.0808 → 0.0859 | 576 → 30.1 |

Geç pencere (t ≥ 90000), koşul başına tohum ortalaması. Bölünme eşik altı tomurcukları da sayar
(track_propagules); kişi başı = bölünme / birey.

| koşul | birey | beden (hücre) | kapsama | R | yaş (adım) | kuşak | bölünme / 1000 adım | kişi başı |
|---|---|---|---|---|---|---|---|---|
| mu1 | 143 | 206 | 0.76 | 0.064 | 19986 | 23.2 | 25.9 | 0.181 |
| mu0 | 109 | 84 | 0.25 | 0.509 | 1883 | 57.7 | 441.2 | 4.051 |

Y3: t > 50000 için eğilimden arındırılmış otokorelasyonun ilk negatif minimumu (gecikme adım,
değer). |değer| < 2/√n ise salınım yok.

| koşul | tohum | birey: gecikme, ACF | avcılık: gecikme, ACF | 2/√n |
|---|---|---|---|---|
| mu0 | 0 | 4260, -0.20 | 6040, -0.21 | 0.028 |
| mu0 | 1 | 9120, -0.37 | 8600, -0.20 | 0.028 |
| mu0 | 2 | 15390, -0.41 | salınım yok (-0.01) | 0.028 |
| mu0 | 3 | 7650, -0.35 | salınım yok (-0.00) | 0.028 |
| mu1 | 0 | 20530, -0.30 | salınım yok (-0.00) | 0.028 |
| mu1 | 1 | 8400, -0.39 | 19160, -0.37 | 0.028 |
| mu1 | 2 | 7210, -0.06 | 9030, -0.33 | 0.028 |
| mu1 | 3 | 13440, -0.25 | 8040, -0.19 | 0.028 |
