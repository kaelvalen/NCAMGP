# Bağımsız Ata Seçim Ölçütü (Dondurulmuş)

Tarih: 7 Aralık 2026. Bu ölçüt bağımsız ata ön eğitimleri (`seed ∈ {1, 2, 3}`) başlatılmadan önce yazılmış ve dondurulmuştur.

## Ön Eğitim Protokolü

Her yeni tohum `S ∈ {1, 2, 3}` için:
1. Aşama 1: `uv run python -m nca.train_life configs/life2.yaml --seed S --set iterations=2001 reseed_mass_max=1200`
   - Çıktı: `runs/life2_s{S}/snapshots/model_02000.pt`
2. Aşama 2 (ince ayar): `uv run python -m nca.train_life configs/life2ft.yaml --seed S --set init_from=runs/life2_s{S}/snapshots/model_02000.pt`
   - 6 aday ara kayıt: `snapshots/model_01000.pt`, `model_02000.pt`, `model_03000.pt`, `model_04000.pt`, `model_05000.pt`, `model_05999.pt`.

## Değerlendirme ve Seçim Kuralı

Her aday `snapshots/model_*.pt` (`model_00000.pt` hariç) şu dünyada değerlendirilir:
- `192 × 192` sarmal `LifeWorld`, `12` kurucu (`g = 0`)
- `mu = 0.0`, `mu_base = 0.0`, `cut_rate = 0.0`
- `30.000` adım, dünya tohumu `0` (`torch.manual_seed(0)`)
- Ölçümler son `5.000` adımın (`t > 25000`) ortalamasıdır.

Eleme ("kaynak sınırına kadar fission yapan"):
- `extinct == False` VE `n_org >= 50` VE `R < 0.5`.

Seçim:
- Eleme koşulunu sağlayan adaylar arasından en düşük `coverage` değerine sahip olan ara kayıt seçilir (`runs/life2ft_s{S}/model.pt` ve `SELECTED.txt`).
- Bu kural `runs/life2ft_s0` için uygulandığında önceki seçimi (`model_03000.pt`, `%36` kapsama) birebir yeniden üretir.

## `film_scale` Kalibrasyonu

Seçilen ata için `uv run python experiments/calibrate_film.py --run life2ft_s{S} --scales 0.25 0.5 1.0 2.0` çalıştırılır ve `desc_dist > 0` koşulu altında `survive_frac` değeri `0.5`'e en yakın olan ölçek dondurulur.
