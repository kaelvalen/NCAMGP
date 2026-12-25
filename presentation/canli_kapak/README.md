# Canlı kapak

Sunumun kapağındaki yangını tarayıcıda FC-NCA'nın kendisi hesaplar (16.144 parametre, 128×72 hücre). Harfler temizlenmiş hücrelerdir; orada yakıt sıfır olduğu için model onları yakamaz.

Ağırlıklar (`fc_nca_kapak_seed42.pt`) makaledeki sonuçları üreten checkpoint değil. Aynı tarifle, seed 42 ile yeniden eğitildi:

```
python3 -m src.experiments.train_planning_models --sim base --models fc8 --seeds 42
```

Doğrulama IoU'su 0,8885 (kayıtlı beş eğitimde 0,8867–0,8911).

| Dosya | İş |
|---|---|
| `nca.c`, `nca.wasm` | Modelin bir adımı, WebAssembly SIMD |
| `motor.js` | Modeli yükler, adımları çalıştırır, haritayı çizer |
| `model.json`, `sahne.json` | Ağırlıklar ve kapak sahnesi |
| `paketle.py` | Checkpoint'ten `model.json` üretir |
| `sahne.py` | Kapak sahnesini üretir |
| `kontrol.py` | PyTorch ile WebAssembly sonucunu karşılaştırır |

Başka bir checkpoint koymak için bu klasörde:

```
python3 paketle.py <best.pt>
python3 kontrol.py <best.pt> 100
cd ../sunum && python3 birlestir.py && python3 pdf.py
```

`nca.wasm` derlemesi:

```
clang --target=wasm32 -msimd128 -mbulk-memory -O3 -ffast-math -nostdlib -Wl,--no-entry -o nca.wasm nca.c
```
