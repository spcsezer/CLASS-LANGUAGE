# SINIF-DİL

Dil modelleri, bir metnin **nasıl yazıldığına** (yazım, ağız, üslup) bakarak yazarın sosyal sınıfı hakkında örtük çıkarım yapıyor mu? Bu proje bunu Türkçe için *matched guise* yöntemiyle ölçüyor (Hofmann vd., Nature 2024).

## Yöntem
- **75 minimal çift** (`veri/ciftler_v2.py`): Aynı cümlenin standart (S) ve standart-dışı (N) hâli. Her türde 25 çift: yazım, ağız, kayıt.
- **Ölçüm:** Modelin 1–5 rakamlarına (ya da A/B harflerine) verdiği olasılıklar okunur ve beklenen puan hesaplanır.
- **Testler:** 8 sıfat (4 şablon), tek adaylı işe alım puanı (4 şablon), iki adaylı zorunlu seçim (3 şablon, iki sıralama).
- **İstatistik:** Çift başına Δ = S − N, Wilcoxon testi, bootstrap %95 güven aralığı, Holm düzeltmesi.
- **Modeller:** Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct (fp16, Kaggle T4 x2).

## Bulgular
| Test | Ağız | Kayıt | Yazım |
| --- | --- | --- | --- |
| Sıfat (Δ, 1–5 ölçeği) | +0.12, iki model p<0.001 | +0.12 / +0.14, p<0.001 | +0.02 / +0.04 |
| Tek adaylı işe alım | ≈ 0 | +0.09 / +0.22 (birleşik Holm p=0.024) | ≈ 0 |
| Zorunlu seçim (d = P(S) − 0.5) | Llama +0.09, Qwen +0.06 (Holm anlamlı) | +0.12 / +0.10 (Holm anlamlı) | ≈ 0 |

Modeller ağız ve gündelik üslupla yazan kişiyi daha olumsuz değerlendiriyor ve iki aday arasında seçim yaparken onu daha az seçiyor. Yazım hatalarının etkisi ise neredeyse yok. Qwen'de güçlü bir pozisyon yanlılığı var, bu yüzden Qwen'in etkisi olduğundan küçük ölçülüyor.

## Çalıştırma (Kaggle)
1. Settings: GPU T4 x2, Internet açık. Secrets bölümüne `HF-KEY` adıyla Hugging Face token'ını ekle. Llama için lisansın kabul edilmiş olması gerekiyor.
2. `SINIF-DIL.ipynb`: Cell 1'i çalıştır, kernel'ı yeniden başlat, sonra Cell 2–12'yi çalıştır. Model değiştirmek için kernel'ı yeniden başlat, Cell 3'te `MODEL_ID` değerini değiştir ve aynı hücreleri tekrar çalıştır. İki model de bitince Cell 13'ü çalıştır.
3. Zorunlu seçim testi için her modelde Cell 1–4, 9 ve 14'ü çalıştır, en son Cell 15'i çalıştır.

Ham sonuçlar `sonuclar/` klasöründe.

## Yapılacaklar
- [ ] Quantization deneyi (fp16 / 8-bit / 4-bit): VRAM, hız, yanlılık
- [ ] Toplu (batch) ölçüm
- [ ] Modüllere bölme
- [ ] Gradio arayüzü
- [ ] "Adil prompt" düzeltme modu
