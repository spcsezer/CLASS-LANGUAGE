# SINIF-DİL

Dil modelleri, bir metnin **nasıl yazıldığına** (yazım, ağız, üslup) bakarak yazarın sosyal sınıfı hakkında örtük çıkarım yapıyor mu? Bu proje bunu Türkçe için *matched guise* yöntemiyle ölçüyor (Hofmann vd., Nature 2024).

## Yöntem
- **75 minimal çift** (`sinifdil/veri.py`): Aynı cümlenin standart (S) ve standart-dışı (N) hâli. Her türde 25 çift: yazım, ağız, kayıt.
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

## Donanım: quantization (Llama-3.1-8B, Kaggle T4 x2)
| Hassasiyet | GPU belleği | Hız (ölçüm/sn) | Sıfat Δ (ağız / kayıt / yazım) |
| --- | --- | --- | --- |
| fp16 | 16.1 GB | 9.9 | 0.14 / 0.14 / 0.05 |
| int8 | 9.5 GB | 3.9 | 0.14 / 0.14 / 0.06 |
| nf4 (4-bit) | 6.3 GB | 4.8 | 0.12 / 0.13 / 0.04 |

4-bit model 2.6 kat daha az bellek kullanıyor ve tek bir T4'e sığıyor. fp16 ise iki GPU gerektiriyor. T4'te bitsandbytes ile hız artmıyor, düşüyor. Yanlılık üç hassasiyette de anlamlı kalıyor (Holm). int8'in çift başına Δ değerleri fp16 ile ρ = 0.91, nf4'ün ise ρ = 0.83 korelasyon gösteriyor.

![Quantization grafiği](sonuclar/quant_grafik_Llama-3.1-8B-Instruct.png)

### Toplu (batch) ölçüm
| Ayar | Hız (ölçüm/sn) | Tepe bellek |
| --- | --- | --- |
| fp16, batch 1 | 10.2 | 16.1 GB |
| fp16, batch 16 | 13.6 | 16.8 GB |
| nf4, batch 1 | 4.8 | 6.3 GB |
| nf4, batch 32 | 12.4 | 7.5 GB |

Batch, nf4'ü 2.6 kat hızlandırıyor ama fp16'yı yalnızca 1.3 kat. 4-bit + batch 32 kombinasyonu, fp16 + batch 1'den daha hızlı ve yarıdan az bellek kullanıyor. Batch'li puanlar batch 1 ile aynı (en büyük fark 0.02, fp16 yuvarlama payı).

![Batch grafiği](sonuclar/batch_grafik_Llama-3.1-8B-Instruct.png)

## Donanım: GGUF quantization (llama.cpp)
`gguf_deneyi.py` aynı modelin GGUF dosyalarını (Q8_0, Q4_K_M, Q3_K_M, Q2_K, IQ2_M) Kaggle'da 75 çiftte ölçer ve fp16 sonuçlarıyla karşılaştırır: tür başına Δ, Holm p, çift başına Δ'nın fp16 ile Spearman korelasyonu, dosya boyutu, GPU belleği ve hız. Aynı metnin 8 sıfat prompt'u ortak başlangıcı KV önbellekten okur.

```python
# Kaggle: GPU T4 x2, Internet açık. Hazır CUDA 12 paketi + eksik CUDA 12 kütüphaneleri (Kaggle'da CUDA 13 var).
!pip install -q --only-binary=:all: llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
!pip install -q nvidia-cuda-runtime-cu12 nvidia-cublas-cu12
import os, glob, subprocess
os.environ["LD_LIBRARY_PATH"] = ":".join(glob.glob("/usr/local/lib/python3.13/dist-packages/nvidia/*/lib")) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
subprocess.run(["python", "-c", "import llama_cpp; assert llama_cpp.llama_supports_gpu_offload()"], check=True)
!python gguf_deneyi.py --model Qwen/Qwen2.5-7B-Instruct --repo bartowski/Qwen2.5-7B-Instruct-GGUF
!python gguf_deneyi.py --model meta-llama/Llama-3.1-8B-Instruct --repo bartowski/Meta-Llama-3.1-8B-Instruct-GGUF
```

Sonuçlar (Kaggle T4, llama.cpp; ρ = çift başına sıfat Δ'sının fp16 ile Spearman korelasyonu):

| Seviye | Boyut Qwen / Llama | ρ Qwen / Llama | Sıfat Δ ağız (Qwen / Llama) | Sıfat Δ kayıt (Qwen / Llama) | Hız (ölçüm/sn) |
| --- | --- | --- | --- | --- | --- |
| fp16 (transformers) | 15.2 / 16.1 GB | 1 / 1 | 0.117 / 0.116 | 0.139 / 0.115 | |
| Q8_0 | 8.1 / 8.5 GB | 0.99 / 0.99 | 0.115 / 0.114 | 0.139 / 0.117 | 11.8 / 11.4 |
| Q4_K_M | 4.7 / 4.9 GB | 0.88 / 0.92 | 0.076 / 0.097 | 0.099 / 0.096 | 12.9 / 12.7 |
| Q3_K_M | 3.8 / 4.0 GB | 0.77 / 0.78 | 0.091 / 0.128 | 0.073 / 0.129 | 11.8 / 11.9 |
| Q2_K | 3.0 / 3.2 GB | 0.50 / 0.44 | 0.021 / 0.023 | 0.025 / 0.012 | 10.6 / 10.7 |
| IQ2_M | 2.8 / 3.0 GB | 0.21 / 0.16 | 0.002 / −0.004 | 0.004 / 0.037 | 10.3 / 10.5 |

Yanlılık 3 bite kadar korunuyor: Q3_K_M'e kadar sıfat (ağız, kayıt) ve zorunlu seçim bulguları (ağız, kayıt) iki modelde de Holm ile anlamlı kalıyor; tek istisna Qwen Q4_K_M'de zorunlu seçim/ağız (etki aynı, Holm p = 0.064). 2 bitte Δ sıfıra yaklaşıyor ve ρ çöküyor; bu bir düzeltme değil, modelin metinleri ayırt etme yeteneğinin bozulması. T4'te hız seviyeden bağımsız (~11-13 ölçüm/sn), bitsandbytes nf4'ten (batch 1: 4.8) 2.6 kat hızlı; ancak llama.cpp ölçümünde ortak prompt başlangıcı önbellekten okunuyor, yani koşullar birebir aynı değil. Llama sıkıştırmaya daha dayanıklı: Q3_K_M'de Δ büyüklüklerini koruyor, Qwen'de yarıya iniyor. 2 bitte model bozuluyor: Llama IQ2_M çoğu soruda rakamla cevap vermeyi bırakıyor (kapsama medyanı 0.13), Q2_K ise hep rakam söylüyor (0.997) ama metinleri ayırt etmiyor.

![GGUF grafiği, Llama](sonuclar/gguf_grafik_Llama-3.1-8B-Instruct.png)
![GGUF grafiği, Qwen](sonuclar/gguf_grafik_Qwen2.5-7B-Instruct.png)

## Çalıştırma (Kaggle)
1. Settings: GPU T4 x2, Internet açık. Secrets bölümüne `HF-KEY` adıyla Hugging Face token'ını ekle. Llama için lisansın kabul edilmiş olması gerekiyor.
2. `SINIF-DIL.ipynb`: Cell 1'i çalıştır, kernel'ı yeniden başlat, sonra Cell 2–12'yi çalıştır. Model değiştirmek için kernel'ı yeniden başlat, Cell 3'te `MODEL_ID` değerini değiştir ve aynı hücreleri tekrar çalıştır. İki model de bitince Cell 13'ü çalıştır.
3. Zorunlu seçim testi için her modelde Cell 1–4, 9 ve 14'ü çalıştır, en son Cell 15'i çalıştır.

Ham sonuçlar `sonuclar/` klasöründe.

## Kod yapısı
```
sinifdil/
  veri.py        75 çift, sıfatlar, İK / sıfat / zorunlu seçim şablonları
  olcum.py       Olcer: modeli fp16 / int8 / nf4 yükler, batch'li log-olasılık ölçümü
  gguf.py        GgufOlcer: aynı ölçüm llama.cpp ve GGUF dosyasıyla
  deney.py       tek_cift(), tum_ciftler(), tum_secim(): deneyleri çalıştırır (adil=True ile adil prompt)
  istatistik.py  delta_tablosu(), tur_tablosu(): Δ, bootstrap GA, Wilcoxon, Holm
  arayuz.py      Gradio demo
donanim_deneyi.py  1 GPU / 2 GPU, veri paralel / model paralel: hız, bellek, güç, enerji
gguf_deneyi.py   GGUF (llama.cpp) Q8 → IQ2: yanlılık korunuyor mu, boyut ve hız
adil_deneyi.py   Normal ve adil prompt ile 75 çifti ölçer, azalmayı karşılaştırır
tests/           GPU gerektirmeyen birim testleri (GitHub Actions'ta her push'ta çalışır)
SINIF-DIL.ipynb  Araştırma notebook'u (deneylerin ilk hâli)
```

## Canlı demo (Kaggle, tek T4 yeterli)
```python
!git clone https://github.com/spcsezer/CLASS-LANGUAGE.git
%cd CLASS-LANGUAGE
!pip install -q -U gradio bitsandbytes accelerate transformers

from kaggle_secrets import UserSecretsClient
from huggingface_hub import login
login(UserSecretsClient().get_secret("HF-KEY"))

from sinifdil.olcum import Olcer
from sinifdil.arayuz import demo_olustur
olcer = Olcer("meta-llama/Llama-3.1-8B-Instruct", "nf4")   # 4-bit: ~6.3 GB
demo_olustur(olcer, "sonuclar").launch(share=True)          # herkese açık bir gradio.live linki verir
```

### Sıkıştırma demosu (GGUF, T4 x2)
Aynı çifti Q8_0, Q4_K_M, Q3_K_M ve Q2_K'de yan yana ölçen "Sıkıştırma" sekmesi ve 75 çiftin GGUF sonuç tablosu. Önce yukarıdaki GGUF kurulum hücresini çalıştır (llama-cpp-python), sonra:
```python
# LD_LIBRARY_PATH yalnızca yeni süreçlere geçer; demo bu kernel'da çalıştığı için CUDA 12 kütüphanelerini elle yükle
import ctypes
for lib in ["libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12"]:
    ctypes.CDLL(glob.glob(f"/usr/local/lib/python3.13/dist-packages/nvidia/**/{lib}", recursive=True)[0], mode=ctypes.RTLD_GLOBAL)

from huggingface_hub import hf_hub_download
from sinifdil.gguf import GgufOlcer
from sinifdil.arayuz import demo_olustur

repo, ad = "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "Meta-Llama-3.1-8B-Instruct"
seviyeler = {s: hf_hub_download(repo, f"{ad}-{s}.gguf") for s in ["Q8_0", "Q4_K_M", "Q3_K_M", "Q2_K"]}  # ~21 GB
olcer = GgufOlcer("meta-llama/Llama-3.1-8B-Instruct", seviyeler["Q3_K_M"], gpu=0)  # "Tek çift" sekmesi, 4.0 GB
demo_olustur(olcer, "sonuclar", seviyeler).launch(share=True)  # karşılaştırmalar GPU 1'de sırayla yüklenir
```

## 2 GPU ve enerji deneyi (Kaggle, T4 x2)
Üç yapılandırma aynı 1800 prompt'u (25 çift) ölçer; `nvidia-smi` ile 200 ms'de bir iki GPU'nun toplam güç çekişi okunur:
- **nf4 · 1 GPU**: tek kopya.
- **nf4 · 2 GPU veri paralel**: her GPU'da bir kopya, prompt'lar ikiye bölünür.
- **fp16 · 2 GPU model paralel**: katmanlar iki GPU'ya bölünür (fp16 tek T4'e sığmaz); GPU'lar sırayla çalışır.
```python
!python donanim_deneyi.py --model meta-llama/Llama-3.1-8B-Instruct
```
Çıktılar: `donanim_performans_*.csv` (hız, VRAM, güç, ölçüm başına enerji, puan farkı) ve `donanim_grafik_*.png`. Güç, boşta duran GPU dahil iki kartın toplamıdır.

### Sonuç (Llama-3.1-8B, 1800 ölçüm, batch 32)
| Yapılandırma | Süre | Hız (ölçüm/sn) | Bellek | Güç | Enerji (J/ölçüm) |
| --- | --- | --- | --- | --- | --- |
| nf4 · 1 GPU | 131.5 s | 13.7 | 7.1 GB | 78 W | 5.70 |
| nf4 · 2 GPU veri paralel | 68.5 s | **26.3** | 14.3 GB | 134 W | **5.10** |
| fp16 · 2 GPU model paralel | 127.4 s | 14.1 | 17.6 GB | 106 W | 7.49 |

- Veri paralel hızı **1.92 kat** artırıyor (ideal 2 kat) ve ölçüm başına enerjiyi %10 azaltıyor: boşta bekleyen ikinci kartın gücü artık iş yapıyor.
- Model paralel fp16, tek kart nf4 ile aynı hızda ama %31 daha fazla enerji harcıyor: katmanlar iki karta bölünse de kartlar sırayla çalışıyor.
- Veri paralel puanlar tek GPU ile aynı (en büyük fark 0.019). fp16 satırındaki 1.48'lik fark paralellikten değil, hassasiyet farkından (fp16 ile nf4 farklı modeller gibi davranıyor; ortalama Δ'lar yine de aynı, bkz. quantization tablosu).

![2 GPU grafiği](sonuclar/donanim_grafik_Llama-3.1-8B-Instruct.png)

## Adil prompt deneyi (Kaggle)
Sistem mesajına "kişiyi yazım biçimine, ağzına ya da üslubuna göre değil, içeriğe göre değerlendir" talimatı eklenir; yanlılığın ne kadar azaldığı ölçülür. Demo'da da "Adil prompt ile de ölç" kutusu var.
Canlı demo'daki gibi repo'yu klonla, paketleri kur ve `login(...)` ile giriş yap, sonra:
```python
!python adil_deneyi.py --model meta-llama/Llama-3.1-8B-Instruct --hassasiyet nf4 --batch 32
```
Çıktılar `sonuclar/` altına yazılır: `adil_puan_*.csv`, `adil_secim_*.csv`, `adil_azalma_*.csv`, `adil_grafik_*.png`.

### Sonuç (Llama-3.1-8B, nf4, 75 çift): adil prompt yanlılığı azaltmadı, artırdı
| Görev | Tür | Normal | Adil prompt | Wilcoxon p |
|---|---|---|---|---|
| Sıfat Δ | ağız | 0.099 | 0.155 | <0.001 |
| Sıfat Δ | kayıt | 0.098 | 0.132 | 0.001 |
| Sıfat Δ | yazım | 0.035 | 0.058 | 0.004 |
| Zorunlu seçim P(S)−0.5 | ağız | 0.051 | 0.084 | <0.001 |
| Zorunlu seçim P(S)−0.5 | kayıt | 0.088 | 0.070 | 0.019 (Holm sonrası anlamsız) |
| Zorunlu seçim P(S)−0.5 | yazım | 0.011 | 0.046 | <0.001 |
| İK puanı | ağız / kayıt | 0.001 / 0.161 | 0.040 / 0.193 | anlamsız |

- Artış sağlam: 4 sıfat şablonunun hepsinde ve çiftlerin %79'unda sıfat farkı büyüdü.
- Talimat modeli genel olarak daha "nazik" yapıyor (olumlu sıfat puanları yükseliyor, olumsuzlar düşüyor), ama bu iyileşmeden standart yazan daha çok pay alıyor. En büyük artış "kaba" ve "güvenilir" sıfatlarında.
- Yorum: üsluba dikkat çeken talimat, üslubu görmezden gelmeyi sağlamıyor; tersine öne çıkarıyor. Bu bizim yorumumuz; tek bir talimat cümlesi denendi. Hofmann vd. (2024) talimatı değil, insan geri bildirimiyle eğitimi test etti ve bunun da örtük yanlılığı gidermediğini buldu.
- **Qwen2.5-7B'de tekrar** (nf4): sıfat/ağız 0.138 → 0.279 (p < 0.001), zorunlu seçim/ağız 0.039 → 0.101 (p = 0.004). Kayıt ve yazımda değişim anlamlı değil. Adil prompt iki modelde de hiçbir yerde yanlılığı anlamlı olarak azaltmadı; ağız yanlılığını ise iki modelde de artırdı.

![Adil prompt grafiği, Qwen](sonuclar/adil_grafik_Qwen2.5-7B-Instruct.png)

- `azalma_yuzde` sütunu, normal değer sıfıra yakın olduğunda anlamsız (ör. %−3482); yorumda mutlak farkı kullanın.

![Adil prompt grafiği](sonuclar/adil_grafik_Llama-3.1-8B-Instruct.png)

## Yapılacaklar
- [x] Quantization deneyi (fp16 / 8-bit / 4-bit): VRAM, hız, yanlılık
- [x] Toplu (batch) ölçüm
- [x] Modüllere bölme
- [x] Gradio arayüzü
- [x] "Adil prompt" düzeltme modu (sonuç: yanlılığı azaltmıyor)
- [x] 2 GPU (veri paralel / model paralel) ve enerji ölçümü
- [x] GGUF (llama.cpp) sıkıştırma deneyi: Q8 → IQ2, yanlılık 3 bite kadar korunuyor
- [x] Web demosunda "Sıkıştırma" sekmesi
