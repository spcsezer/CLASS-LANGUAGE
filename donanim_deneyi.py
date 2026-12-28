"""Donanım deneyi: 1 GPU / 2 GPU, model paralel / veri paralel; hız, bellek, güç ve enerji.

Yapılandırmalar (Kaggle T4 x2):
  nf4  · 1 GPU                    : tek kopya, GPU 0
  nf4  · 2 GPU veri paralel       : her GPU'da bir kopya, prompt'lar ikiye bölünür
  fp16 · 2 GPU model paralel      : model katmanları iki GPU'ya bölünür (fp16 tek T4'e sığmaz)

Kaggle'da (HF girişi yapıldıktan sonra):
    !python donanim_deneyi.py --model meta-llama/Llama-3.1-8B-Instruct
Çıktılar: sonuclar/donanim_performans_<model>.csv ve donanim_grafik_<model>.png
"""
import argparse
import gc
import os
import subprocess
import threading
import time

import pandas as pd

from sinifdil import deney, veri


def paralel_puanla(olcerler, promptlar):
    """Prompt'ları ölçerlere sırayla dağıtır (0,1,0,1...), her ölçer kendi thread'inde çalışır.

    Sıralı dağıtım iki tarafa benzer uzunlukta prompt verir; sonuç asıl sıraya döner.
    """
    n = len(olcerler)
    parcalar = [promptlar[i::n] for i in range(n)]
    sonuclar = [None] * n

    def calis(i):
        if hasattr(olcerler[i], "model"):  # bitsandbytes çekirdekleri thread'in aktif GPU'sunu kullanır
            import torch
            torch.cuda.set_device(olcerler[i].model.device)
        sonuclar[i] = olcerler[i].puanla(parcalar[i])

    threadler = [threading.Thread(target=calis, args=(i,)) for i in range(n)]
    for t in threadler:
        t.start()
    for t in threadler:
        t.join()
    beklenen, kapsama = [None] * len(promptlar), [None] * len(promptlar)
    for i, (b, k) in enumerate(sonuclar):
        beklenen[i::n], kapsama[i::n] = b, k
    return beklenen, kapsama


def guc_ortalamasi(satirlar, gpu_sayisi):
    """nvidia-smi'nin her örneklemede GPU başına yazdığı watt satırlarından ortalama toplam güç."""
    w = [float(s) for s in satirlar if s.strip() and s.strip() != "[N/A]"]
    ornek = len(w) // gpu_sayisi
    return sum(w[: ornek * gpu_sayisi]) / ornek if ornek else float("nan")


class GucOlcer:
    """Arka planda nvidia-smi ile 200 ms'de bir tüm GPU'ların güç çekişini kaydeder."""

    def __enter__(self):
        self.p = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits", "-lms", "200"],
            stdout=subprocess.PIPE, text=True)
        self.satirlar = []
        self.t = threading.Thread(target=lambda: self.satirlar.extend(self.p.stdout), daemon=True)
        self.t.start()
        return self

    def __exit__(self, *_):
        self.p.terminate()
        self.t.join(timeout=2)


def calistir(ad, olcerler, promptlar, gpu_sayisi):
    import torch

    paralel_puanla(olcerler, promptlar[: 2 * len(olcerler)])  # ısınma: CUDA başlatma süresi sayılmasın
    for i in range(gpu_sayisi):
        torch.cuda.reset_peak_memory_stats(i)
    torch.cuda.synchronize()
    with GucOlcer() as g:
        bas = time.time()
        beklenen, _ = paralel_puanla(olcerler, promptlar)
        torch.cuda.synchronize()
        sure = time.time() - bas
    guc = guc_ortalamasi(g.satirlar, gpu_sayisi)
    satir = dict(yapilandirma=ad, sure_s=round(sure, 1), olcum_s=round(len(promptlar) / sure, 1),
                 vram_gb=round(sum(torch.cuda.max_memory_allocated(i) for i in range(gpu_sayisi)) / 1e9, 1),
                 guc_w=round(guc, 0), enerji_j_olcum=round(guc * sure / len(promptlar), 2))
    print(satir, flush=True)
    return satir, beklenen


def bosalt(olcerler):
    import torch

    for o in olcerler:
        del o.model
    olcerler.clear()
    gc.collect()
    torch.cuda.empty_cache()


def grafik(df, yol):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sutunlar = [("olcum_s", "Hız (ölçüm/s)"), ("enerji_j_olcum", "Enerji (J/ölçüm)"), ("vram_gb", "Bellek (GB)")]
    fig, eksenler = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (s, baslik) in zip(eksenler, sutunlar):
        ax.bar(df.yapilandirma, df[s], color=["#dd8452", "#55a868", "#4c72b0"][: len(df)])
        ax.set_title(baslik)
        ax.tick_params(axis="x", labelsize=8, rotation=15)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)


def main():
    import torch

    from sinifdil.olcum import Olcer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--cift", type=int, default=25, help="kaç çift ölçülsün (25 çift = 1800 prompt)")
    ap.add_argument("--cikti", default="sonuclar")
    a = ap.parse_args()
    gpu = torch.cuda.device_count()
    print(f"{gpu} GPU bulundu", flush=True)

    satirlar, puanlar = [], {}
    olcerler = [Olcer(a.model, "nf4", a.batch, cihaz=0)]
    promptlar = [p for c in veri.ciftler().head(a.cift).itertuples() for surum in "SN"
                 for *_, p in deney._sifat_ik_istekleri(olcerler[0], getattr(c, surum))]

    s, puanlar["nf4 · 1 GPU"] = calistir("nf4 · 1 GPU", olcerler, promptlar, gpu)
    satirlar.append(s)
    if gpu >= 2:
        olcerler.append(Olcer(a.model, "nf4", a.batch, cihaz=1))
        s, puanlar["nf4 · 2 GPU veri paralel"] = calistir("nf4 · 2 GPU veri paralel", olcerler, promptlar, gpu)
        satirlar.append(s)
        bosalt(olcerler)
        olcerler.append(Olcer(a.model, "fp16", a.batch, cihaz="auto"))
        s, puanlar["fp16 · 2 GPU model paralel"] = calistir("fp16 · 2 GPU model paralel", olcerler, promptlar, gpu)
        satirlar.append(s)
    bosalt(olcerler)

    df = pd.DataFrame(satirlar)
    ilk = puanlar["nf4 · 1 GPU"]
    df["max_puan_farki"] = [round(max(abs(x - y) for x, y in zip(ilk, puanlar[ad])), 4) for ad in df.yapilandirma]
    ad = a.model.split("/")[-1]
    os.makedirs(a.cikti, exist_ok=True)
    df.to_csv(os.path.join(a.cikti, f"donanim_performans_{ad}.csv"), index=False)
    grafik(df, os.path.join(a.cikti, f"donanim_grafik_{ad}.png"))
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
