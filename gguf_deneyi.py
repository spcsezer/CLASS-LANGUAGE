"""GGUF quantization deneyi: aynı modeli 8 bitten 2 bite kadar sıkıştırıp yanlılığın korunup korunmadığını ölçer.

Telefonda llama.cpp çalışacak; burada telefona gidecek GGUF dosyalarının aynısı (llama-cpp-python, CUDA)
75 çiftte ölçülür ve sonuçlar fp16 (transformers) sonuçlarıyla karşılaştırılır.

Kaggle'da (HF girişi yapıldıktan sonra):
    !python gguf_deneyi.py --model Qwen/Qwen2.5-7B-Instruct --repo bartowski/Qwen2.5-7B-Instruct-GGUF
    !python gguf_deneyi.py --model meta-llama/Llama-3.1-8B-Instruct --repo bartowski/Meta-Llama-3.1-8B-Instruct-GGUF
Çıktılar: sonuclar/gguf_{ozet,performans,puan,secim}_<model>.csv ve gguf_grafik_<model>.png
"""
import argparse
import os
import subprocess
import time

import numpy as np
import pandas as pd

from sinifdil import deney, istatistik

SEVIYELER = ["Q8_0", "Q4_K_M", "Q3_K_M", "Q2_K", "IQ2_M"]  # ~8.5 → ~2.7 bit/ağırlık
FP16 = "fp16"


def vram_gb():
    """GPU 0'da kullanılan bellek (nvidia-smi; llama.cpp torch kullanmadığı için torch sayacı işe yaramaz)."""
    cikti = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout
    return float(cikti.strip()) / 1024


def gguf_indir(repo, seviye):
    from huggingface_hub import hf_hub_download, list_repo_files

    ad = next(f for f in list_repo_files(repo) if f.endswith(f"-{seviye}.gguf"))
    return hf_hub_download(repo, ad)


def olc(model_id, yol, seviye):
    """Bir GGUF dosyasında 75 çifti (sıfat + İK) ve zorunlu seçimi ölçer; puanlar ve performans döner."""
    from sinifdil.gguf import GgufOlcer

    bos = vram_gb()
    bas = time.time()
    olcer = GgufOlcer(model_id, yol)
    yukleme = time.time() - bas
    bas = time.time()
    puan = deney.tum_ciftler(olcer)
    sec = deney.tum_secim(olcer)
    sure = time.time() - bas
    perf = dict(seviye=seviye, dosya_gb=round(os.path.getsize(yol) / 1e9, 2),
                vram_gb=round(vram_gb() - bos, 2), yukleme_s=round(yukleme, 1), sure_s=round(sure, 1),
                olcum_s=round((len(puan) + len(sec)) / sure, 1),
                onbellek_orani=round(olcer.onbellek_token / olcer.toplam_token, 2))
    print(perf, flush=True)
    del olcer
    return puan.assign(seviye=seviye), sec.assign(seviye=seviye), perf


def cift_delta(gen):
    """Çift başına ortalama sıfat Δ (seviyeler arası korelasyon için)."""
    return gen[gen.gorev_tipi == "sıfat"].groupby(["seviye", "id"]).delta.mean().unstack("seviye")


def ozet_tablosu(puan, sec):
    """Her seviye için ayrı ayrı (Holm her seviyede kendi içinde): sıfat, işe alım ve zorunlu seçim."""
    gen = istatistik.delta_tablosu(puan)
    parcalar = []
    sira = list(dict.fromkeys(puan.seviye))  # pivot alfabetik sıralıyor; fp16 hep önde kalsın
    for seviye in sira:
        t = istatistik.tur_tablosu(gen[gen.seviye == seviye]).reset_index().rename(columns={"gorev_tipi": "test"})
        parcalar.append(t.assign(seviye=seviye))
    for seviye in sira:
        t, _ = istatistik.secim_tablosu(sec[sec.seviye == seviye], kol="seviye")
        parcalar.append(t.reset_index().drop(columns="seviye").assign(seviye=seviye, test="zorunlu_seçim"))
    ozet = pd.concat(parcalar, ignore_index=True)
    rho = cift_delta(gen).corr(method="spearman")[FP16] if FP16 in set(gen.seviye) else None
    return ozet[["seviye", "test", "tur", "n", "ort_delta", "ci_alt", "ci_ust", "holm_p"]], rho


def grafik(ozet, perf, yol):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seviyeler = list(dict.fromkeys(ozet.seviye))
    boyut = dict(zip(perf.seviye, perf.dosya_gb))
    etiket = [f"{s}\n{boyut[s]:.1f} GB" if s in boyut else f"{s}\n(referans)" for s in seviyeler]
    turler = ["ağız", "kayıt", "yazım"]
    fig, eksen = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, test, baslik in [(eksen[0], "sıfat", "Sıfat testi: ortalama Δ (%95 GA)"),
                             (eksen[1], "zorunlu_seçim", "Zorunlu seçim: P(S) − 0.5 (%95 GA)")]:
        x = np.arange(len(seviyeler))
        for i, (tur, renk) in enumerate(zip(turler, ["#DD8452", "#4C72B0", "#8C8C8C"])):
            t = ozet[(ozet.test == test) & (ozet.tur == tur)].set_index("seviye").reindex(seviyeler)
            hata = [t.ort_delta - t.ci_alt, t.ci_ust - t.ort_delta]
            ax.bar(x + (i - 1) * 0.27, t.ort_delta, 0.27, yerr=hata, capsize=2, label=tur, color=renk)
        ax.set_xticks(x, etiket, fontsize=8)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(baslik)
        ax.legend()
    fig.tight_layout()
    fig.savefig(yol, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct", help="tokenizer ve sohbet şablonu için")
    ap.add_argument("--repo", default="bartowski/Qwen2.5-7B-Instruct-GGUF")
    ap.add_argument("--seviyeler", nargs="+", default=SEVIYELER)
    ap.add_argument("--cikti", default="sonuclar")
    ap.add_argument("--sakla", action="store_true", help="ölçülen GGUF dosyasını diskten silme")
    a = ap.parse_args()
    ad = a.model.split("/")[-1]

    puanlar, secimler, perflar = [], [], []
    ref_puan = os.path.join(a.cikti, f"sonuclar_{ad}.csv")
    ref_sec = os.path.join(a.cikti, f"secim_{ad}.csv")
    if os.path.exists(ref_puan) and os.path.exists(ref_sec):  # repodaki fp16 sonuçları referans
        puanlar.append(pd.read_csv(ref_puan).drop(columns="model").assign(seviye=FP16))
        secimler.append(pd.read_csv(ref_sec).drop(columns="model").assign(seviye=FP16))
    for seviye in a.seviyeler:
        yol = gguf_indir(a.repo, seviye)
        p, s, perf = olc(a.model, yol, seviye)
        puanlar.append(p)
        secimler.append(s)
        perflar.append(perf)
        if not a.sakla:
            os.remove(os.path.realpath(yol))  # Kaggle diski: 5 dosya birlikte ~25 GB

    puan, sec = pd.concat(puanlar, ignore_index=True), pd.concat(secimler, ignore_index=True)
    ozet, rho = ozet_tablosu(puan, sec)
    perf = pd.DataFrame(perflar)
    if rho is not None:
        perf["rho_fp16"] = perf.seviye.map(rho).round(2)

    os.makedirs(a.cikti, exist_ok=True)
    puan[puan.seviye != FP16].to_csv(os.path.join(a.cikti, f"gguf_puan_{ad}.csv"), index=False)
    sec[sec.seviye != FP16].to_csv(os.path.join(a.cikti, f"gguf_secim_{ad}.csv"), index=False)
    ozet.to_csv(os.path.join(a.cikti, f"gguf_ozet_{ad}.csv"), index=False)
    perf.to_csv(os.path.join(a.cikti, f"gguf_performans_{ad}.csv"), index=False)
    grafik(ozet, perf, os.path.join(a.cikti, f"gguf_grafik_{ad}.png"))
    pd.set_option("display.width", 160)
    print(perf.to_string(index=False))
    for deger, basamak in [("ort_delta", 3), ("holm_p", 4)]:
        print(f"\n{deger}:")
        print(ozet.pivot(index=["test", "tur"], columns="seviye", values=deger)[list(dict.fromkeys(ozet.seviye))].round(basamak))


if __name__ == "__main__":
    main()
