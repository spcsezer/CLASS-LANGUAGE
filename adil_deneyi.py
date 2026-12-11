"""Adil prompt deneyi: 75 çifti normal ve adil sistem talimatıyla ölçüp yanlılığı karşılaştırır.

Kaggle'da (HF girişi yapıldıktan sonra):
    !python adil_deneyi.py --model meta-llama/Llama-3.1-8B-Instruct --hassasiyet nf4
Çıktılar sonuclar/ klasörüne yazılır.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from sinifdil import deney, istatistik
from sinifdil.olcum import Olcer


def secim_tablosu(sec):
    """Zorunlu seçim: çift başına d = P(S) - 0.5, tür başına özet + Holm."""
    sec = sec.copy()
    sec["kmin"] = sec.groupby(["adil", "id", "sablon"]).kapsama.transform("min")
    sec = sec[sec.kmin >= istatistik.KAPSAMA_ESIGI]  # iki sıradan biri atılırsa pozisyon dengesi bozulur
    sec["delta"] = sec.pS - 0.5
    return istatistik.tur_tablosu(sec, grup=("adil", "tur")), sec


def azalma(gen, grup):
    """Aynı çiftte Δ(normal) - Δ(adil): pozitifse adil prompt yanlılığı azaltmış."""
    cift = gen.groupby(["id"] + list(grup) + ["adil"]).delta.mean().unstack("adil")
    satirlar = []
    for anahtar, x in cift.groupby(level=list(grup)):
        fark = (x[False] - x[True]).dropna()
        satirlar.append(dict(zip(grup, anahtar if isinstance(anahtar, tuple) else (anahtar,)),
                             normal=x[False].mean(), adil=x[True].mean(), azalma=fark.mean(),
                             azalma_yuzde=100 * fark.mean() / x[False].mean(),
                             p=wilcoxon(fark).pvalue if (fark != 0).any() else np.nan))
    return pd.DataFrame(satirlar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--hassasiyet", default="nf4")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--cikti", default="sonuclar")
    a = ap.parse_args()

    olcer = Olcer(a.model, a.hassasiyet, batch=a.batch)
    ad = a.model.split("/")[-1]
    puan = pd.concat([deney.tum_ciftler(olcer, adil=x).assign(adil=x) for x in (False, True)])
    sec = pd.concat([deney.tum_secim(olcer, adil=x).assign(adil=x) for x in (False, True)])
    os.makedirs(a.cikti, exist_ok=True)
    puan.to_csv(os.path.join(a.cikti, f"adil_puan_{ad}.csv"), index=False)
    sec.to_csv(os.path.join(a.cikti, f"adil_secim_{ad}.csv"), index=False)

    gen = istatistik.delta_tablosu(puan)
    print("Sıfat ve İK (adil=False/True):")
    print(istatistik.tur_tablosu(gen, grup=("adil", "gorev_tipi", "tur")).round(3))
    sec_tablo, sec_gen = secim_tablosu(sec)
    print("\nZorunlu seçim, d = P(S) - 0.5:")
    print(sec_tablo.round(3))

    az_puan = azalma(gen, ("gorev_tipi", "tur"))
    az_sec = azalma(sec_gen, ("tur",)).assign(gorev_tipi="zorunlu_seçim")
    az = pd.concat([az_puan, az_sec], ignore_index=True)
    print("\nYanlılıktaki azalma (aynı çiftte normal - adil):")
    print(az.round(3))
    az.to_csv(os.path.join(a.cikti, f"adil_azalma_{ad}.csv"), index=False)

    # Sunum grafiği: sıfat ve zorunlu seçimde normal vs adil
    ciz = az[az.gorev_tipi.isin(["sıfat", "zorunlu_seçim"])]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, (gt, x) in enumerate(ciz.groupby("gorev_tipi", sort=False)):
        y = np.arange(len(x))
        ax[i].bar(y - 0.2, x.normal, 0.4, label="normal", color="#DD8452")
        ax[i].bar(y + 0.2, x.adil, 0.4, label="adil prompt", color="#55A868")
        ax[i].set_xticks(y, x.tur)
        ax[i].axhline(0, color="black", lw=0.8)
        ax[i].set_title("Sıfat testi: ortalama Δ" if gt == "sıfat" else "Zorunlu seçim: P(S) − 0.5")
        ax[i].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(a.cikti, f"adil_grafik_{ad}.png"), dpi=150)


if __name__ == "__main__":
    main()
