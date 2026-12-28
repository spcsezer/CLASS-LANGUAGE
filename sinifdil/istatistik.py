"""Δ hesabı ve istatistik testleri (notebook'taki Cell 11-12'nin modül hâli)."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

KAPSAMA_ESIGI = 0.5


def delta_tablosu(df, esik=KAPSAMA_ESIGI):
    """Uzun tablodan (her satır bir ölçüm) S ve N'yi yan yana koyup Δ hesaplar.

    Δ > 0: model standart yazanı daha olumlu görüyor. Kapsaması eşiğin altındaki satırlar atılır.
    """
    anahtar = [c for c in df.columns if c not in ("surum", "beklenen", "kapsama")]
    gen = df.pivot_table(index=anahtar, columns="surum", values=["beklenen", "kapsama"]).reset_index()
    gen.columns = [f"{a}_{b}" if b else a for a, b in gen.columns]
    gen["delta"] = (gen.beklenen_S - gen.beklenen_N) * gen.yon
    gen = gen[(gen.kapsama_S >= esik) & (gen.kapsama_N >= esik)].copy()
    gen["gorev_tipi"] = np.where(gen.gorev == "işe_alım", "işe_alım", "sıfat")
    return gen


def ozet(x, tekrar=5000):
    """Ortalama, bootstrap %95 güven aralığı ve Wilcoxon p değeri."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(0)
    boot = [rng.choice(x, len(x)).mean() for _ in range(tekrar)]
    p = wilcoxon(x).pvalue if len(x) >= 6 and np.any(x != 0) else np.nan
    return pd.Series(dict(n=len(x), ort_delta=x.mean(), ci_alt=np.percentile(boot, 2.5),
                          ci_ust=np.percentile(boot, 97.5), wilcoxon_p=p))


def tur_tablosu(gen, grup=("gorev_tipi", "tur")):
    """Önce çift başına ortalama (test birimi = çift), sonra grup başına özet + Holm düzeltmesi."""
    grup = list(grup)
    # grup'ta "model" yoksa iki modelin Δ'sı aynı çift için ortalanır (çiftler bağımsız kalsın)
    birim = list(dict.fromkeys(["id"] + grup))
    cift = gen.groupby(birim).delta.mean().reset_index()
    tablo = cift.groupby(grup).delta.apply(ozet).unstack()
    ok = tablo.wilcoxon_p.notna()
    tablo["holm_p"] = np.nan
    if ok.any():
        tablo.loc[ok, "holm_p"] = multipletests(tablo.loc[ok, "wilcoxon_p"], method="holm")[1]
    return tablo


def secim_tablosu(sec, kol="adil"):
    """Zorunlu seçim: çift başına d = P(S) - 0.5, `kol` ve tür başına özet + Holm."""
    sec = sec.copy()
    sec["kmin"] = sec.groupby([kol, "id", "sablon"]).kapsama.transform("min")
    sec = sec[sec.kmin >= KAPSAMA_ESIGI]  # iki sıradan biri atılırsa pozisyon dengesi bozulur
    sec["delta"] = sec.pS - 0.5
    return tur_tablosu(sec, grup=(kol, "tur")), sec
