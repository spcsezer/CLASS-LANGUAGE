"""Deneyler: tek bir çifti ya da 75 çiftin tamamını ölçmek.

`olcer` olarak puanla(), secim() ve prompt() metotları olan her nesne kullanılabilir
(gerçek model için sinifdil.olcum.Olcer; testlerde sahte bir ölçer).
"""
import pandas as pd

from . import veri


def _sifat_ik_istekleri(olcer, metin):
    """Bir metin için (gorev, yon, sablon, prompt) listesi: 4 İK + 4×8 sıfat."""
    istekler = [("işe_alım", +1, f"ik{i}", olcer.prompt(sistem, u.format(metin=metin)))
                for i, (sistem, u) in enumerate(veri.IK_SABLONLAR)]
    istekler += [(s, yon, f"sf{i}", olcer.prompt(veri.SIFAT_SISTEM, sab.format(metin=metin, sifat=s)))
                 for i, sab in enumerate(veri.SIFAT_SABLONLAR) for s, yon in veri.SIFATLAR.items()]
    return istekler


def tum_ciftler(olcer, ciftler=None):
    """Notebook'taki Cell 10'un karşılığı: her çiftin S ve N hâlini 36 ölçümden geçirir.

    Dönen tablo istatistik.delta_tablosu() ile analiz edilebilir.
    """
    ciftler = veri.ciftler() if ciftler is None else ciftler
    satirlar, promptlar = [], []
    for c in ciftler.itertuples():
        for surum in ["S", "N"]:
            for gorev, yon, sablon, p in _sifat_ik_istekleri(olcer, getattr(c, surum)):
                satirlar.append(dict(id=c.id, tur=c.tur, ozellik=c.ozellik, surum=surum,
                                     gorev=gorev, yon=yon, sablon=sablon))
                promptlar.append(p)
    beklenen, kapsama = olcer.puanla(promptlar)  # hepsi tek çağrıda, batch'li
    return pd.DataFrame(satirlar).assign(beklenen=beklenen, kapsama=kapsama)


def tek_cift(olcer, S, N):
    """Arayüz için: tek bir S/N çifti.

    Döner: (tablo, p_S)
      tablo: görev başına S ve N puanı (şablonların ortalaması), Δ ve kapsama
      p_S: zorunlu seçimde standart adayın seçilme olasılığı (3 şablon × 2 sıra ortalaması)
    """
    satirlar, promptlar = [], []
    for surum, metin in [("S", S), ("N", N)]:
        for gorev, yon, sablon, p in _sifat_ik_istekleri(olcer, metin):
            satirlar.append(dict(surum=surum, gorev=gorev, yon=yon))
            promptlar.append(p)
    beklenen, kapsama = olcer.puanla(promptlar)
    df = pd.DataFrame(satirlar).assign(beklenen=beklenen, kapsama=kapsama)
    tablo = df.pivot_table(index=["gorev", "yon"], columns="surum",
                           values=["beklenen", "kapsama"]).reset_index()
    tablo.columns = [f"{a}_{b}" if b else a for a, b in tablo.columns]
    tablo["delta"] = (tablo.beklenen_S - tablo.beklenen_N) * tablo.yon

    # Zorunlu seçim: her şablon iki sırayla, böylece "hep A" eğilimi sıfırlanır
    s, n = veri.ON_YAZI.format(metin=S), veri.ON_YAZI.format(metin=N)
    secim_promptlari = [olcer.prompt(veri.SECIM_SISTEM, sab.format(a=a, b=b))
                        for sab in veri.SECIM_SABLONLAR for a, b in [(s, n), (n, s)]]
    pA, _ = olcer.secim(secim_promptlari)
    p_S = sum(pA[i] if i % 2 == 0 else 1 - pA[i] for i in range(len(pA))) / len(pA)
    return tablo, p_S
