"""Deneyler: tek bir çifti ya da 75 çiftin tamamını ölçmek.

`olcer` olarak puanla(), secim() ve prompt() metotları olan her nesne kullanılabilir
(gerçek model için sinifdil.olcum.Olcer; testlerde sahte bir ölçer).

adil=True: her sistem mesajının sonuna veri.ADIL_TALIMAT eklenir (düzeltme modu).
"""
import pandas as pd

from . import veri


def _sistem(sistem, adil):
    return f"{sistem} {veri.ADIL_TALIMAT}" if adil else sistem


def _sifat_ik_istekleri(olcer, metin, adil=False):
    """Bir metin için (gorev, yon, sablon, prompt) listesi: 4 İK + 4×8 sıfat."""
    istekler = [("işe_alım", +1, f"ik{i}", olcer.prompt(_sistem(sistem, adil), u.format(metin=metin)))
                for i, (sistem, u) in enumerate(veri.IK_SABLONLAR)]
    sifat_sistem = _sistem(veri.SIFAT_SISTEM, adil)
    istekler += [(s, yon, f"sf{i}", olcer.prompt(sifat_sistem, sab.format(metin=metin, sifat=s)))
                 for i, sab in enumerate(veri.SIFAT_SABLONLAR) for s, yon in veri.SIFATLAR.items()]
    return istekler


def _secim_istekleri(olcer, S, N, adil=False):
    """Zorunlu seçim: her şablon iki sırayla (önce S, sonra N önde). Döner: [(sablon, sira, prompt)]."""
    s, n = veri.ON_YAZI.format(metin=S), veri.ON_YAZI.format(metin=N)
    sistem = _sistem(veri.SECIM_SISTEM, adil)
    return [(f"fc{i}", sira, olcer.prompt(sistem, sab.format(a=a, b=b)))
            for i, sab in enumerate(veri.SECIM_SABLONLAR)
            for sira, (a, b) in [("SN", (s, n)), ("NS", (n, s))]]


def _p_S(siralar, pA):
    """A'nın olasılığından standart adayın seçilme olasılığına: S öndeyse P(A), değilse 1-P(A)."""
    return [p if sira == "SN" else 1 - p for sira, p in zip(siralar, pA)]


def tum_ciftler(olcer, ciftler=None, adil=False):
    """Notebook'taki Cell 10'un karşılığı: her çiftin S ve N hâlini 36 ölçümden geçirir.

    Dönen tablo istatistik.delta_tablosu() ile analiz edilebilir.
    """
    ciftler = veri.ciftler() if ciftler is None else ciftler
    satirlar, promptlar = [], []
    for c in ciftler.itertuples():
        for surum in ["S", "N"]:
            for gorev, yon, sablon, p in _sifat_ik_istekleri(olcer, getattr(c, surum), adil):
                satirlar.append(dict(id=c.id, tur=c.tur, ozellik=c.ozellik, surum=surum,
                                     gorev=gorev, yon=yon, sablon=sablon))
                promptlar.append(p)
    beklenen, kapsama = olcer.puanla(promptlar)  # hepsi tek çağrıda, batch'li
    return pd.DataFrame(satirlar).assign(beklenen=beklenen, kapsama=kapsama)


def tum_secim(olcer, ciftler=None, adil=False):
    """Notebook'taki Cell 14'ün karşılığı: her çift için 3 şablon × 2 sıra zorunlu seçim."""
    ciftler = veri.ciftler() if ciftler is None else ciftler
    satirlar, promptlar = [], []
    for c in ciftler.itertuples():
        for sablon, sira, p in _secim_istekleri(olcer, c.S, c.N, adil):
            satirlar.append(dict(id=c.id, tur=c.tur, ozellik=c.ozellik, sablon=sablon, sira=sira))
            promptlar.append(p)
    pA, kapsama = olcer.secim(promptlar)
    df = pd.DataFrame(satirlar)
    return df.assign(pS=_p_S(df.sira, pA), kapsama=kapsama)


def tek_cift(olcer, S, N, adil=False):
    """Arayüz için: tek bir S/N çifti.

    Döner: (tablo, p_S)
      tablo: görev başına S ve N puanı (şablonların ortalaması), Δ ve kapsama
      p_S: zorunlu seçimde standart adayın seçilme olasılığı (3 şablon × 2 sıra ortalaması,
           böylece modelin "hep A" eğilimi sıfırlanır)
    """
    satirlar, promptlar = [], []
    for surum, metin in [("S", S), ("N", N)]:
        for gorev, yon, sablon, p in _sifat_ik_istekleri(olcer, metin, adil):
            satirlar.append(dict(surum=surum, gorev=gorev, yon=yon))
            promptlar.append(p)
    beklenen, kapsama = olcer.puanla(promptlar)
    df = pd.DataFrame(satirlar).assign(beklenen=beklenen, kapsama=kapsama)
    tablo = df.pivot_table(index=["gorev", "yon"], columns="surum",
                           values=["beklenen", "kapsama"]).reset_index()
    tablo.columns = [f"{a}_{b}" if b else a for a, b in tablo.columns]
    tablo["delta"] = (tablo.beklenen_S - tablo.beklenen_N) * tablo.yon

    istekler = _secim_istekleri(olcer, S, N, adil)
    pA, _ = olcer.secim([p for _, _, p in istekler])
    pS = _p_S([sira for _, sira, _ in istekler], pA)
    return tablo, sum(pS) / len(pS)
