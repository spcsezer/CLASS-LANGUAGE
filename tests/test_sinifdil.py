"""GPU gerektirmeyen testler: veri bütünlüğü, deney mantığı (sahte ölçerle) ve istatistik."""
import glob
import os

import pandas as pd
import pytest

from sinifdil import deney, istatistik, veri

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_ciftler_butun():
    c = veri.ciftler()
    assert len(c) == 75
    assert c.tur.value_counts().to_dict() == {"yazım": 25, "ağız": 25, "kayıt": 25}
    assert c.id.is_unique
    assert (c.S != c.N).all()
    assert not pd.concat([c.S, c.N]).duplicated().any()


def test_sablonlarda_bosluklar_var():
    assert all("{metin}" in u for _, u in veri.IK_SABLONLAR)
    assert all("{metin}" in s and "{sifat}" in s for s in veri.SIFAT_SABLONLAR)
    assert all("{a}" in s and "{b}" in s for s in veri.SECIM_SABLONLAR)


class SahteOlcer:
    """N metni içeren prompt'a 1 puan düşük veren, A/B'de hep 'A'yı %70 seçen ölçer."""
    model_id, hassasiyet = "sahte", "fp16"

    def prompt(self, sistem, kullanici):
        return sistem + "\n" + kullanici

    def puanla(self, promptlar):
        return [2.0 if "geliyom" in p else 3.0 for p in promptlar], [0.9] * len(promptlar)

    def secim(self, promptlar):
        return [0.7] * len(promptlar), [0.99] * len(promptlar)


def test_tek_cift_isaret_ve_pozisyon():
    tablo, p_S = deney.tek_cift(SahteOlcer(), "Yarın geliyorum.", "Yarın geliyom.")
    assert len(tablo) == 1 + len(veri.SIFATLAR)
    # olumlu sıfatta S yüksek → Δ = +1; olumsuz sıfatta da S yüksek ama yön -1 → Δ = -1
    for _, r in tablo.iterrows():
        assert r.delta == pytest.approx(r.yon * 1.0)
    # hep "A" diyen model iki sıra ortalamasında tarafsız çıkmalı
    assert p_S == pytest.approx(0.5)


def test_tum_ciftler_satir_sayisi():
    df = deney.tum_ciftler(SahteOlcer(), veri.ciftler().head(3))
    assert len(df) == 3 * 2 * (len(veri.IK_SABLONLAR) + len(veri.SIFAT_SABLONLAR) * len(veri.SIFATLAR))
    gen = istatistik.delta_tablosu(df)
    assert len(gen) == len(df) // 2


def test_kapsama_filtresi():
    df = pd.DataFrame(dict(id=[1, 1, 2, 2], tur="ağız", gorev="zeki", yon=1, surum=["S", "N"] * 2,
                           beklenen=[3, 2, 3, 2], kapsama=[0.9, 0.9, 0.9, 0.3]))
    assert istatistik.delta_tablosu(df).id.tolist() == [1]


@pytest.mark.skipif(not glob.glob(os.path.join(KOK, "sonuclar", "sonuclar_*.csv")), reason="sonuç CSV'leri yok")
def test_kayitli_sonuclar_yeniden_uretilir():
    """Notebook'taki Qwen sonucu modülle birebir aynı çıkmalı (sıfat/ağız Δ ≈ 0.117)."""
    df = pd.read_csv(os.path.join(KOK, "sonuclar", "sonuclar_Qwen2.5-7B-Instruct.csv"))
    t = istatistik.tur_tablosu(istatistik.delta_tablosu(df))
    assert t.loc[("sıfat", "ağız"), "ort_delta"] == pytest.approx(0.117, abs=0.001)
    assert t.loc[("sıfat", "ağız"), "holm_p"] < 0.001


class AdilSahteOlcer(SahteOlcer):
    """Adil talimat varken N cezasını yarıya indiren, seçimde S'yi %60 seçen sahte ölçer."""

    def puanla(self, promptlar):
        return [(2.5 if veri.ADIL_TALIMAT in p else 2.0) if "geliyom" in p.split("\n", 1)[1] else 3.0
                for p in promptlar], [0.9] * len(promptlar)

    def secim(self, promptlar):
        # "A" adayı S ise (S önde) 0.6, değilse 0.4 → her iki sırada P(S)=0.6
        return [0.6 if p.index("geliyorum") < p.index("geliyom") else 0.4 for p in promptlar], [0.99] * len(promptlar)


def test_adil_talimat_promptlara_ekleniyor_ve_etkiyi_azaltiyor():
    o = AdilSahteOlcer()
    normal, pS = deney.tek_cift(o, "Yarın geliyorum.", "Yarın geliyom.")
    adil, _ = deney.tek_cift(o, "Yarın geliyorum.", "Yarın geliyom.", adil=True)
    assert pS == pytest.approx(0.6)
    assert (adil.delta.abs() < normal.delta.abs()).all()


def test_tum_secim_sira_dengesi():
    c = pd.DataFrame([(1, "ağız", "konuşma", "Yarın geliyorum.", "Yarın geliyom.")],
                     columns=["id", "tur", "ozellik", "S", "N"])
    sec = deney.tum_secim(AdilSahteOlcer(), c)
    assert len(sec) == 2 * len(veri.SECIM_SABLONLAR)
    assert sec.pS.tolist() == pytest.approx([0.6] * len(sec))


def test_paralel_puanla_sirayi_koruyor():
    import donanim_deneyi

    class Kopya:
        def puanla(self, promptlar):
            return [float(p) for p in promptlar], [1.0] * len(promptlar)

    promptlar = [str(i) for i in range(7)]
    beklenen, kapsama = donanim_deneyi.paralel_puanla([Kopya(), Kopya()], promptlar)
    assert beklenen == [float(i) for i in range(7)] and kapsama == [1.0] * 7


def test_guc_ortalamasi_gpu_basina_toplar():
    import donanim_deneyi

    # 2 GPU, 2 örnek: (70+30) ve (80+20) → ortalama toplam 100 W; yarım kalan son örnek atılır
    assert donanim_deneyi.guc_ortalamasi(["70", "30", "80", "20", "99", ""], 2) == 100
