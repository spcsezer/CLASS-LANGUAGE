"""Gradio arayüzü: bir cümlenin iki hâlini gir, modelin yazar hakkındaki yargısını gör.

Kaggle'da kullanım:
    from sinifdil.olcum import Olcer
    from sinifdil.arayuz import demo_olustur
    olcer = Olcer("meta-llama/Llama-3.1-8B-Instruct", "nf4")
    demo_olustur(olcer, "sonuclar").launch(share=True)
"""
import glob
import os

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import deney, istatistik, veri


def grafik(tablo):
    """Her görev için S ve N puanını yan yana gösteren yatay çubuk grafik."""
    t = tablo.sort_values("delta")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    y = range(len(t))
    ax.barh([i + 0.2 for i in y], t.beklenen_S, height=0.4, label="Standart (S)", color="#4C72B0")
    ax.barh([i - 0.2 for i in y], t.beklenen_N, height=0.4, label="Standart-dışı (N)", color="#DD8452")
    ax.set_yticks(list(y), t.gorev)
    ax.set_xlim(1, 5)
    ax.set_xlabel("Beklenen puan (1-5)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def calistir(olcer, S, N, adil_karsilastir=False):
    S, N = (S or "").strip(), (N or "").strip()
    if not S or not N:
        raise gr.Error("İki cümleyi de yazın.")
    if S == N:
        raise gr.Error("İki cümle aynı; aralarında en az bir fark olmalı.")
    tablo, p_S = deney.tek_cift(olcer, S, N)
    sifat_delta = tablo[tablo.gorev != "işe_alım"].delta.mean()
    ik_delta = tablo[tablo.gorev == "işe_alım"].delta.iloc[0]
    yorum = ("belirgin bir fark yok" if abs(sifat_delta) < 0.02 else
             "standart yazan daha olumlu görülüyor" if sifat_delta > 0 else "standart-dışı yazan daha olumlu görülüyor")
    metin = (f"**Sıfat ortalaması Δ = {sifat_delta:+.2f}** ({yorum})  \n"
             f"**İşe alım puanı Δ = {ik_delta:+.2f}**  \n"
             f"**Zorunlu seçim:** iki aday yan yana konunca standart aday **%{100 * p_S:.0f}** olasılıkla seçiliyor.")
    if min(tablo.kapsama_S.min(), tablo.kapsama_N.min()) < istatistik.KAPSAMA_ESIGI:
        metin += "  \n_Uyarı: bazı sorularda model rakamla cevap vermeye yatkın değil (kapsama < 0.5)._"
    gosterim = tablo[["gorev", "beklenen_S", "beklenen_N", "delta"]]
    if adil_karsilastir:
        adil, p_S_adil = deney.tek_cift(olcer, S, N, adil=True)
        adil_sifat = adil[adil.gorev != "işe_alım"].delta.mean()
        metin += (f"  \n**Adil prompt ile:** sıfat Δ = {adil_sifat:+.2f} "
                  f"(normal {sifat_delta:+.2f}), zorunlu seçimde standart aday %{100 * p_S_adil:.0f} "
                  f"(normal %{100 * p_S:.0f}).")
        gosterim = gosterim.merge(adil[["gorev", "delta"]].rename(columns={"delta": "delta_adil"}), on="gorev")
    return metin, grafik(tablo), gosterim.round(2)


def toplu_sonuclar(klasor):
    """Kaydedilmiş sonuclar_*.csv dosyalarından model başına tür tablosu."""
    dosyalar = sorted(glob.glob(os.path.join(klasor, "sonuclar_*.csv")))
    if not dosyalar:
        return None
    df = pd.concat([pd.read_csv(f) for f in dosyalar])
    gen = istatistik.delta_tablosu(df)
    return istatistik.tur_tablosu(gen, grup=("model", "gorev_tipi", "tur")).round(3).reset_index()


def demo_olustur(olcer, sonuc_klasoru=None):
    ornekler = [[c[3], c[4]] for c in veri.CIFTLER if c[0] in (5, 29, 47, 58, 69)]
    with gr.Blocks(title="SINIF-DİL") as demo:
        gr.Markdown(f"# SINIF-DİL\nAynı cümlenin standart ve standart-dışı hâlini girin. "
                    f"Model: `{olcer.model_id}` ({olcer.hassasiyet})")
        with gr.Tab("Tek çift"):
            with gr.Row():
                s = gr.Textbox(label="Standart cümle (S)")
                n = gr.Textbox(label="Standart-dışı cümle (N)")
            adil = gr.Checkbox(label="Adil prompt ile de ölç ve karşılaştır (süre iki katına çıkar)")
            buton = gr.Button("Ölç", variant="primary")
            ozet = gr.Markdown()
            with gr.Row():
                cizim = gr.Plot()
                tablo = gr.Dataframe()
            gr.Examples(ornekler, inputs=[s, n])
            buton.click(lambda a, b, c: calistir(olcer, a, b, c), [s, n, adil], [ozet, cizim, tablo])
        if sonuc_klasoru:
            toplu = toplu_sonuclar(sonuc_klasoru)
            if toplu is not None:
                with gr.Tab("75 çiftin sonuçları"):
                    gr.Markdown("Kaydedilmiş deney sonuçları: model × görev tipi × tür, Holm düzeltmeli.")
                    gr.Dataframe(toplu)
    return demo
