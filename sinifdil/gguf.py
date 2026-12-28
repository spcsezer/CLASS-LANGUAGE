"""GGUF (llama.cpp) ile ölçüm: telefona gidecek quantize model dosyasının aynısını ölçer.

GgufOlcer, Olcer'in prompt(), token_ids(), puanla() ve secim() metotlarını aynen kullanır;
yalnızca model yükleme ve olasılık hesabı llama.cpp'ye geçer. Böylece deney.py ve istatistik.py
hiç değişmeden GGUF modellerle de çalışır.
"""
import os

import numpy as np
from transformers import AutoTokenizer

from .olcum import RAKAMLAR, Olcer


class GgufOlcer(Olcer):
    def __init__(self, model_id, gguf_yolu, n_ctx=1024, gpu=0):
        """model_id: sohbet şablonu ve tokenizer için HF modeli. gguf_yolu: quantize edilmiş dosya.

        Model tek bir GPU'ya (varsayılan GPU 0) yüklenir; bellek ölçümü telefondaki gibi tek bir cihaz için olsun.
        """
        import llama_cpp

        self.model_id, self.hassasiyet, self.batch = model_id, os.path.basename(gguf_yolu), 1
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.llm = llama_cpp.Llama(gguf_yolu, n_gpu_layers=-1, split_mode=llama_cpp.LLAMA_SPLIT_MODE_NONE,
                                   main_gpu=gpu, n_ctx=n_ctx, verbose=False)
        self.rakam_ids = self.token_ids(RAKAMLAR)
        self.ab_ids = self.token_ids(["A", "B"])
        self.toplam_token = self.onbellek_token = 0

    def _son_logits(self):
        import llama_cpp

        return np.ctypeslib.as_array(llama_cpp.llama_get_logits_ith(self.llm.ctx, -1),
                                     shape=(self.llm.n_vocab(),)).astype(np.float64)

    def olasiliklar(self, promptlar, aday_ids):
        """Olcer.olasiliklar ile aynı çıktı: her prompt için adaylar arasındaki dağılım ve kapsama.

        Prompt'lar sırayla işlenir. Bir önceki prompt'la ortak başlangıç KV önbellekte kalır
        (aynı metnin 8 sıfat prompt'u sıfat kelimesine kadar aynıdır), yalnızca kalan kısım hesaplanır.
        """
        dagilim, kapsama = [], []
        for p in promptlar:
            ids = self.tok.encode(p, add_special_tokens=False)
            onceki = self.llm.input_ids[: self.llm.n_tokens]
            ortak = 0
            while ortak < min(len(onceki), len(ids) - 1) and onceki[ortak] == ids[ortak]:
                ortak += 1  # son token her zaman yeniden hesaplanır: logit'i ondan okuyoruz
            self.llm.n_tokens = ortak  # llama-cpp-python'un generate() içinde yaptığı gibi; eval() gerisini siler
            self.llm.eval(ids[ortak:])
            self.toplam_token += len(ids)
            self.onbellek_token += ortak
            logits = self._son_logits()
            e = np.exp(logits - logits.max())
            secili = e[aday_ids]
            kapsama.append(float(secili.sum() / e.sum()))
            dagilim.append((secili / secili.sum()).tolist())
        return dagilim, kapsama
