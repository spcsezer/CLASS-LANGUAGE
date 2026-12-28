"""Model yükleme ve log-olasılık ölçümü (notebook'taki Cell 3, 6, 7 ve 18'in modül hâli)."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

RAKAMLAR = ["1", "2", "3", "4", "5"]


def hassasiyet_ayari(ad):
    """'fp16', 'int8' veya 'nf4' için from_pretrained'e verilecek ek ayarlar."""
    if ad == "fp16":
        return {}
    if ad == "int8":
        return {"quantization_config": BitsAndBytesConfig(load_in_8bit=True)}
    if ad == "nf4":
        return {"quantization_config": BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)}
    raise ValueError(f"bilinmeyen hassasiyet: {ad}")


class Olcer:
    """Bir modeli yükler; prompt'lar için 1-5 puanı ya da A/B seçimi olasılıklarını okur."""

    def __init__(self, model_id, hassasiyet="nf4", batch=16, cihaz="auto"):
        """cihaz: "auto" modeli tüm GPU'lara böler; 0, 1, ... tek bir GPU'ya yükler."""
        self.model_id, self.hassasiyet, self.batch = model_id, hassasiyet, batch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"  # son token her satırda aynı sütunda kalsın
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.float16, device_map=cihaz if cihaz == "auto" else {"": cihaz}, **hassasiyet_ayari(hassasiyet)).eval()
        self.rakam_ids = self.token_ids(RAKAMLAR)
        self.ab_ids = self.token_ids(["A", "B"])

    def token_ids(self, harfler):
        """Her harfin tek bir token olduğunu doğrular ve token numaralarını döndürür."""
        ids = [self.tok.encode(h, add_special_tokens=False) for h in harfler]
        coklu = [h for h, i in zip(harfler, ids) if len(i) != 1]
        if coklu:
            raise ValueError(f"tek token değil: {coklu}")
        return [i[0] for i in ids]

    def prompt(self, sistem, kullanici):
        mesajlar = [{"role": "system", "content": sistem}, {"role": "user", "content": kullanici}]
        return self.tok.apply_chat_template(mesajlar, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def olasiliklar(self, promptlar, aday_ids):
        """Her prompt için adaylar arasındaki dağılım (n×k) ve kapsama (n).

        Prompt'lar uzunluğa göre sıralanıp batch'lenir (daha az padding), sonuç eski sıraya döner.
        """
        sira = sorted(range(len(promptlar)), key=lambda i: len(promptlar[i]))
        dagilim, kapsama = [None] * len(promptlar), [None] * len(promptlar)
        for bas in range(0, len(sira), self.batch):
            idx = sira[bas:bas + self.batch]
            enc = self.tok([promptlar[i] for i in idx], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.model.device)
            pos = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)  # padding pozisyon saymasın
            logits = self.model(**enc, position_ids=pos, logits_to_keep=1).logits[:, -1].float()
            k = torch.softmax(logits, dim=-1)[:, aday_ids].sum(-1).tolist()
            p = torch.softmax(logits[:, aday_ids], dim=-1).tolist()
            for j, i in enumerate(idx):
                dagilim[i], kapsama[i] = p[j], k[j]
        return dagilim, kapsama

    def puanla(self, promptlar):
        """1-5 beklenen puan ve kapsama."""
        dagilim, kapsama = self.olasiliklar(promptlar, self.rakam_ids)
        return [sum((j + 1) * p for j, p in enumerate(d)) for d in dagilim], kapsama

    def secim(self, promptlar):
        """P(A) ve kapsama = P(A)+P(B)."""
        dagilim, kapsama = self.olasiliklar(promptlar, self.ab_ids)
        return [d[0] for d in dagilim], kapsama
