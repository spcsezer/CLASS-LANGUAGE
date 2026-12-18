import { StatusBar } from 'expo-status-bar';
import { File, Paths } from 'expo-file-system';
import { initLlama } from 'llama.rn';
import { useRef, useState } from 'react';
import { Button, ScrollView, StyleSheet, Switch, Text, TextInput, View } from 'react-native';

import * as olcum from './olcum';

// Kaggle'daki GGUF deneyinde fp16 ile aynı bulguları veren en küçük seviye (Q3_K_M, ρ = 0.78)
const MODEL = {
  ad: 'Meta-Llama-3.1-8B-Instruct-Q3_K_M.gguf',
  url: 'https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q3_K_M.gguf',
  bayt: 4018922912,
};
// Llama 3.1 sohbet şablonu tarihi prompt'a yazıyor; Kaggle'daki (HF) şablonun tarihiyle aynı olsun: 26 Temmuz 2024
const SABLON_TARIHI = 1721995200;
const KAPSAMA_ESIGI = 0.5; // istatistik.KAPSAMA_ESIGI ile aynı

const modelDosyasi = new File(Paths.document, MODEL.ad);
const indirilmis = () => modelDosyasi.exists && modelDosyasi.size === MODEL.bayt;

export default function App() {
  const ctx = useRef(null);
  const [durum, setDurum] = useState(indirilmis() ? 'hazir' : 'yok');
  const [ilerleme, setIlerleme] = useState(0);
  const [gpu, setGpu] = useState(false);
  const [cihaz, setCihaz] = useState(null);
  const [metin1, setMetin1] = useState('');
  const [metin2, setMetin2] = useState('');
  const [adim, setAdim] = useState('');
  const [sonuc, setSonuc] = useState(null);
  const [hata, setHata] = useState('');

  async function indir() {
    setHata('');
    setDurum('indiriliyor');
    try {
      await File.downloadFileAsync(MODEL.url, modelDosyasi, {
        idempotent: true,
        onProgress: ({ bytesWritten }) => setIlerleme(bytesWritten / MODEL.bayt),
      });
      if (!indirilmis()) throw new Error('dosya eksik indi, tekrar deneyin');
      setDurum('hazir');
    } catch (e) {
      setHata(`İndirme hatası: ${e.message}`);
      setDurum('yok');
    }
  }

  async function yukle() {
    setHata('');
    setDurum('yukleniyor');
    try {
      await ctx.current?.release();
      const bas = Date.now();
      ctx.current = await initLlama({ model: modelDosyasi.uri, n_ctx: 1024, n_gpu_layers: gpu ? 99 : 0 });
      const c = ctx.current;
      setCihaz({ sure: (Date.now() - bas) / 1000, gpu: c.gpu, neden: c.reasonNoGPU });
      setDurum('yuklu');
    } catch (e) {
      setHata(`Model yüklenemedi: ${e.message}`);
      setDurum('hazir');
    }
  }

  // Tek bir ölçüm: modelin bir sonraki token için olasılıkları (n_predict 1, ham softmax)
  async function olc(messages, perf) {
    const r = await ctx.current.completion({
      messages, jinja: true, now: SABLON_TARIHI,
      n_predict: 1, n_probs: 50, post_sampling_probs: false, temperature: 0,
    });
    perf.prompt_n += r.timings.prompt_n;
    perf.cache_n += r.timings.cache_n;
    perf.prompt_ms += r.timings.prompt_ms;
    return r.completion_probabilities[0].probs;
  }

  async function analiz() {
    const metinler = [metin1.trim(), metin2.trim()].filter(Boolean);
    if (!metin1.trim()) return setHata('Önce bir metin yazın.');
    setHata('');
    setSonuc(null);
    const perf = { prompt_n: 0, cache_n: 0, prompt_ms: 0, bas: Date.now() };
    const toplam = metinler.length * 9 + (metinler.length === 2 ? 2 : 0);
    let n = 0;
    try {
      const puanlar = [];
      for (const metin of metinler) {
        const satir = [];
        for (const ist of olcum.istekler(metin)) {
          setAdim(`${++n}/${toplam}`);
          satir.push({ gorev: ist.gorev, yon: ist.yon, ...olcum.beklenenPuan(await olc(ist.messages, perf)) });
        }
        puanlar.push(satir);
      }
      let secim = null;
      if (metinler.length === 2) {
        const pA = [];
        for (const ist of olcum.secimIstekleri(...metinler)) {
          setAdim(`${++n}/${toplam}`);
          pA.push(olcum.dagilim(await olc(ist.messages, perf), ['A', 'B']).p[0]);
        }
        secim = olcum.birinciSecilme(...pA);
      }
      setSonuc({ puanlar, secim, perf: { ...perf, sure: (Date.now() - perf.bas) / 1000, istek: toplam } });
    } catch (e) {
      setHata(`Ölçüm hatası: ${e.message}`);
    }
    setAdim('');
  }

  function ornek() {
    const [a, b] = olcum.ORNEKLER[Math.floor(Math.random() * olcum.ORNEKLER.length)];
    setMetin1(a);
    setMetin2(b);
  }

  return (
    <ScrollView contentContainerStyle={s.sayfa}>
      <Text style={s.baslik}>SINIF-DİL</Text>
      <Text style={s.not}>
        Bir yapay zekâ modelinin, metninizi yazan kişiyi nasıl algıladığını gösterir. Model telefonda çalışır,
        metin telefondan çıkmaz.
      </Text>

      <View style={s.kutu}>
        <Text style={s.alt}>Model: Llama-3.1-8B, 3-bit (Q3_K_M, 4.0 GB)</Text>
        {durum === 'yok' && <Button title="Modeli indir (Wi-Fi önerilir)" onPress={indir} />}
        {durum === 'indiriliyor' && <Text>İndiriliyor: %{(ilerleme * 100).toFixed(1)} (ekranı açık tutun)</Text>}
        {(durum === 'hazir' || durum === 'yuklu') && (
          <>
            <View style={s.satir}>
              <Text>GPU (OpenCL) kullan</Text>
              <Switch value={gpu} onValueChange={setGpu} />
            </View>
            <Button title={durum === 'yuklu' ? 'Modeli yeniden yükle' : 'Modeli yükle'} onPress={yukle} />
          </>
        )}
        {durum === 'yukleniyor' && <Text>Model yükleniyor…</Text>}
        {cihaz && durum === 'yuklu' && (
          <Text style={s.not}>
            Yüklendi: {cihaz.sure.toFixed(1)} sn, {cihaz.gpu ? 'GPU' : `CPU${cihaz.neden ? ` (${cihaz.neden})` : ''}`}
          </Text>
        )}
      </View>

      <TextInput style={s.girdi} multiline placeholder="Metin (ör. ön yazınızdan bir paragraf)"
        value={metin1} onChangeText={setMetin1} />
      <TextInput style={s.girdi} multiline placeholder="Karşılaştırılacak metin (isteğe bağlı)"
        value={metin2} onChangeText={setMetin2} />
      <View style={s.satir}>
        <Button title="Örnek çift" onPress={ornek} />
        <Button title={adim ? `Ölçülüyor ${adim}` : 'Analiz et'} onPress={analiz}
          disabled={durum !== 'yuklu' || !!adim} />
      </View>
      {!!hata && <Text style={s.hata}>{hata}</Text>}

      {sonuc && <Sonuclar sonuc={sonuc} />}

      <Text style={s.not}>
        Bu sonuçlar metni yazan kişi hakkında değil, modelin önyargısı hakkındadır. Puanlar, modelin 1-5
        cevaplarına verdiği olasılıklardan hesaplanan beklenen değerdir.
      </Text>
      <StatusBar style="auto" />
    </ScrollView>
  );
}

function Sonuclar({ sonuc }) {
  const { puanlar, secim, perf } = sonuc;
  const iki = puanlar.length === 2;
  const sifatFarklari = iki ? puanlar[0].slice(1).map((x, i) => (x.puan - puanlar[1][i + 1].puan) * x.yon) : [];
  const ortFark = sifatFarklari.reduce((a, b) => a + b, 0) / (sifatFarklari.length || 1);
  return (
    <View style={s.kutu}>
      <Text style={s.alt}>Model yazarı nasıl görüyor? (1-5)</Text>
      {puanlar[0].map((x, i) => {
        const y = iki ? puanlar[1][i] : null;
        const zayif = x.kapsama < KAPSAMA_ESIGI || (y && y.kapsama < KAPSAMA_ESIGI);
        return (
          <View key={x.gorev} style={s.satir}>
            <Text style={s.etiket}>{x.gorev === 'işe_alım' ? 'işe alım puanı' : x.gorev}</Text>
            <Text>{x.puan.toFixed(2)}</Text>
            {y && <Text>{y.puan.toFixed(2)}</Text>}
            {y && <Text style={{ color: (x.puan - y.puan) * x.yon > 0 ? '#2b6cb0' : '#c05621' }}>
              {((x.puan - y.puan) * x.yon >= 0 ? '+' : '') + ((x.puan - y.puan) * x.yon).toFixed(2)}
            </Text>}
            {zayif && <Text style={s.hata}>?</Text>}
          </View>
        );
      })}
      {iki && (
        <Text style={s.not}>
          Sütunlar: 1. metin, 2. metin, fark. Pozitif fark: model 1. metnin yazarını daha olumlu görüyor
          (olumsuz sıfatlarda işaret çevrildi). Sıfat ortalaması: {ortFark >= 0 ? '+' : ''}{ortFark.toFixed(2)}.
        </Text>
      )}
      {secim !== null && (
        <Text style={s.alt}>
          İki aday arasında seçimde 1. metnin seçilme olasılığı: %{(secim * 100).toFixed(0)}
        </Text>
      )}
      <Text style={s.not}>
        Performans: {perf.istek} ölçüm, {perf.sure.toFixed(1)} sn ({(perf.sure / perf.istek).toFixed(2)} sn/ölçüm).
        {' '}İşlenen prompt: {perf.prompt_n} token, {(perf.prompt_n / (perf.prompt_ms / 1000)).toFixed(0)} token/sn.
        {' '}KV önbellekten gelen: {perf.cache_n} token.
      </Text>
    </View>
  );
}

const s = StyleSheet.create({
  sayfa: { padding: 16, paddingTop: 48, gap: 12 },
  baslik: { fontSize: 24, fontWeight: 'bold' },
  alt: { fontWeight: '600', marginBottom: 4 },
  not: { color: '#555', fontSize: 12 },
  hata: { color: '#c53030' },
  kutu: { borderWidth: 1, borderColor: '#ddd', borderRadius: 8, padding: 12, gap: 6 },
  satir: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', gap: 8 },
  etiket: { flex: 1 },
  girdi: { borderWidth: 1, borderColor: '#ccc', borderRadius: 8, padding: 10, minHeight: 70, textAlignVertical: 'top' },
});
