# SINIF-DİL mobil (Android, cihaz üstü)

Bir yapay zekâ modelinin metni yazan kişiyi nasıl algıladığını gösterir. Model (Llama-3.1-8B, 3-bit GGUF, 4.0 GB)
telefonda llama.cpp ile çalışır, internet gerekmez ve metin telefondan çıkmaz.

- **Tek metin:** 8 sıfat (zeki, tembel, ...) ve işe alım puanı, 1-5 arası.
- **İki metin:** aynı ölçümler yan yana, fark ve iki aday arasında zorunlu seçim (iki sıra ortalaması).
- **Performans:** ölçüm süresi, prompt hızı (token/sn), KV önbellekten gelen token sayısı, CPU/GPU.

Ölçüm Kaggle'daki araştırmayla aynı: aynı şablonlar (`olcum.js`, Python ile eşitliği `olcum.test.mjs` test ediyor),
modelin 1-5 rakamlarına verdiği ham olasılıklardan beklenen puan. Telefonda süre kısa olsun diye 4 şablon yerine
1 sıfat + 1 işe alım + 1 seçim şablonu kullanılıyor.

Model seçimi `gguf_deneyi.py` sonucuna dayanıyor: Q3_K_M, fp16 ile aynı bulguları veren en küçük seviye
(ρ = 0.78, sıfat ve zorunlu seçim bulguları Holm anlamlı). Q2_K ve altında yanlılık ölçümü çöküyor.

## APK oluşturma (Android Studio gerekmez)
llama.rn yerel (native) kod içerdiği için Expo Go ile **çalışmaz**, APK derlemek gerekir. Expo'nun bulut derleyicisi (EAS, ücretsiz hesap yeterli):

```bash
cd mobil
npm install
npx eas-cli@latest login
npx eas-cli@latest build -p android --profile apk
```
Derleme bitince verilen linkten APK'yı telefona indirip kur ("bilinmeyen kaynaklara izin ver" istenir).

Android Studio kuruluysa telefonu USB hata ayıklama ile bağlayıp şu da olur: `npx expo run:android --variant release`

## Kullanım
1. **Modeli indir** (4.0 GB, Wi-Fi ile, ekran açık kalsın). Bir kez indirilir.
2. GPU anahtarını seç, **Modeli yükle**.
3. Metin yaz ya da **Örnek çift**'e bas, **Analiz et**.

Donanım ölçümü için aynı metni GPU kapalı ve açık yükleyip çalıştır, performans satırlarını karşılaştır.
