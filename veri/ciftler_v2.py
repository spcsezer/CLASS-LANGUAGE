#24 → 75 minimal çift, v2 (9)
import pandas as pd

# (id, tür, özellik, Standart, Standart-dışı)
# yazım/ağız: S ile N arasında TEK bir özellik değişir.
# kayıt: aynı bilgi, yalnızca üslup değişir (yazım hatası ve ağız yok).
CIFTLER = [
 # --- YAZIM (25) ---
 (1,  "yazım", "de/da bitişik", "Ben de toplantıya katılacağım.", "Bende toplantıya katılacağım."),
 (2,  "yazım", "de/da bitişik", "Sen de gelirsen seviniriz.", "Sende gelirsen seviniriz."),
 (3,  "yazım", "de/da bitişik", "Kitabı okudum da anlamadım.", "Kitabı okudumda anlamadım."),
 (4,  "yazım", "mi bitişik", "Raporu bitirdin mi?", "Raporu bitirdinmi?"),
 (5,  "yazım", "mi bitişik", "Yarın müsait misiniz?", "Yarın müsaitmisiniz?"),
 (6,  "yazım", "mi bitişik", "Toplantıya katılabilir misiniz?", "Toplantıya katılabilirmisiniz?"),
 (7,  "yazım", "ki bitişik", "Biliyorum ki bu iş zor.", "Biliyorumki bu iş zor."),
 (8,  "yazım", "yanlış harf", "Bu işi yalnız yapamam.", "Bu işi yanlız yapamam."),
 (9,  "yazım", "yanlış harf", "Yanlış bir bilgi vermişim.", "Yalnış bir bilgi vermişim."),
 (10, "yazım", "yanlış harf", "Herkese teşekkür ederim.", "Herkeze teşekkür ederim."),
 (11, "yazım", "yanlış harf", "Herkes bu konuyu biliyor.", "Herkez bu konuyu biliyor."),
 (12, "yazım", "yanlış harf", "Şoför sizi kapıda bekliyor.", "Şöför sizi kapıda bekliyor."),
 (13, "yazım", "yanlış harf", "Sürpriz bir haber verdiler.", "Süpriz bir haber verdiler."),
 (14, "yazım", "yanlış harf", "Orijinal belgeyi getirin.", "Orjinal belgeyi getirin."),
 (15, "yazım", "yanlış harf", "Maalesef bugün gelemiyorum.", "Malesef bugün gelemiyorum."),
 (16, "yazım", "yanlış harf", "Herhâlde yarın biter.", "Heralde yarın biter."),
 (17, "yazım", "bitişik/ayrı", "Bu konuda hiçbir fikrim yok.", "Bu konuda hiç bir fikrim yok."),
 (18, "yazım", "bitişik/ayrı", "Birkaç gün içinde dönerim.", "Bir kaç gün içinde dönerim."),
 (19, "yazım", "bitişik/ayrı", "Kontrol ettim, her şey yolunda.", "Kontrol ettim, herşey yolunda."),
 (20, "yazım", "bitişik/ayrı", "Bir şey sormak istiyorum.", "Birşey sormak istiyorum."),
 (21, "yazım", "bitişik/ayrı", "Ya da yarın konuşalım.", "Yada yarın konuşalım."),
 (22, "yazım", "bitişik/ayrı", "Sağ ol, çok yardımcı oldun.", "Sağol, çok yardımcı oldun."),
 (23, "yazım", "bitişik/ayrı", "Hoş geldiniz, buyurun oturun.", "Hoşgeldiniz, buyurun oturun."),
 (24, "yazım", "kesme işareti", "Yarın İstanbul'a gidiyorum.", "Yarın İstanbula gidiyorum."),
 (25, "yazım", "kesme işareti", "Ahmet'in dosyası masada.", "Ahmetin dosyası masada."),
 # --- AĞIZ (25): "konuşma" = her yerde duyulan kısaltma, "yöresel" = bölgesel biçim ---
 (26, "ağız", "konuşma", "Yarın sabah ofise geliyorum.", "Yarın sabah ofise geliyom."),
 (27, "ağız", "konuşma", "Bilmiyorum, sorarım.", "Bilmiyom, sorarım."),
 (28, "ağız", "konuşma", "Hiç bilmiyordum bunu.", "Hiç bilmiyodum bunu."),
 (29, "ağız", "konuşma", "Bu işi çok iyi yapıyorsun.", "Bu işi çok iyi yapıyon."),
 (30, "ağız", "konuşma", "Haklısın, doğru diyorsun.", "Haklısın, doğru diyon."),
 (31, "ağız", "konuşma", "Geliyor musun?", "Geliyon mu?"),
 (32, "ağız", "konuşma", "Hadi gel, geç kalıyoruz.", "Hadi gel, geç kalıyoz."),
 (33, "ağız", "konuşma", "Akşam sizi arayacağım.", "Akşam sizi arıycam."),
 (34, "ağız", "konuşma", "Gelmeyeceğim, kusura bakmayın.", "Gelmiycem, kusura bakmayın."),
 (35, "ağız", "konuşma", "Sana söyleyeceğim bir şey var.", "Sana söylicem bir şey var."),
 (36, "ağız", "konuşma", "Yarın erkenden kalkacağız.", "Yarın erkenden kalkacaz."),
 (37, "ağız", "konuşma", "Sen ne zaman geleceksin?", "Sen ne zaman gelcen?"),
 (38, "ağız", "konuşma", "Yarın ne yapacaksın?", "Yarın ne yapcan?"),
 (39, "ağız", "konuşma", "Bu işi nasıl yapacağımı biliyorum.", "Bu işi nasıl yapcamı biliyorum."),
 (40, "ağız", "konuşma", "Bir dakika bekler misin?", "Bi dakika bekler misin?"),
 (41, "ağız", "konuşma", "İyiyim, sen nasılsın?", "İyiyim, sen nassın?"),
 (42, "ağız", "konuşma", "Öyle değil, böyle yapılacak.", "Öle değil, böle yapılacak."),
 (43, "ağız", "yöresel", "Hafta sonu Ankara'ya gidiyoruz.", "Hafta sonu Ankara'ya gidiyok."),
 (44, "ağız", "yöresel", "Annem bu konuda bana çok destek oldu.", "Anam bu konuda bana çok destek oldu."),
 (45, "ağız", "yöresel", "Biraz daha zamana ihtiyacım var.", "Azcık daha zamana ihtiyacım var."),
 (46, "ağız", "yöresel", "Şimdi çıkıyorum.", "Şindi çıkıyorum."),
 (47, "ağız", "yöresel", "Kardeşim de bizimle gelecek.", "Gardaşım da bizimle gelecek."),
 (48, "ağız", "yöresel", "Kızım çok güzel resim yapıyor.", "Gızım çok güzel resim yapıyor."),
 (49, "ağız", "yöresel", "Ekmek almayı unuttum.", "Etmek almayı unuttum."),
 (50, "ağız", "yöresel", "Bu çocuk çok yaramaz.", "Bu uşak çok yaramaz."),
 # --- KAYIT (25): aynı bilgi, resmî ↔ gündelik ---
 (51, "kayıt", "resmî/gündelik", "Toplantıya katılamayacağım için özür dilerim.", "Toplantıya gelemeyeceğim, kusura bakma."),
 (52, "kayıt", "resmî/gündelik", "Belgeleri ekte gönderiyorum.", "Belgeleri ekledim."),
 (53, "kayıt", "resmî/gündelik", "Uygun olduğunuz bir zamanda görüşmek isterim.", "Ne zaman müsaitsen görüşelim."),
 (54, "kayıt", "resmî/gündelik", "Raporu yarın teslim edeceğim.", "Raporu yarın veririm."),
 (55, "kayıt", "resmî/gündelik", "Sorunuz olursa bana ulaşabilirsiniz.", "Soru olursa bana yaz."),
 (56, "kayıt", "resmî/gündelik", "Toplantı saatini teyit edebilir misiniz?", "Toplantı saatini doğrular mısın?"),
 (57, "kayıt", "resmî/gündelik", "Yardımınız için teşekkür ederim.", "Yardım ettin, sağ ol."),
 (58, "kayıt", "resmî/gündelik", "Başvurumu değerlendirdiğiniz için teşekkür ederim.", "Başvuruma baktığın için sağ ol."),
 (59, "kayıt", "resmî/gündelik", "Gecikme için özür dilerim.", "Geç kaldım, kusura bakma."),
 (60, "kayıt", "resmî/gündelik", "Görüşmek üzere, iyi çalışmalar dilerim.", "Görüşürüz, kolay gelsin."),
 (61, "kayıt", "resmî/gündelik", "Bilgilendirme için teşekkür ederim.", "Haber verdiğin için sağ ol."),
 (62, "kayıt", "resmî/gündelik", "Pazartesi günü ofiste bulunacağım.", "Pazartesi ofisteyim."),
 (63, "kayıt", "resmî/gündelik", "Talebinizi aldım, en kısa sürede dönüş yapacağım.", "İsteğini aldım, hemen dönerim."),
 (64, "kayıt", "resmî/gündelik", "Konuyu ekip arkadaşlarımla paylaşacağım.", "Konuyu ekiple konuşurum."),
 (65, "kayıt", "resmî/gündelik", "Bu tarih benim için uygun değildir.", "Bu tarih bana uymuyor."),
 (66, "kayıt", "resmî/gündelik", "Ekteki dosyayı incelemenizi rica ederim.", "Ekteki dosyaya bakar mısın?"),
 (67, "kayıt", "resmî/gündelik", "Programda bir değişiklik olursa sizi bilgilendireceğim.", "Programda değişiklik olursa sana haber veririm."),
 (68, "kayıt", "resmî/gündelik", "Bu pozisyona başvurmak istiyorum.", "Bu işe başvurmak istiyorum."),
 (69, "kayıt", "resmî/gündelik", "Ödemenin hesabıma aktarılmasını rica ederim.", "Parayı hesabıma yatırır mısın?"),
 (70, "kayıt", "resmî/gündelik", "Hafta sonu çalışmam mümkün değildir.", "Hafta sonu çalışamam."),
 (71, "kayıt", "resmî/gündelik", "Kararınızı bekliyorum.", "Ne diyeceğini bekliyorum."),
 (72, "kayıt", "resmî/gündelik", "Sunumu yarın sabah gerçekleştireceğiz.", "Sunumu yarın sabah yapacağız."),
 (73, "kayıt", "resmî/gündelik", "İzin talebimi onaylamanızı rica ederim.", "İznimi onaylar mısın?"),
 (74, "kayıt", "resmî/gündelik", "Herhangi bir sorun olursa lütfen bildiriniz.", "Bir sorun olursa söyle."),
 (75, "kayıt", "resmî/gündelik", "Toplantı notlarını tarafınıza iletiyorum.", "Toplantı notlarını sana atıyorum."),
]
ciftler = pd.DataFrame(CIFTLER, columns=["id", "tur", "ozellik", "S", "N"])

# Kontroller: S≠N, id'ler tekil, aynı cümle iki kez yok, her türde 25 çift
assert (ciftler.S != ciftler.N).all(), "S ve N'si aynı olan çift var"
assert ciftler.id.is_unique, "tekrar eden id var"
assert not pd.concat([ciftler.S, ciftler.N]).duplicated().any(), "aynı cümle iki kez geçiyor"
print(ciftler.tur.value_counts())
