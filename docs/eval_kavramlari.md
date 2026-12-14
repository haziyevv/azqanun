# Evaluation kavramları: kısa rehber

Bu belge, LLM değerlendirmesinde sık geçen metrik ve görev tiplerini anlatıyor. Örnekler mümkün olduğunca AzLegal-Bench'ten alındı. Her bölümün sonunda kendini test etmen için sorular var, cevapları kapalı kutularda.

```
TEMEL ARAÇLAR                  BUNLARI KULLANAN GÖREVLER / METRİKLER
─────────────────              ─────────────────────────────────────────────
Accuracy ───────────────────►  NLI, FEVER, minimal pairs, sentiment, passage selection
Precision / Recall / F1 ────►  SQuAD token F1, macro F1, citation P/R/F1, key-fact recall
Korelasyon (Spearman) ──────►  STS
"Cevap yok" seçeneği ───────►  SQuAD 2.0 abstention, FEVER "NOT ENOUGH INFO"
Başka bir model puanlar ────►  LLM-as-a-judge
```

---

## 1. Temel araçlar

### Accuracy
Doğru tahminlerin toplam tahminlere oranı. Her item'ın tek bir doğru cevabı olduğunda (sınıflandırma, çoktan seçmeli) kullanılır.

**Tuzağı:** Sınıflar dengesizse yanıltıcı olur. Bizde item'ların ~%15'i cevaplanamaz. Her zaman "cevaplanabilir" diyen bir model, hiçbir şey okumadan **%85 abstention accuracy** alır.

### Precision, Recall, F1
Modelin bir **küme** döndürdüğü durumlarda kullanılır (cite edilen bəndler, cevaptaki kelimeler vb.).

| | Soru | Neyi cezalandırır |
|---|---|---|
| **Precision** | Modelin söylediklerinin ne kadarı doğru? | Fazla söylemeyi |
| **Recall** | Doğruların ne kadarını buldu? | Eksik söylemeyi |
| **F1** | `2·P·R / (P+R)`, yani harmonik ortalama | İkisinden kötü olanı |

Örnek: Gold `["101.1", "101.2"]`, model `["101.1", "105.3", "107.1"]` → P = 1/3, R = 1/2, F1 = 0.40.

**Neden harmonik ortalama?** Bağlamdaki 100 bəndin hepsini cite eden bir model düşün: P = 0.02, R = 1.0. Aritmetik ortalama 0.51 verir, F1 ise **0.04**. Harmonik ortalama küçük değere yakın durduğu için "her şeyi söyle" hilesi işe yaramaz.

### Micro F1 ve Macro F1
Sınıflandırmada F1 her sınıf için ayrı hesaplanabilir:
- **Macro F1:** Sınıf başına F1'lerin düz ortalaması. Her sınıf eşit ağırlıkta, nadir sınıflar da önemli sayılır.
- **Micro F1:** Bütün tahminler tek havuzda sayılır. Çok sınıflı tek etiketli görevde accuracy'ye eşittir.

Nadir bir sınıf önemliyse (bizde "cevaplanamaz") macro F1 ya da sınıf başına ayrı metrikler bakılması gereken yerdir.

<details><summary>Kendini test et</summary>

**S:** Precision'ı 1.0 yapmanın en kolay yolu nedir?
**C:** Çok az, sadece emin olduğun şeyi söylemek. Tek bir doğru bənd cite edersen P = 1.0 olur, ama R düşük kalır. Recall'un karşısındaki hilenin tersi bu.
</details>

---

## 2. Extractive QA: SQuAD, EM, token F1

**SQuAD** (Stanford, 2016): Bir paragraf ve bir soru verilir, cevap paragraftaki bir parçadır (span).

- **EM (Exact Match):** Normalize edilmiş tahmin gold'a birebir eşitse 1, değilse 0. Normalize etmek küçük harf, noktalamayı silmek ve boşlukları düzeltmek demek.
- **Token F1:** Tahmin ve gold kelimelere bölünür. Ortak kelimeler üzerinden P, R ve F1 hesaplanır, böylece kısmi puan verilebilir.

### Azerbaycancada sorun

```
Gold:    "20 faiz"
Tahmin:  "mənfəət vergisinin dərəcəsi 20 faizdir"
EM = 0,  token F1 = 2/7 ≈ 0.29   (sadece "20" eşleşiyor)
```

İki ayrı sebep var:
1. **Morfoloji:** `faiz` ve `faizdir` farklı token sayılıyor. Eklemeli dillerde kelime eşleşmesi haksız puan kırar. Çözüm olarak lemmatization (Azerbaycanca için araç az), substring eşleşmesi veya karakter n-gram metrikleri (chrF) kullanılabilir.
2. **Uzunluk:** SQuAD modelleri span *seçiyordu*. LLM'ler cümle *kuruyor*. Soruyu tekrar etmek precision'ı düşürür, yani doğru ama uzun cevap cezalandırılır.

Bu yüzden LLM benchmark'ları genelde **recall tabanlı** metriklere geçti: "Gold bilgi cevabın içinde geçiyor mu?" yoxla'daki `span_recall` ve bizdeki `key_fact_recall` bu türden (bkz. bölüm 6).

---

## 3. Abstention: SQuAD 2.0

**SQuAD 2.0** (2018), SQuAD'a cevabı paragrafta **olmayan** sorular ekledi. Model "cevap yok" demeyi bilmeli. Bu yetenek RAG ve hukuk için kritik: yanlış bir vergi oranı uydurmak, "bilmiyorum" demekten çok daha kötü.

Abstention iki yönde hata yapabilir, bu yüzden tek bir accuracy yeterli değil:

| Metrik (bizde) | Ne ölçer | Hata türü |
|---|---|---|
| `abstention_acc` | Cevaplanabilir/cevaplanamaz kararının genel doğruluğu | — |
| `false_refusal_rate` | Cevaplanabilir sorularda "cevap yok" deme oranı | Fazla temkinli |
| `hallucinated_answer_rate` | Cevaplanamaz sorularda yine de cevap verme oranı | Uydurma |

Neden ayrı ayrı? Bölüm 1'deki tuzak yüzünden. %85/%15 dağılımda accuracy, uydurmayı neredeyse görünmez kılar. Her zaman "cevaplanabilir" diyen bir model bizim sette (213 cevaplanabilir, 38 cevaplanamaz) **0.849 / 0.0 / 1.0** alır. Qwen3-4B'nin 0.972'si bu 0.849'un yanında okunmalı. `--mock always_abstain`, bu metriklerin ters yönde de doğru çalıştığını kontrol eder.

**Önemli:** "Cevaplanamaz" item'lar ne kadar zor? Bizde distractor'lar başka konulardan gelince, sadece kelime örtüşmesine bakan bir eşik %91 abstention accuracy alıyor. İyi bir abstention testinde bağlam **konuyla ilgili ama cevabı içermeyen** metinlerden oluşmalı.

---

## 4. Sınıflandırma tabanlı görevler

Hepsinin yapısı aynı: model sabit etiketlerden birini seçer, metrik accuracy olur. Farkları, *neyi* test ettikleri.

### NLI (Natural Language Inference)
İki cümle verilir: **premise** (öncül) ve **hypothesis** (hipotez). Model aralarındaki ilişkiyi seçer:
- **entailment:** premise doğruysa hypothesis de doğrudur.
- **contradiction:** premise doğruysa hypothesis yanlıştır.
- **neutral:** premise hypothesis hakkında bir şey söylemiyor.

Bilinen veri setleri: **MNLI** (İngilizce, çok türde metin), **XNLI** (MNLI'nin 15 dile çevirisi; Türkçe var, Azerbaycanca yok).

Neden önemli? NLI, "bu metin bu iddiayı destekliyor mu?" sorusunun genel hali. ALCE gibi citation metrikleri arka planda bir NLI modeli kullanır (bölüm 6).

### FEVER (Fact Extraction and VERification)
NLI'nin RAG versiyonu. Bir iddia ve kanıt metni verilir. Etiketler: **SUPPORTS / REFUTES / NOT ENOUGH INFO**. yoxla'daki `rag_verification_v1` bu yapıda (`TƏSDİQ / ZİDD / YOXDUR`).

Üçüncü etiket kritik. Sadece doğru/yanlış seçeneği olsaydı, modelin "metin bu konuda sessiz" diyebileceği bir yer kalmazdı. yoxla bir adım daha ileri gidip **counterfactual** iddialar ekliyor: metin bilerek yanlış bir bilgi içeriyor ("Nizami 1195'te öldü"), iddia ise gerçek bilgiyi söylüyor. "Destekliyor" diyen model metni değil kendi hafızasını okumuş demektir.

**Bizim için:** Vergi Məcəlləsi sık sık değişiyor. Modelin eğitimde gördüğü eski oran ile bağlamdaki güncel oran farklı olabilir. Aynı tehlike burada da var.

### Minimal pairs (BLiMP)

**Minimal pair** (minimal çift), sadece **tek bir kelimede** farklı olan iki cümledir. Cümlelerden biri doğru, diğeri yanlış:

```
A) Biz kitabları oxuduq.     ✓
B) Biz kitabləri oxuduq.     ✗  (ünlü uyumu bozuk: kitab + -lar olmalı)
```

Model hangisinin doğru olduğunu seçer. İki cümlenin geri kalanı aynı olduğu için, model doğru seçtiyse **tam olarak o tek kuralı** bildiği sonucuna varabiliriz. Başka bir ipucu yok.

**BLiMP** (Warstadt et al., 2020) bu fikirle kurulmuş İngilizce bir benchmark. 67 farklı gramer kuralı var (özne-yüklem uyumu, zamir kullanımı vb.) ve her kural için 1000 çift içeriyor. Böylece "model gramer biliyor mu?" sorusu yerine "model *hangi* kuralları biliyor?" sorusu cevaplanabiliyor.

**Model nasıl "seçer"?** İki yol var:
- **Klasik yol (prompt yok):** Modele iki cümle ayrı ayrı verilir ve her biri için "bu cümlenin olasılığı ne?" hesaplanır. Model doğru cümleye daha yüksek olasılık veriyorsa doğru sayılır. Model hiç cevap yazmaz.
- **Prompt ile (yoxla böyle yapıyor):** Modele "Hangisi doğru Azerbaycanca, A mı B mi?" diye sorulur, model harfi yazar.

### Tanıma ve üretme: yoxla ile bizim fark

yoxla'nın `az_tr_interference_v1` görevi aynı minimal pair fikrini kullanıyor, ama farklı kelime bir gramer hatası değil, **Türkçe bir kelime**:

```
A) Uşaqlar məktəbdə danışmaq öyrənirlər.    ✓ Azerbaycanca
B) Uşaqlar məktəbdə konuşmak öyrənirlər.    ✗ Türkçe kelime
```

Burada iki farklı yetenek birbirinden ayrılmalı:

| | **Tanıma** (recognition) | **Üretme** (production) |
|---|---|---|
| Model ne yapıyor? | Önüne konan iki seçenekten doğru olanı seçiyor | Kendisi serbestçe metin yazıyor |
| Benzetme | Çoktan seçmeli imla sınavı | Kompozisyon yazmak |
| Kim ölçüyor? | yoxla `az_tr_interference_v1` | Bizim `lang_leak_rate` |

Bu ikisi aynı şey değil. İmla sınavında "konuşmak yanlış" diyebilen bir öğrenci, hızlı yazarken yine de "konuşmak" yazabilir. yoxla'da bunun gerçek bir örneği var: `qwen3.6-27b` tanıma testinde **96** aldı, ama başka bir görevde `YOXDUR` yazması gereken 40 yerin 30'unda Türkçe `YOKDUR` yazdı.

Bizim `lang_leak_rate` modelin **kendi yazdığı** cevaplara bakıyor, yani üretme tarafını ölçüyor. Bizim kullanım senaryomuzda önemli olan da bu taraf, çünkü kullanıcı modelin yazdığı cevabı okuyacak.

### Sentiment, intent
Klasik metin sınıflandırma (olumlu/olumsuz; kullanıcının niyeti). Basit görevler, güçlü modeller arasında fark yaratmıyor.

### Sınıflandırmada dikkat edilecek iki şey
- **Şans seviyesi:** 3 etiketli görevde rastgele seçim %33, 2 etiketlide %50 alır. Skor her zaman buna göre okunmalı.
- **`modal_answer_share`:** Modelin en sık verdiği cevabın payı. Model bilmediğinde hep aynı cevabı veriyorsa bu oran yüksek çıkar ve accuracy bunu gizler.

---

## 5. STS ve Spearman korelasyonu

**STS (Semantic Textual Similarity)**, örneğin **STS-B**: İki cümlenin anlamca ne kadar benzediğine insanlar 0–5 arası puan verir. Model de bir puan verir.

Neden accuracy kullanılmıyor? Gold 3.8, model 3.6 dediyse bu "yanlış" değil, sadece biraz farklı. Önemli olan **sıralama**: insanların daha benzer bulduğu çiftlere model de daha yüksek puan veriyor mu?

- **Pearson korelasyonu:** Puanlar arasındaki *doğrusal* ilişkiyi ölçer.
- **Spearman korelasyonu:** Puanlar önce sıraya (rank) çevrilir, sonra korelasyon hesaplanır. Sadece sıralama önemli. Model her şeye sistematik olarak 1 puan fazla verse bile Spearman etkilenmez.

Değer aralığı −1 ile +1 arası. 1 mükemmel uyum, 0 ilişki yok demek.

**Bizde nerede çıkar?** LLM judge'ı insan etiketleriyle karşılaştırırken (bölüm 7). Judge puan veriyorsa korelasyon, etiket veriyorsa uyum oranı veya Cohen's kappa kullanılır.

---

## 6. RAG'a özgü metrikler (bizim benchmark)

### Passage selection
Bir soru ve birkaç metin parçası verilir. Model cevabın hangi parçada olduğunu (ya da "hiçbiri") seçer. Metrik accuracy.

**Bilinen tuzak:** Soru metinden üretildiyse, soruyla en çok kelime paylaşan parça neredeyse her zaman doğru parçadır. yoxla'da bu oran 187/200, bizde 200/213. Bu durumda görev *okumadan* çözülebilir. Bu yüzden iyi benchmark'lar build sırasında **aptal baseline'ları** (kelime örtüşmesi, en uzun metni seç, hep aynı cevabı ver) çalıştırır ve şans seviyesini fazla aşan bir baseline varsa build'i durdurur.

### Citation precision / recall / F1
Model cevabını hangi kaynaklara dayandırdığını söyler, biz de bunu doğrularız.

- **ALCE** (Gao et al., 2023) bu alandaki referans çalışma. Orada citation recall "her cümle, cite ettiği kaynaklarla destekleniyor mu?" sorusuyla, citation precision ise "her citation gerçekten gerekli mi?" sorusuyla tanımlanıyor. Destek kararını bir **NLI modeli** veriyor.
- **Bizde** daha basit ve deterministik: bənd id'leri üzerinde exact match (bölüm 1'deki örneğin aynısı).
  - `citation_p`, `citation_r`, `citation_f1`: exact id eşleşmesi.
  - `citation_f1_lenient`: üst/alt bənd de doğru sayılıyor (`150.3` ≈ `150.3.1`).
  - `halluc_citation_rate`: bağlamda hiç geçmeyen bir id cite etme oranı, yani **uydurma kaynak**. Hukuk alanında en tehlikeli hata bu.

### Key-fact recall (nugget recall)
Her soru için cevabın içermesi gereken kısa kritik bilgiler (**key fact**) elle yazılır, örneğin `["20 faiz", "500 manat"]`. Metrik: bunların kaçı cevap metninde geçiyor?

```
key_facts = ["bir il", "500"]
cevap     = "... istifadə müddəti bir ildən çox olan və dəyəri 500 manatdan çox olan ..."
→ "bir il" ✓ (substring), "500" ✓  → recall = 2/2 = 1.0
```

Literatürde bu fikrin adı **nugget evaluation** (TREC QA'dan geliyor). Uzun cevabı cezalandırmaz, morfolojiye dayanıklıdır (substring olduğu için `faiz` ⊂ `faizdir`). Bizde sayılar özel normalize ediliyor: `500.000 = 500 000 = 500000`.

**Zayıflığı:** Sadece recall. Precision tarafı yok.

<details><summary>Kendini test et: key-fact recall nasıl kandırılır?</summary>

**S:** Key fact'leri bilmeyen bir model `answer` alanına ne yazarsa recall garanti 1.0 olur? Bizim metriklerden hangisi bunu yakalar?

**C:** Bağlamdaki bütün chunk'ları olduğu gibi `answer`'a kopyalarsa her key fact substring olarak içinde geçer, recall 1.0 olur. Bunu yakalayanlar:
- **LLM judge** (`answer_correct`): bunu doğru cevap saymaz.
- Kısmen **`lang_leak_rate`** veya bir **uzunluk sınırı**. Bizde şu an uzunluk kontrolü yok. GRPO'da key-fact recall reward olarak kullanılırsa uzunluk cezası şart olur.
</details>

### Language purity
`lang_leak_rate`: cevapta Türkçe veya İngilizce sızıntı olan item oranı. Şu an küçük bir sözlükle ölçülüyor (~35 Türkçe kelime) ve 40 karakterden uzun olup hiç `ə` içermeyen cevaplar da sızıntı sayılıyor. Sözlük küçük olduğu için gerçek oranı muhtemelen **düşük gösteriyor**. yoxla'daki gerçek örnek: büyük bir model `YOXDUR` yerine `YOKDUR` yazmış.

---

## 7. LLM-as-a-judge

Serbest metin cevabın anlamca doğru olup olmadığını kural ile kontrol etmek zor. Çözüm olarak başka (genelde daha güçlü) bir LLM'e soru, referans cevap ve model cevabı verilir, o da **correct / partial / wrong** gibi bir karar verir. Bizde `answer_correct` ve `answer_correct_or_partial` metrikleri bundan geliyor.

### Bilinen önyargıları
- **Position bias:** Karşılaştırmada önce gösterilen cevabı tercih etme.
- **Verbosity bias:** Uzun cevabı daha iyi bulma.
- **Self-preference:** Kendi model ailesinin cevaplarını kayırma.
- **Referans gerekiyor:** Referans olmadan judge kendi (belki eski) bilgisine göre karar verir. Bizde judge'a her zaman referans cevap veriliyor.

### Doğrulama
Judge'a körü körüne güvenilmez. ~30–50 item insan tarafından etiketlenir ve judge ile uyumu ölçülür: uyum oranı veya **Cohen's kappa** (şans eseri uyumu düzelten bir ölçü; 0.6 üstü genelde iyi sayılır).

### Neden reward olarak kullanmıyoruz?
**Goodhart yasası:** "Bir ölçü hedef haline geldiğinde iyi bir ölçü olmaktan çıkar." GRPO, reward'ı maksimize etmenin her yolunu dener. Judge da bir model olduğu için zayıf noktaları var (uzunluk, kendinden emin ton, belirli kalıplar) ve eğitilen model bunları bulup sömürür (**reward hacking**). Judge'ı eğitimin *dışında* tutunca bağımsız bir kontrol olarak kalıyor: reward'lar artarken `answer_correct` düşüyorsa model hile öğreniyor demektir.

---

## 8. Genel prensipler

1. **Her skoru bir baseline ile oku.** Şans seviyesi, "hep aynı cevap", kelime örtüşmesi. Qwen3-4B'nin %97 abstention'ı, kelime örtüşmesinin %91'i yanında çok daha az etkileyici.
2. **Tek sayıya güvenme, kır.** Soru tipine göre (single / multi / numeric / unanswerable), hata yönüne göre (false refusal ve hallucinated answer ayrı). yoxla'nın deyişiyle: "one number hides which."
3. **Güven aralığı.** n item'da bir oranın %95 güven aralığı yaklaşık `±1.96·√(p(1−p)/n)`. n = 250 ve p = 0.5 için **±6 puan**. n = 12 (bizim `multi`) için ±28 puan, yani hiçbir şey söylemez.
4. **Benchmark tavana yakınsa ölçmez.** Baseline zaten 0.9 ise eğitimin etkisi gürültüde kaybolur. yoxla'da `rag_selection_v1` dokuz model arasında sadece 2.3 puanlık fark gösteriyor, yani modelleri sıralamıyor.
5. **Ölçtüğünü optimize edersen ölçü bozulur** (Goodhart). Reward olan metrikler ile bağımsız kontrol metriklerini ayır.

---

## Özet: bizim metrikler ve dayandıkları kavramlar

| Metrik (`metrics.json`) | Kavram | Bölüm |
|---|---|---|
| `json_validity` | Format kontrolü | — |
| `abstention_acc`, `false_refusal_rate`, `hallucinated_answer_rate` | SQuAD 2.0 abstention, accuracy | 1, 3 |
| `citation_p`, `citation_r`, `citation_f1`, `citation_f1_lenient` | Precision / recall / F1, ALCE | 1, 6 |
| `halluc_citation_rate` | Uydurma kaynak | 6 |
| `key_fact_recall` | Nugget recall | 6 |
| `lang_leak_rate` | Dil saflığı | 6 |
| `answer_correct`, `answer_correct_or_partial` | LLM-as-a-judge | 7 |

## Kaynaklar
- SQuAD: Rajpurkar et al., 2016. SQuAD 2.0: Rajpurkar et al., 2018, *Know What You Don't Know*.
- MNLI: Williams et al., 2018. XNLI: Conneau et al., 2018.
- FEVER: Thorne et al., 2018.
- BLiMP: Warstadt et al., 2020.
- STS-B: Cer et al., 2017 (SemEval).
- ALCE: Gao et al., 2023, *Enabling Large Language Models to Generate Text with Citations*.
- LLM-as-a-judge: Zheng et al., 2023, *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*.
- yoxla: https://github.com/LocalDoc-Azerbaijan/yoxla (README'deki tasarım notları okumaya değer).
