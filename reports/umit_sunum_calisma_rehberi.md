# Ümit İçin Sözlü Sunum ve Jüri Savunması Çalışma Rehberi

**Rolün:** Student 1 — Veri Mimarı, Kalite Uzmanı ve **Ekibin Tek Sözlü Sunucusu (16 Puan)**  
**Sunum Dosyası:** `reports/Diabetes_30Gun_Yeniden_Yatis_Sunum.pptx` (20 Slayt, Konuşmacı Notları Dâhil)  
**Hedef Süre:** **13–14 Dakika** (Her slayt ortalama 35–45 saniye + soru-cevap payı)

---

## 1. Zaman Planı ve Akış Stratejisi

| Bölüm | Slaytlar | Süre | Ana Mesaj |
| :--- | :---: | :---: | :--- |
| **Açılış & Veri Tanıtımı** | Slayt 1–3 | ~2,0 dk | Ekip rolleri, klinik problem, UCI ID 296 kaynağı, Min–Max dağılımları |
| **Görsel EDA (Analiz)** | Slayt 4–5 | ~1,5 dk | `1:7,96` dengesizlik, `Accuracy` tuzağı, Scatterplot & klinik risk tırmanışı |
| **Önce → İşlem → Sonra** | Slayt 6–8 | ~2,5 dk | 6 adımlı dönüşüm, Boxplot kırpma kanıtı, Data Leakage kalkanı, MICE zaferi |
| **Sentetik Veri & Kalite** | Slayt 9–10 | ~2,0 dk | SMOTE vs. CTGAN, KS / Wasserstein / Korelasyon farkı, `TSTR vs. TRTR` |
| **Algoritma Mantıkları** | Slayt 11–12 | ~2,0 dk | Perceptron, LightGBM (Optuna) ve TabNet mantığı + Güçlü/Zayıf yönler |
| **Ham vs. İşlenmiş Deney** | Slayt 13–14 | ~1,5 dk | Ham veri vs. Pipeline farkı (91x / 19x Recall sıçraması!) ve 4 zorunlu metrik |
| **Grafikler & Kapanış** | Slayt 15–20 | ~2,5 dk | ROC/PR, Karmaşıklık Matrisleri, TabNet Dikkat Maskeleri, Hibrit hastane önerisi |

---

## 2. Slayt Slayt Anlatım İpuçları (Doğal Konuşma Akışı)

* **Slayt 1 (Kapak):** Kendini, Ertuğrul'u ve Yunus Emre'yi rollerle tanıt. *"Ben projenin veri kalitesi, ön işleme ve sentetik veri süreçlerini yönettim; bugün bütünü sunacağım, ardından Ertuğrul Faz 4, Yunus Emre Faz 5 kodlarını satır satır savunacak."*
* **Slayt 2 (Problem & Şartname):** `30 gün içinde yeniden yatış` neden kritik? Yatak maliyeti + hasta güvenliği. Ham 3 sınıfı (`NO`, `>30`, `<30`) ikili aciliyete (`<30` = Sınıf 1, `%11,16`) indirdik. Sağ tabloda tüm şartname alt sınırlarının fazlasıyla sağlandığını göster.
* **Slayt 3 (Veri Kaynağı & Min–Max):** Kaynağı net söyle: **UCI ML Repository ID 296 (Strack et al., 2014 — 130 ABD hastanesi, 10 yıl, 101.766 kayıt)**. `'None'` tuzağını mutlaka vurgula (`A1Cresult` ve `max_glu_serum`'da `'None'` NaN değildir, "test yapılmadı" demektir). Tabloda uç örnek ver: `num_lab_procedures` 1–132, `num_medications` 1–81, `number_emergency` medyanı 0 ama max 76!
* **Slayt 4 (EDA I — Dengesizlik & Eksik Veri):** *"Herkese 0 diyen boş model %88,84 Accuracy alır ama 11.357 hastanın 0'ını yakalar; bu yüzden Accuracy yasak!"* Sağ tarafta `IDS_mapping.csv`'deki `Not Mapped / NULL` kodlarını da eksik saydığımızı ve `%96,86` boş olan `weight` ile 4 sabit sütunu **yalnız train'e bakarak** elediğimizi vurgula (`47 → 42` özellik).
* **Slayt 5 (EDA II — Scatterplot & Risk Tırmanışı):** Soldaki Scatterplot'ta `time_in_hospital` ile `num_medications` (`r = 0,47`) ilişkisini ama iki sınıfın iç içe geçtiğini göster (*"Doğrusal model tek başına yetmez!"*). Sağda: `number_inpatient = 0` iken `<30g` riski `%8,4`, `5+` iken **`%36,4` (4,3 kat!)**.
* **Slayt 6 (Adım Adım Yolculuk — Önce → İşlem → Sonra):** Hocanın en sevdiği slayt! Tabloyu soldan sağa oku: `101.766×50` → temizlik (`42`) → `80/20 Stratified` + MCAR enjeksiyon (`%2,72 → %6,00 NaN`) → P01–P99 kırpma + MICE (`%0 NaN`) → Target/OHE + StandardScaler (`154 sütun`) → sadece `X_train`'de SMOTE/CTGAN (`144.652` satır; `X_test` %100 gerçek `20.354`).
* **Slayt 7 (Boxplot & Data Leakage):** Kırmızı vs. turkuaz Boxplot'larla `Lab Max 132→85`, `İlaç Max 81→43`, `Acil Max 76→3`, `Yatarak Max 21→6` değişimini göster. *"Satırı silmedik çünkü acile 76 kez gelen hasta en kritik vakadır; kırparak sinyali koruduk."* Sağda 3 maddelik Leakage Kalkanı'nı oku.
* **Slayt 8 (`missingno` & MVI):** Solda eksik veri ısı haritası/dendrogramı, sağda 28.230 test hücresi üzerinde **Simple (`1,0328`) vs. KNN (`0,9899`) vs. MICE (`0,8711`)** kıyaslaması (`%15,7` iyileşme).
* **Slayt 9–10 (Sentetik Veri — SMOTE vs. CTGAN):** İki farklı paradigma: Geometrik (SMOTE, `2,2 sn`) vs. Derin GAN (CTGAN, `291 sn`). En güçlü cümlen: **"`%100` sentetik veriyle eğitilen model (TSTR ROC-AUC `0,6639`), gerçek veriyle eğitilenin (`0,6739`) `%98`ine ulaştı!"** Grafik 2'de yeşil SMOTE'un mavi gerçek eğriye uyumunu, Grafik 3'te 8 sayısal sütunda MAE'nin SMOTE'ta `0,018` (13 sütunda `0,0104`) olduğunu belirt.
* **Slayt 11–12 (Algoritmaların Mantığı — Güçlü/Zayıf):** Formüle boğulma!
  * *Perceptron:* Düz çizgi (hiper-düzlem) çizer; çok hızlı referans ama doğrusal olmayan ilişkide kördür.
  * *LightGBM:* Art arda eklenen 400 karar ağacıyla önceki ağacın hatasını düzeltir; sıralama lideri (`ROC-AUC 0,6725`) ama muhafazakâr (`%28,80 Recall`).
  * *TabNet:* Her adımda (`Step 1–3`) sadece seçili özelliklere dikkat maskesi (`Entmax`) koyan derin tablo ağı; hasta yakalamada şampiyon (`%61,16 Recall`) ama eğitimi daha yavaştır ve daha çok yanlış alarm üretir.
* **Slayt 13 (Ham vs. İşlenmiş Veri Deneyi):** Dürüst ve çarpıcı kanıt!
  * *Perceptron:* Ham veride `0,5029 ROC-AUC` ve `%0,62 Recall` (neredeyse rastgele) → İşlenmiş veride `0,6200 ROC-AUC` ve **`%56,23 Recall` (91 kat artış!)**.
  * *LightGBM:* Ham veride `0,6893 AUC` görünse de (çünkü ham veride `%6` enjekte NaN yok) sınıf dengesizliği nedeniyle neredeyse herkese `0` deyip sadece **`%1,54` hasta yakalıyor** — hastanede işe yaramaz! Pipeline + Optuna ile Macro F1 `0,4857 → 0,5834` (`+9,8 puan`), Recall **`%1,54 → %28,80` (19 kat!)**.
* **Slayt 14–16 (Nihai Metrikler, ROC/PR & Confusion Matrix):** LightGBM genel sıralama ve özgüllük (`%89,09`) lideri; TabNet pozitif yakalama (`%61,16`) lideri. PR-AUC tabanı `%11,16` iken LightGBM `0,2246` (~2x) ve TabNet `0,2008`.
* **Slayt 17–18 (Açıklanabilirlik & Kayıp Eğrisi):** TabNet (`number_inpatient`, `discharge_disposition_id`) ve LightGBM (`diag_1/2/3`, `num_lab_procedures`, `discharge_disposition_id`) aynı klinik sinyallerde buluştu. Kayıp eğrileri `10. epoch`'ta doğrulama kaybı dibine (`0,6368`) ulaşınca Early Stopping ezberlemeyi önledi.
* **Slayt 19–20 (Hastane Önerisi & Kapanış):** İki aşamalı hibrit kullanım: **1. Kapı TabNet (%61,16 tarama) → 2. Kapı LightGBM (sıralama ve kaynak tahsisi)**.

---

## 3. Jüri / Hoca İçin 15 Zor Soru ve Hazır Cevapları

1. **Neden `Accuracy` kullanmadınız?**  
   Verideki sınıflar `1:7,96` oranında dengesiz (`%88,84` vs `%11,16`). Her hastaya `0` diyen hiçbir şey öğrenmemiş bir model bile `%88,84 Accuracy` alır. Bu yüzden şartname gereği yalnızca dengesiz sınıfa duyarlı `Macro F1`, `Weighted F1`, `ROC-AUC` ve `PR-AUC` kullandık.

2. **Ham veride LightGBM neden `0,6893 ROC-AUC` alıp işlenince `0,6725` aldı?** *(En tuzaklı soru!)*  
   İki sebebi var: Birincisi, ham deneydeki ham veri setinde şartnamenin zorunlu kıldığı `%6` MCAR eksik enjeksiyonu henüz yoktu (sadece doğal eksikler vardı). İkincisi ve daha önemlisi, ham LightGBM `0,5` eşiğinde sınıfları ayırt edemeyip neredeyse tüm hastalara `0` dediği için **sadece `%1,54` pozitif hasta** yakalayabildi (`Macro F1 = 0,4857`). Ön işleme + Optuna ağırlıklandırmayla `Macro F1` **`0,5834`'e (+9,8 puan)**, hasta yakalama ise **`%28,80`'e (19 katına)** çıktı!

3. **`None` değerlerini neden eksik (`NaN`) yapmadınız?**  
   Çünkü `A1Cresult` ve `max_glu_serum` sütunlarında `None`, "veri kayıp" değil **"hastaya bu laboratuvar testi yapılmadı"** anlamına gelen anlamlı bir klinik kategoridir; gerçek eksikler sadece `'?'` ile kodlanmıştı (`keep_default_na=False`).

4. **Aykırı değerleri (outlier) neden satır olarak silmediniz de Winsorization (`P01–P99`) yaptınız?**  
   Acil servise 76 kez gelen bir hasta kirli veri değil, en yüksek riskli ağır diyabet hastasıdır; silseydik klinik sinyali kaybederdik. Sadece `X_train`'den öğrendiğimiz `%1–%99` eşiklerine kırparak hem hastayı koruduk hem de doğrusal/derin modellerde gradyan patlamasını önledik.

5. **`weight` sütununu neden sildiniz? `medical_specialty` neden kaldı?**  
   `weight` sütununun `%96,86`'sı boştu (`> %50` eleme eşiğimiz) ve yalnızca `X_train`'e bakarak eledik. `medical_specialty` ise `%49,08` eksikle eşiğin altındaydı ve hangi kliniğin yatırdığı bilgisini taşıdığı için `"Missing"` kategorisiyle korundu.

6. **Veri sızıntısını (Data Leakage) nasıl engellediniz?**  
   `%80 Train / %20 Test` ayrımını daha en başta `clean_records` sonrasında yaptık. Sütun eleme, `P01–P99` kırpma sınırları, `MICE` regresyon katsayıları, `TargetEncoder`, `StandardScaler`, `SMOTE`, `CTGAN` ve `Optuna CV` **yalnızca `X_train` üzerinde** fit edildi; `20.354` satırlık `X_test` son ana kadar %100 gerçek ve dokunulmamış kaldı.

7. **Neden `SimpleImputer` veya `KNNImputer` yerine `MICE` seçtiniz?**  
   Gizlenen `28.230` test hücresi üzerinde `SimpleImputer` `1,0328 RMSE`, `KNNImputer (k=25)` yüksek boyutta mesafe bozulmasıyla `0,9899 RMSE` alırken, özellikler arası korelasyonu iteratif regresyonla kullanan `MICE` hatayı `0,8711 RMSE`'ye (%15,7 iyileşme) düşürdü.

8. **Test verisi de sentetik veri içeriyor mu?**  
   **Kesinlikle hayır.** Sentetik veriler (`SMOTE` ve `CTGAN`) yalnızca eğitim setinin içinden üretildi. Tüm `TSTR` ve nihai model testleri `%100` gerçek `20.354` hasta üzerinde yapıldı.

9. **`SMOTE` istatistiksel testlerde daha iyiyse neden `CTGAN` da kullandınız?**  
   Şartname gereği iki farklı paradigma kıyaslamamız gerekti (geometrik komşuluk vs. derin üretken ağ). SMOTE dağılıma daha sadık (`|ΔCorr| = 0,0104`, 2 sn) ve hızlı; ancak gerçek örnekler arasında interpolasyon yaptığı için gizlilik açısından hassas veride risk taşıyabilir. CTGAN (`291 sn`) gerçek satır kopyalamadan sıfırdan örnek ürettiği için veri paylaşımı/mahremiyet senaryosunda stratejik avantaja sahip.

10. **`TSTR` ne demek ve neden önemli?**  
    *Train on Synthetic, Test on Real* demektir. Gerçek hiçbir hasta görmeden yalnızca sentetik veriyle eğittiğimiz Lojistik Regresyonun gerçek testte `0,6639 ROC-AUC` (`TRTR = 0,6739`'un `%98,5`'i) alması, sentetik verinin sadece gürültü değil gerçek klinik örüntü ürettiğini kanıtlar.

11. **`Perceptron` neden zayıf kaldı, neden projeye koydunuz?**  
    Şartnamenin istediği doğrusal referans (baseline) modeldir. Sadece düz bir hiper-düzlemle ayırdığı için (Slayt 5 Scatterplot'ta gördüğümüz karmaşık etkileşimlerde) `0,6200 ROC-AUC`'da kaldı ve bize ağaç/derin modellerin sağladığı kazancı ölçmek için taban çizgisi verdi.

12. **Neden `XGBoost` yerine `LightGBM` seçip `Optuna` ile ayarladınız?**  
    Aynı `X_train` üzerinde 5-Katlı Stratified CV karşılaştırmasında varsayılan `LightGBM` (`0,7063 ROC-AUC`, `0,2507 PR-AUC`), `XGBoost`'u (`0,7052 ROC-AUC`, `0,2477 PR-AUC`) geçtiği ve histogram bazlı `leaf-wise` büyümesiyle `Optuna` taramasında daha hızlı/verimli yakınsadığı için LightGBM optimize edildi.

13. **`TabNet`'te `Macro F1` LightGBM'den düşükken neden TabNet'i de övdünüz?**  
    Çünkü sağlıkta tek kriter genel F1 değildir! LightGBM `0,5` eşiğinde çok temkinli davranıp dönen hastaların `%71,20`'sini kaçırırken (`Recall %28,80`), TabNet dikkat mekanizması ve dengeli ağırlık kaybıyla 30 gün içinde dönecek hastaların **`%61,16`'sını** yakaladı. Bu yüzden iki aşamalı hibrit mimari önerdik.

14. **`TabNet` neden aynı özelliklere farklı adımlarda bakıyor (`n_steps=3`)?**  
    `Prior scale (gamma=1,3)` parametresi, bir adımda ağırlık verilen özelliğin sonraki adımda tekrar seçilmesini cezalandırır. Böylece `Step 1` ve `Step 3`'te yatış geçmişine (`number_inpatient`), `Step 2`'de ise laboratuvar ve tanılara odaklanır.

15. **Projeyi gerçek bir hastanede canlıya alsanız tek cümlede ne değişirdiniz / geliştirirdiniz?**  
    İki aşamalı (TabNet tarama + LightGBM sıralama) yapıya ek olarak, sınıflandırıcı karar eşiğini (threshold tuning) hastane yatak maliyetine göre `0,5` yerine PR eğrisi üzerinde optimize ederdik.
