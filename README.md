# Is Elo Overconfident? — 3.9 Million Lichess Games

**[English](#english) | [Türkçe](#türkçe)**

---

## Program & Portfolio / Program ve Portfolyo

- **Program:** [Probability for AI — Stanford University (2026)](https://pai.stanford.edu/)
- **Portfolio / Diğer Projeler:** [Stanford PAI Portfolio](https://pai.stanford.edu/pai1/portfolio/5tGGP6XNKcehJblhfTGDxWrCBs32)

---

<a id="english"></a>

## English

Final project for Stanford's **Probability for AI** course.

Chess ratings use the Elo formula to turn a rating difference into an expected win probability. Because Lichess uses Glicko-2 rather than classic Elo, this project tests whether Elo's predicted win chances are actually calibrated on **3,889,177** rated standard Lichess games — and builds an interactive React web app to explore the results.

### Key Findings

- **Data:** Rated standard games from the [Lichess Open Database](https://database.lichess.org/) (CC0).
  - **April 2015 (train):** `1,773,537` games (after removing `11,881` abandoned/rules-infraction games)
  - **May 2015 (locked test):** `2,115,640` games (opened once after all modeling choices were finalized)
- **Elo is overconfident:** When the rating gap is `200` points or more, the stronger player scores **4.95 percentage points** less than Elo predicts in April (**4.84 pp** in May).
- **A flatter curve fixes most of the gap:** Modeling White's expected score as a logistic curve `E = 1 / (1 + 10^(-(d + c) / (400 * s)))` (where `d = White − Black`):

| Model | Parameters (fit on April) | Avg. Gap (April) | Avg. Gap (May, locked test) |
| --- | --- | --- | --- |
| **M1:** Plain Elo | `c = 0, s = 1` | 2.95 pp | 2.92 pp |
| **M2:** Elo + White advantage | `c = 11.3, s = 1` | 2.70 pp | 2.65 pp |
| **M3:** White advantage + scale | `c = 14.3, s = 1.276` | **0.33 pp** | **0.41 pp** |

- **Why does this happen?** A simulation adding Normal rating noise (τ points per player) reproduces the observed flatness `s = 1.276` at **τ ≈ 93** rating points and matches the middle of the calibration curve, but fades toward zero at the largest rating gaps — suggesting rating uncertainty is part of the explanation, not the whole story.
- **Match Calculator:** The web app includes an exact (non-simulated) match probability calculator comparing Elo and Model 3 across alternating-color matches.

### Repository Structure

```text
.
├── extract_games.py              # Streams Lichess .pgn.zst dumps into compact .csv.gz files
├── requirements.txt              # Python dependencies
├── analysis/
│   ├── calib.py                  # Shared calibration & summary helpers
│   ├── 01_explore.py             # Exploratory checks on April 2015
│   ├── 02_elo_calibration.py     # Plain Elo calibration (all, no-1500, by speed)
│   ├── 03_fit_white_advantage.py # Maximum-likelihood fits for M1, M2, M3 + bootstrap CIs
│   ├── 04_simulation.py          # Rating-noise simulation (finding tau*)
│   ├── 05_export_site_data.py    # Exports chess_summary.json for the web app
│   └── 06_final_test.py          # One-time evaluation on the locked May 2015 test month
├── results/                      # Summary JSONs, binned CSVs, and calibration plots
└── site/pai-final-project/       # Interactive React + Vite + Recharts web app
```

### Running Locally

**Web app:**
```bash
cd site/pai-final-project
npm install
npm run dev
```

**Python analysis (optional — requires Lichess April/May 2015 `.pgn.zst` files in `raw/`):**
```bash
pip install -r requirements.txt
python extract_games.py raw/lichess_db_standard_rated_2015-04.pgn.zst
python analysis/02_elo_calibration.py
python analysis/03_fit_white_advantage.py
python analysis/04_simulation.py
python analysis/05_export_site_data.py
```

---

<a id="türkçe"></a>

## Türkçe

Stanford **Probability for AI** dersi bitirme projesi.

Satrançta Elo formülü, iki oyuncu arasındaki reyting farkını beklenen kazanma olasılığına çevirir. Lichess klasik Elo yerine Glicko-2 kullandığı için bu projede **3.889.177** dereceli standart Lichess oyunu üzerinde Elo tahminlerinin gerçekten kalibre olup olmadığını test ettim ve sonuçları incelemek için interaktif bir React web uygulaması geliştirdim.

### Temel Bulgular

- **Veri:** [Lichess Açık Veritabanı](https://database.lichess.org/) (CC0) standart dereceli oyunları.
  - **Nisan 2015 (eğitim):** `1.773.537` oyun (`11.881` terk edilmiş / kural ihlali oyunu çıkarıldıktan sonra)
  - **Mayıs 2015 (kilitli test):** `2.115.640` oyun (tüm model kararları kesinleştikten sonra tek seferlik açıldı)
- **Elo aşırı özgüvenli (overconfident):** Reyting farkı `200` puan ve üzerindeyken favori oyuncu, Elo'nun öngördüğünden Nisan'da **4,95 yüzde puan** (Mayıs'ta **4,84 yüzde puan**) daha az kazanıyor.
- **Daha yatık bir eğri hatanın büyük kısmını gideriyor:** Beyaz'ın beklenen skoru `E = 1 / (1 + 10^(-(d + c) / (400 * s)))` (`d = Beyaz − Siyah`) şeklinde modellendiğinde:

| Model | Parametreler (Nisan'da bulundu) | Ort. Sapma (Nisan) | Ort. Sapma (Mayıs, kilitli test) |
| --- | --- | --- | --- |
| **M1:** Düz Elo | `c = 0, s = 1` | 2,95 puan | 2,92 puan |
| **M2:** Elo + Beyaz avantajı | `c = 11.3, s = 1` | 2,70 puan | 2,65 puan |
| **M3:** Beyaz avantajı + ölçek | `c = 14.3, s = 1.276` | **0,33 puan** | **0,41 puan** |

- **Neden böyle oluyor?** Oyuncu başına standart sapması τ olan Normal reyting gürültüsü eklendiğinde **τ ≈ 93** puanlık hata, gözlenen `s = 1.276` yatıklığını ve eğrinin orta bölgesini yakalıyor; ancak uçlardaki büyük farklarda sapma sıfıra yaklaşıyor. Yani reyting belirsizliği cevabın bir parçası ama tek başına tamamı değil.
- **Maç Hesaplayıcı:** Web uygulamasında, renklerin her oyunda değiştiği bir maç için Elo ve Model 3'ün kazanma olasılıklarını tam olasılık hesabıyla karşılaştıran interaktif bir araç yer alıyor.

### Klasör Yapısı

```text
.
├── extract_games.py              # Lichess .pgn.zst dosyalarını akış hâlinde küçük .csv.gz dosyalarına dönüştürür
├── requirements.txt              # Python bağımlılıkları
├── analysis/
│   ├── calib.py                  # Ortak kalibrasyon ve özet yardımcı fonksiyonları
│   ├── 01_explore.py             # Nisan 2015 verisi üzerinde keşif kontrolleri
│   ├── 02_elo_calibration.py     # Düz Elo kalibrasyonu (tüm oyunlar, 1500'süz, hıza göre)
│   ├── 03_fit_white_advantage.py # M1, M2, M3 için maksimum olabilirlik (MLE) uyumu ve bootstrap güven aralıkları
│   ├── 04_simulation.py          # Reyting gürültüsü simülasyonu (tau* hesabı)
│   ├── 05_export_site_data.py    # Web uygulaması için chess_summary.json üretimi
│   └── 06_final_test.py          # Kilitli Mayıs 2015 test ayı üzerinde tek seferlik değerlendirme
├── results/                      # Özet JSON dosyaları, gruplanmış CSV'ler ve kalibrasyon grafikleri
└── site/pai-final-project/       # İnteraktif React + Vite + Recharts web uygulaması
```

### Yerelde Çalıştırma

**Web uygulaması:**
```bash
cd site/pai-final-project
npm install
npm run dev
```

**Python analizi (isteğe bağlı — `raw/` klasöründe Lichess Nisan/Mayıs 2015 `.pgn.zst` dosyaları gerekir):**
```bash
pip install -r requirements.txt
python extract_games.py raw/lichess_db_standard_rated_2015-04.pgn.zst
python analysis/02_elo_calibration.py
python analysis/03_fit_white_advantage.py
python analysis/04_simulation.py
python analysis/05_export_site_data.py
```

---

## Screenshots / Ekran Görüntüleri

<img width="1900" height="252" alt="Ekran görüntüsü 2026-12-21 130813" src="https://github.com/user-attachments/assets/c2ed9123-5c56-420d-a43e-47282ba4d387" />
<img width="1901" height="910" alt="Ekran görüntüsü 2026-12-21 130845" src="https://github.com/user-attachments/assets/4ad5d283-d79e-4b36-94f2-6c9918155b69" />
<img width="1900" height="400" alt="Ekran görüntüsü 2026-12-21 130901" src="https://github.com/user-attachments/assets/ea0594f8-69dc-460a-b333-fcb2b023a43c" />
<img width="1901" height="863" alt="Ekran görüntüsü 2026-12-21 130915" src="https://github.com/user-attachments/assets/ce44e1f6-3e86-4afd-8006-17cc1c1dc456" />
<img width="1900" height="905" alt="Ekran görüntüsü 2026-12-21 130932" src="https://github.com/user-attachments/assets/e05a39a0-999f-41da-a2e4-fe3cdaa336e2" />
<img width="1896" height="860" alt="Ekran görüntüsü 2026-12-21 130955" src="https://github.com/user-attachments/assets/c262d7df-a8df-49ea-bb0b-701ab5aa6a9b" />
<img width="1897" height="608" alt="Ekran görüntüsü 2026-12-21 131046" src="https://github.com/user-attachments/assets/8a6ef323-356b-4a22-9989-7477ee8ef03c" />
<img width="1895" height="902" alt="Ekran görüntüsü 2026-12-21 131107" src="https://github.com/user-attachments/assets/24d77adb-fb7a-4a66-aeb1-222556f16657" />
<img width="1892" height="452" alt="Ekran görüntüsü 2026-12-21 131124" src="https://github.com/user-attachments/assets/c9661762-953c-4c5b-8f57-9afd8a9cecf6" />
