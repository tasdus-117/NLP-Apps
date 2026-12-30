# LAB 04 — Error Analysis (Dữ liệu thực nghiệm thật từ `stanfordnlp/imdb`, 25,000 Test)

Toàn bộ bảng kết quả, ma trận nhầm lẫn (`confusion_matrix.png`), trọng số `clf.coef_[0]`, 3 mẫu dự đoán đúng và 8 mẫu dự đoán sai dưới đây được trích trực tiếp từ tập Test IMDb thật (`25,000` mẫu trong `classification.ipynb` và `results.csv`), làm cơ sở cho phần phân tích định lượng và định tính bên dưới.

## 2. Bảng Kết quả Đầy đủ (`lab04/results.csv`)

| Experiment | Model | Ngram | Stopwords | Vocab | Accuracy | Precision | Recall | Macro-F1 | F1 (Neg) | F1 (Pos) | Vec (s) | Fit (s) | Total (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Exp2_Baseline` | TF-IDF (Uni 10k, neg-safe) + LR | `(1,1)` | `negation_safe` | 10,000 | 0.8806 | 0.8806 | 0.8806 | 0.8806 | 0.8803 | 0.8809 | 3.62 | 0.17 | 3.80 |
| `Exp3_Comparison` | BoW (Uni 10k, neg-safe) + LR | `(1,1)` | `negation_safe` | 10,000 | 0.8496 | 0.8497 | 0.8496 | 0.8495 | 0.8512 | 0.8479 | 3.79 | 0.95 | 4.74 |
| `Exp3_Comparison` | TF-IDF (Uni 10k, neg-safe) + LinearSVC | `(1,1)` | `negation_safe` | 10,000 | 0.8608 | 0.8610 | 0.8608 | 0.8608 | 0.8625 | 0.8591 | 3.62 | 0.39 | 4.01 |
| `Exp3_Comparison` | Avg Word2Vec (dim=100, train-only) + LR | `dense` | `none (kept)` | 29,786 | 0.8324 | 0.8325 | 0.8324 | 0.8324 | 0.8333 | 0.8316 | 34.17 | 0.05 | 34.22 |
| `Exp5a_Uni_NegSafe` | TF-IDF (Uni 20k, neg-safe) + LR | `(1,1)` | `negation_safe` | 20,000 | 0.8808 | 0.8808 | 0.8808 | 0.8808 | 0.8807 | 0.8810 | 3.52 | 0.14 | 3.67 |
| `Exp5b_UniBi_NegSafe` | **TF-IDF (Uni+Bi 20k, neg-safe) + LR** | **`(1,2)`** | **`negation_safe`** | **20,000** | **0.8859** | **0.8859** | **0.8859** | **0.8859** | **0.8856** | **0.8862** | 11.61 | 0.16 | 11.77 |
| `Exp5c_UniBi_English` | TF-IDF (Uni+Bi 20k, english) + LR | `(1,2)` | `english` | 20,000 | 0.8822 | 0.8822 | 0.8822 | 0.8822 | 0.8819 | 0.8825 | 11.70 | 0.27 | 11.97 |

### Confusion Matrices (n = 25,000 Test)
- **Baseline (`Exp2_Baseline`):** `TN = 10,981 (43.92% total | 87.85% row)` | `FP = 1,519 (6.08% total | 12.15% row)` | `FN = 1,466 (5.86% total | 11.73% row)` | `TP = 11,034 (44.14% total | 88.27% row)` — Tổng lỗi: **2,985**.
- **Best Model (`Exp5b_UniBi_NegSafe`):** `TN = 11,038 (44.15% total | 88.30% row)` | `FP = 1,462 (5.85% total | 11.70% row)` | `FN = 1,391 (5.56% total | 11.13% row)` | `TP = 11,109 (44.44% total | 88.87% row)` — Tổng lỗi: **2,853** (giảm 132 lỗi so với Baseline).

### Kiểm chứng thực nghiệm về Phủ định (Exp 4 & Exp 5)
- **Real IMDb Word2Vec (dim=100, train-only):**
  - Cosine similarity(`"this movie is good"`, `"this movie is not good"`) = **`0.9760`** | Avg-W2V + LR `P(Pos)`: `0.9979 -> 0.9608`.
  - Cosine similarity(`"this film is worth watching"`, `"this film is not worth watching"`) = **`0.9842`** | Avg-W2V + LR `P(Pos)`: `0.9996 -> 0.9936`.
- **So sánh `P(Positive)` trên các cấu hình Exp 5 (`max_features = 20,000`):**

| Câu kiểm thử | Uni 20k (`neg-safe`) | Uni+Bi 20k (`neg-safe`) | Uni+Bi 20k (`english`) |
| :--- | :---: | :---: | :---: |
| `"this movie is good"` | 0.8899 | 0.8479 | 0.7830 |
| `"this movie is not good"` | 0.6217 | **0.1641** | 0.7830 |
| `"this film is worth watching"` | 0.7870 | 0.8499 | 0.7948 |
| `"this film is not worth watching"` | 0.6238 | **0.3188** | 0.7948 |

---

## 3. Top 15 Positive & Negative Features (`clf.coef_[0]`)

### Best Model: `TF-IDF (Uni+Bi 20k, negation_safe) + LR` (`intercept b = +0.1535`)

| Rank | Top Positive Feature | Weight ($w_j$) | Top Negative Feature | Weight ($w_j$) |
| :---: | :--- | :---: | :--- | :---: |
| 1 | `great` | +6.7733 | `worst` | -8.5762 |
| 2 | `excellent` | +5.9620 | `bad` | -7.3221 |
| 3 | `best` | +5.0185 | `awful` | -6.3106 |
| 4 | `perfect` | +4.7205 | `boring` | -5.5796 |
| 5 | `wonderful` | +4.7118 | `waste` | -5.5520 |
| 6 | `favorite` | +4.0473 | `poor` | -5.1719 |
| 7 | `amazing` | +4.0305 | `nothing` | -4.7398 |
| 8 | `fun` | +3.7087 | `worse` | -4.6872 |
| 9 | `today` | +3.6692 | `no` | -4.4995 |
| 10 | `loved` | +3.6469 | `terrible` | -4.4820 |
| 11 | `love` | +3.6442 | `poorly` | -4.2023 |
| 12 | `brilliant` | +3.3767 | `dull` | -4.1993 |
| 13 | `enjoyed` | +3.3131 | `unfortunately` | -4.0761 |
| 14 | `beautiful` | +3.3093 | `horrible` | -4.0651 |
| 15 | `superb` | +3.2115 | `disappointment` | -3.8097 |

### Các Negation Bigrams nổi bật (chỉ tồn tại ở `negation_safe`, hoàn toàn vắng mặt ở `english` stopwords)
- **Đảo nghĩa sang Negative:** `not worth` (`-2.8811`), `not good` (`-2.6571`), `not funny` (`-2.2728`), `not recommend` (`-1.6473`), `no sense` (`-1.2588`), `not make` (`-1.1464`), `no real` (`-1.0147`), `no plot` (`-0.9431`), `not recommended` (`-0.9367`), `no good` (`-0.8901`).
- **Phủ định kép / Litotes sang Positive:** `not disappointed` (`+1.3403`), `not like` (`+1.3300`), `not bad` (`+1.1419`), `not seen` (`+1.1156`), `not just` (`+0.9640`), `not perfect` (`+0.9529`).
- **Kiểm tra từ đáng chú ý `'today'`:** trọng số `+3.6933` (Baseline) / `+3.6692` (Best Model); xuất hiện trong **`794`** train reviews Positive so với chỉ **`288`** train reviews Negative (tỷ lệ gần 2.76:1, thường trong ngữ cảnh *"still relevant today"*, *"better than movies today"*).

---

## 4. 3 Mẫu Dự đoán ĐÚNG Thật từ Tập Test IMDb (Best Model)

1. **`test_idx = 3957`** (`words = 68`) | **True:** `0 (Negative)` | **Pred:** `0 (Negative)` | **`P(Pos) = 0.0007`** | `logit = -7.2209 (b = +0.1535)`
   - **Trích đoạn thật:** `"This movie is pathetic in every way possible. Bad acting, horrible script (was there one?), terrible editing, lousy cinematography, cheap humor. Just plain horrible. I had seen 'The Wishmaster' a couple weeks before this movie and I thought it was a dead-ringer for worst movie of the year. Then, I saw 'The Pest' and suddenly 'The Wishmaster' didn't seem so bad at all. Bad Bad Bad. Excruciatingly bad."`
   - **Top +contrib (`tfidf * w`):** `humor (+0.144)`, `seen (+0.143)`, `saw (+0.084)`, `weeks (+0.071)`, `thought (+0.068)`
   - **Top -contrib (`tfidf * w`):** `bad (-2.819)`, `horrible (-0.900)`, `worst (-0.766)`, `terrible (-0.463)`, `pathetic (-0.325)`

2. **`test_idx = 19263`** (`words = 58`) | **True:** `1 (Positive)` | **Pred:** `1 (Positive)` | **`P(Pos) = 0.9957`** | `logit = +5.4432 (b = +0.1535)`
   - **Trích đoạn thật:** `"A beautiful, magical, thought-provoking and heart-warming story. Excellent direction, perfect cast, marvellous script, excellent score, beautifully lit...... need I say more? If you love films that not only make you think but also warm your heart (some that spring to mind are 'Contact', 'Field of Dreams' and 'Groundhog Day') then you're sure to love K-PAX. Most highly recommended."`
   - **Top +contrib (`tfidf * w`):** `excellent (+1.247)`, `heart (+0.573)`, `love (+0.569)`, `perfect (+0.530)`, `highly (+0.361)`
   - **Top -contrib (`tfidf * w`):** `script (-0.344)`, `not make (-0.186)`, `make (-0.140)`, `direction (-0.100)`, `not (-0.095)`

3. **`test_idx = 8943`** (`words = 117`) | **True:** `0 (Negative)` | **Pred:** `0 (Negative)` | **`P(Pos) = 0.0055`** | `logit = -5.1917 (b = +0.1535)`
   - **Trích đoạn thật:** `"Do not see this film. In most cases, such as that of Ju-On and The Grudge, the Japanese film are infinitely better than the American remake. However, this movie was terrible. The ghosts, much like a trick or treater dressed as a sheet ghost moan and wheeze in an attempt to be scary in the absence of good makeup or special effects and the acting is just horrible. The story itself is inconsistent and confusing, not eve..."`
   - **Top +contrib (`tfidf * w`):** `entertaining (+0.278)`, `worth (+0.156)`, `good (+0.116)`, `film (+0.087)`, `things (+0.083)`
   - **Top -contrib (`tfidf * w`):** `waste (-0.548)`, `worse (-0.466)`, `bad (-0.447)`, `terrible (-0.440)`, `horrible (-0.428)`

---

## 5. 8 Mẫu Dự đoán SAI Thật từ Tập Test IMDb (Best Model)

1. **[Short Text] `test_idx = 8658`** (`words = 8`) | **True:** `0 (Negative)` | **Pred:** `1 (Positive)` | **`P(Pos) = 0.8450`** | `logit = +1.6958`
   - **Trích đoạn thật (toàn văn):** `"More suspenseful, more subtle, much, much more disturbing...."`
   - **Top +contrib (`tfidf * w`):** `subtle (+1.183)`, `suspenseful (+0.677)`
   - **Top -contrib (`tfidf * w`):** `disturbing (-0.318)`

2. **[Negation / Litotes — FN] `test_idx = 18096`** (`words = 84`) | **True:** `1 (Positive)` | **Pred:** `0 (Negative)` | **`P(Pos) = 0.1211`** | `logit = -1.9823`
   - **Trích đoạn thật:** `"If you're looking for a not-so-serious mob movie, with a female as the lead, you're in the right place. Pfieffer has acted much better than this. You can see she has matured beyond this picture. When I first picked this movie up, I expected Pfeiffer was poorly miscast, however, she plays her mob wife role to the hilt. Not a bad performance from Baldwin, either. If you don't pay attention to the hair, you might enjoy ..."`
   - **Top +contrib (`tfidf * w`):** `enjoy (+0.351)`, `pay attention (+0.188)`, `not bad (+0.176)`, `performance (+0.158)`, `attention (+0.141)`
   - **Top -contrib (`tfidf * w`):** `poorly (-0.623)`, `bad (-0.567)`, `baldwin (-0.339)`, `miscast (-0.316)`, `don (-0.286)`

3. **[Negation Overwhelmed by Positive Lexicon — FP] `test_idx = 696`** (`words = 130`) | **True:** `0 (Negative)` | **Pred:** `1 (Positive)` | **`P(Pos) = 0.7614`** | `logit = +1.1602`
   - **Trích đoạn thật:** `"OK so it's not great either, but only because of how great Laurel and Hardy have been in the past. If this film received a total overhaul, with picture quality enhanced, add new dubbing to the badly dubbed voices and added a nice unobtrusive background music then this film would truly start to take shape. As it is, it does have it's problems. People do slate it for how old the boys look. Quel surprise! they were in t..."`
   - **Top +contrib (`tfidf * w`):** `great (+0.805)`, `life (+0.171)`, `nice (+0.164)`, `worth (+0.156)`, `surprise (+0.143)`
   - **Top -contrib (`tfidf * w`):** `badly (-0.378)`, `ok (-0.207)`, `total (-0.166)`, `doesn (-0.122)`, `simply (-0.108)`

4. **[Sarcasm / Irony — FP] `test_idx = 7110`** (`words = 114`) | **True:** `0 (Negative)` | **Pred:** `1 (Positive)` | **`P(Pos) = 0.7687`** | `logit = +1.2012`
   - **Trích đoạn thật:** `"This is one entertaining flick. I suggest you rent it, buy a couple quarts of rum, and invite the whole crew over for this one. My favorite parts were.1. the gunfights that were so well choreographed that John Woo himself was jealous, .2. The wonderful special effects .3. the Academy Award winning acting and .4. The fact that every single gangsta in the film seemed to be doing a bad \"Scarface\" impersonation. I mean, ..."`
   - **Top +contrib (`tfidf * w`):** `wonderful (+0.450)`, `favorite (+0.414)`, `entertaining (+0.276)`, `masterpiece (+0.246)`, `master (+0.136)`
   - **Top -contrib (`tfidf * w`):** `bad (-0.443)`, `rent (-0.128)`, `yeah (-0.116)`, `mean (-0.116)`, `acting (-0.115)`

5. **[Mixed Sentiment / "So-Bad-It's-Good" Contrast — FN] `test_idx = 18147`** (`words = 136`) | **True:** `1 (Positive)` | **Pred:** `0 (Negative)` | **`P(Pos) = 0.0379`** | `logit = -3.2330`
   - **Trích đoạn thật:** `"Right, here we go, you have probably read in previous reviews on this film that it is awful, badly acted, avoid at all costs. Well i suppose in some ways this is true, it is fair to say that you couldn't write a spoiler in this comment as there is no plot to spoil. However, there is a fine line between plain awful and absolutely hilarious and believe me this film is the latter. The acting is so bad, the plot so non e..."`
   - **Top +contrib (`tfidf * w`):** `hilarious (+0.242)`, `true (+0.191)`, `ways (+0.161)`, `worth (+0.142)`, `fine (+0.130)`
   - **Top -contrib (`tfidf * w`):** `awful (-1.102)`, `bad (-0.406)`, `avoid (-0.354)`, `badly (-0.343)`, `plot (-0.315)`

6. **[Praise-then-Critique Contrast — FP] `test_idx = 5995`** (`words = 86`) | **True:** `0 (Negative)` | **Pred:** `1 (Positive)` | **`P(Pos) = 0.7942`** | `logit = +1.3507`
   - **Trích đoạn thật:** `"Eddie Murphy put a lot into this movie by directed wrote starred and produced this story about two nighclub owners in the 30s who try to fight mobsters and corrupt cops from taking over their club..a great cast in Murphy Redd Foxx, Richard Pryor, Danny Aiello, Della Reese, and a gorgeous Jasmine Guy that would make it worth seeing on its own..but the story just doesnt hold up interest or give the great cast enough to..."`
   - **Top +contrib (`tfidf * w`):** `great (+0.790)`, `worth (+0.153)`, `worth seeing (+0.141)`, `lot (+0.126)`, `story (+0.123)`
   - **Top -contrib (`tfidf * w`):** `just (-0.132)`, `wrote (-0.130)`, `make (-0.120)`, `guy (-0.093)`, `corrupt (-0.083)`

7. **[Opening Critique -> Later Appreciation — FN] `test_idx = 15074`** (`words = 153`) | **True:** `1 (Positive)` | **Pred:** `0 (Negative)` | **`P(Pos) = 0.0373`** | `logit = -3.2503`
   - **Trích đoạn thật:** `"When the movie first started I thought cheesy. The first ten minutes were really boring. After the slow beginning and some of the soap opera antics, I started liking it. The plot was different than anything I had ever seen. Now, was it a horror? Not really. It shouldn't have been classied as a horror or the producers should have put more money into the movie to make it scary. As it was, the creatures where only there..."`
   - **Top +contrib (`tfidf * w`):** `entertaining (+0.262)`, `hooked (+0.191)`, `different (+0.149)`, `seen (+0.128)`, `time (+0.120)`
   - **Top -contrib (`tfidf * w`):** `money (-0.666)`, `boring (-0.500)`, `bad (-0.421)`, `minutes (-0.263)`, `wonder (-0.260)`

8. **[High-Confidence FP / Ground-Truth Label Noise trong IMDb] `test_idx = 12061`** (`words = 79`) | **True:** `0 (Negative)` | **Pred:** `1 (Positive)` | **`P(Pos) = 0.9710`** | `logit = +3.5124`
   - **Trích đoạn thật (toàn văn):** `"This movie was pure genius. John Waters is brilliant. It is hilarious and I am not sick of it even after seeing it about 20 times since I bought it a few months ago. The acting is great, although Ricki Lake could have been better. And Johnny Depp is magnificent. He is such a beautiful man and a very talented actor. And seeing most of Johnny's movies, this is probably my favorite. I give it 9.5/10. Rent it today!"`
   - **Top +contrib (`tfidf * w`):** `favorite (+0.517)`, `great (+0.497)`, `today (+0.472)`, `brilliant (+0.437)`, `beautiful (+0.371)`
   - **Top -contrib (`tfidf * w`):** `better (-0.186)`, `rent (-0.159)`, `acting (-0.143)`, `actor (-0.124)`, `talented actor (-0.105)`

## Phần tự phân tích của sinh viên
### 1. Nhận xét ảnh hưởng của Representation & Negation Stopwords

- **So sánh các phương pháp biểu diễn văn bản (`BoW` vs `TF-IDF` vs `Avg Word2Vec`) và bộ phân loại (`LR` vs `LinearSVC`):**
  - **BoW (`0.8495` Macro-F1 / `0.8496` Accuracy) vs TF-IDF Baseline (`0.8806` Macro-F1 & Accuracy):** Khi giữ cố định `(1,1)`, `vocab = 10,000`, `negation_safe` và `LogisticRegression`, TF-IDF vượt BoW tới **+0.0311 Macro-F1** (+3.11 điểm phần trăm) đồng thời huấn luyện nhanh hơn đáng kể (`Fit = 0.17s` so với `0.95s`, tổng thời gian `3.80s` so với `4.74s`). Nguyên nhân là BoW chỉ đếm tần suất thô nên dễ bị chi phối bởi các từ xuất hiện lặp lại nhiều lần trong mọi bài review dài (như *movie*, *film*, *character*) và thiếu chuẩn hóa độ dài tài liệu; biên độ giá trị count lớn cũng khiến thuật toán tối ưu của Logistic Regression mất nhiều vòng lặp hơn để hội tụ. Ngược lại, trọng số IDF cùng chuẩn hóa vector L2 của TF-IDF làm nổi bật các tính từ mang sắc thái cảm xúc đặc trưng.
  - **TF-IDF + LinearSVC (`0.8608`) vs TF-IDF + Logistic Regression (`0.8806`):** Trên cùng ma trận đặc trưng TF-IDF `(1,1)` 10k ở cấu hình mặc định `C = 1.0`, Logistic Regression vượt LinearSVC **+0.0198 Macro-F1** và fit nhanh hơn (`0.17s` so với `0.39s`). Ngoài hiệu năng cao hơn, Logistic Regression còn cung cấp xác suất hậu nghiệm $P(\text{Positive} \mid x)$ trực tiếp giúp định lượng độ tự tin của mô hình trên từng mẫu lỗi.
  - **Average Word2Vec (`0.8324` Macro-F1 & Accuracy) vs TF-IDF (`0.8806`):** Dù học biểu diễn dày 100 chiều trên tập Train (`vocab = 29,786`, tốn `34.17s` vector hóa và `34.22s` tổng thời gian — chậm gấp ~9 lần Baseline), Avg Word2Vec đạt kết quả thấp nhất trong cả 7 thử nghiệm (kém TF-IDF Baseline **-0.0482**). Nguyên nhân cốt lõi là phép lấy **trung bình cộng không trọng số** trên toàn bộ các từ của một bài review IMDb vốn khá dài (~226–231 từ): hàng trăm từ trung tính kể cốt truyện và từ chức năng làm loãng hoàn toàn tín hiệu của một vài tính từ cực tính mạnh hoặc từ phủ định. Điều này được chứng minh trực tiếp qua phép đo cosine similarity: `cos("this movie is good", "this movie is not good") = 0.9760` (`P(Pos)` chỉ giảm nhẹ từ `0.9979` xuống `0.9608`) và `cos("this film is worth watching", "this film is not worth watching") = 0.9842` (`P(Pos)` từ `0.9996` xuống `0.9936`).
  - **Tác động của Vocabulary Size, Bigrams và Negation-safe Stopwords (`Exp5a` vs `Exp5b` vs `Exp5c`) đối chiếu với `confusion_matrix.png`:**
    - Tăng gấp đôi kích thước từ vựng Unigram từ `10,000` (`Exp2_Baseline`: `0.8806`) lên `20,000` (`Exp5a_Uni_NegSafe`: `0.8808`) chỉ đem lại mức tăng không đáng kể **+0.0002**, cho thấy tập đặc trưng unigram đã tiệm cận ngưỡng bão hòa.
    - Ngược lại, giữ nguyên `vocab = 20,000` nhưng mở rộng sang `(1,2)` với `negation_safe` (`Exp5b_UniBi_NegSafe`) nâng Accuracy và Macro-F1 lên mức cao nhất **0.8859** (`+0.0051` so với `Exp5a`, `+0.0053` so với Baseline), đánh đổi bằng thời gian vector hóa tăng từ `3.52s` lên `11.61s` (`Total = 11.77s`). Trên `confusion_matrix.png` ($n = 25{,}000$), Best Model giảm tổng số lỗi từ **2,985** xuống **2,853** (**giảm 132 lỗi**): **FP** giảm từ `1,519 (12.15% hàng Negative)` xuống `1,462 (11.70%)` (-57 lỗi) và **FN** giảm từ `1,466 (11.73% hàng Positive)` xuống `1,391 (11.13%)` (-75 lỗi). Tuy vậy, ở cả hai mô hình, số lượng `FP` vẫn cao hơn `FN` (tương ứng `F1_Pos = 0.8862` nhỉnh hơn `F1_Neg = 0.8856` và `intercept b = +0.1535 > 0`), phản ánh xu hướng mô hình tuyến tính dễ nghiêng về Positive khi gặp các từ khen xuất hiện trong ngữ cảnh phủ định, mỉa mai hoặc khen trước chê sau.
    - Khi thay `negation_safe` bằng stopwords `'english'` mặc định của scikit-learn (`Exp5c_UniBi_English`), Macro-F1 tụt từ **0.8859** xuống **0.8822** (`-0.0037`). Nguyên nhân trực tiếp là danh sách `'english'` xóa sạch các từ phủ định (`not`, `no`, `never`, ...), khiến mô hình cho xác suất **giống hệt nhau** giữa câu khẳng định và câu phủ định: `"this movie is good"` và `"this movie is not good"` đều có `P(Pos) = 0.7830` (tương tự cặp `"worth watching"` đều là `0.7948`). Trong khi đó, `negation_safe` đảo xác suất rõ rệt từ `0.8479 -> 0.1641` và `0.8499 -> 0.3188`.

- **Nhận xét về Top Features từ `clf.coef_[0]`, các Negation Bigrams và Spurious Feature (`today`):**
  - **Cực tính từ vựng rõ nét và sự phân tách ở các mẫu dự đoán đúng:** Top 15 positive (`great +6.7733`, `excellent +5.9620`, `best +5.0185`, `perfect +4.7205`, `wonderful +4.7118`, ...) và Top 15 negative (`worst -8.5762`, `bad -7.3221`, `awful -6.3106`, `boring -5.5796`, `waste -5.5520`, ...) phản ánh đúng từ vựng đánh giá phim. Khi bài review diễn đạt cảm xúc trực diện không lắt léo, các trọng số này cộng hưởng mạnh tạo độ tự tin gần tuyệt đối — thể hiện qua 3 mẫu dự đoán đúng thật: `test_idx = 3957` (`P(Pos) = 0.0007`, bị kéo mạnh bởi `bad -2.819`, `horrible -0.900`, `worst -0.766`), `test_idx = 19263` (`P(Pos) = 0.9957`, dẫn đầu bởi `excellent +1.247`, `heart +0.573`, `love +0.569`, `perfect +0.530`), và `test_idx = 8943` (`P(Pos) = 0.0055`, dẫn đầu bởi `waste -0.548`, `worse -0.466`, `bad -0.447`, `terrible -0.440`).
  - **Giá trị hai chiều của Negation Bigrams:** `Exp5b` học được cả nhóm phủ định đảo sang Negative (`not worth -2.8811`, `not good -2.6571`, `not funny -2.2728`, `not recommend -1.6473`, `no sense -1.2588`, `no plot -0.9431`) lẫn nhóm phủ định kép / nói giảm (*litotes*) mang nghĩa Positive (`not disappointed +1.3403`, `not bad +1.1419`, `not perfect +0.9529`). Tuy nhiên, việc xóa stopwords kết hợp trích xuất bigram cũng có thể sinh nhiễu cục bộ: ngay trong mẫu đúng `test_idx = 19263`, cụm *"not only make you think"* sau khi lọc `"only"` đã ghép thành bigram `not make (-0.186)` đóng góp âm nhẹ ngoài ý muốn.
  - **Hiện tượng tương quan giả (Spurious Correlation) với từ `'today'`:** Từ hoàn toàn trung tính về mặt cảm xúc như `today` lại xếp hạng **#9 trong Top Positive Features** với trọng số **`+3.6692`** (cao hơn cả `love +3.6442`, `brilliant +3.3767`, `beautiful +3.3093`). Kiểm tra tập Train cho thấy `today` xuất hiện trong **794** review Positive so với chỉ **288** review Negative (tỷ lệ ~2.76:1), chủ yếu trong các mẫu khen phim có giá trị vượt thời gian (*"still relevant today"*, *"better than movies today"*) hoặc lời khuyên đi xem (*"Rent it today!"* như xuất hiện trong `test_idx = 12061` với đóng góp `+0.472`). Đây là bằng chứng trực quan rằng mô hình tuyến tính học **tương quan thống kê đặc thù của tập Train** chứ không thực sự hiểu ngữ nghĩa từ vựng, tiềm ẩn rủi ro suy giảm hiệu năng khi chuyển sang miền dữ liệu khác.

### 2. Phân tích ≥3 trường hợp dự đoán SAI thật từ bảng trên

1. **`test_idx = 8658` (Short Text / Thiếu ngữ cảnh — False Positive):**
   - **Thông số mẫu:** True `0 (Negative)` | Pred `1 (Positive)` | `P(Pos) = 0.8450`, `logit = +1.6958` | Toàn văn (8 từ): `"More suspenseful, more subtle, much, much more disturbing...."`.
   - **Phân tích nguyên nhân gốc rễ:** Văn bản quá ngắn khiến sau bước loại stopwords và chuẩn hóa TF-IDF L2, chỉ còn lại vài đặc trưng nhưng mỗi đặc trưng mang giá trị TF-IDF rất lớn. Hai tính từ thường gắn với lời khen phim tâm lý/giật gân là `subtle (+1.183)` và `suspenseful (+0.677)` hoàn toàn áp đảo từ mang sắc thái bất an `disturbing (-0.318)`, đẩy logit lên `+1.6958`. Ngoài ra, câu viết dạng so sánh bỏ lửng không có chủ ngữ hay kết luận đánh giá nên chứa độ mơ hồ ngữ cảnh rất cao — mô hình túi từ không có đủ bằng chứng diễn ngôn để suy ra ý chê của người viết.

2. **`test_idx = 18096` (Negation / Litotes — False Negative) và `test_idx = 696` (Negation kết hợp giả định & tham chiếu quá khứ — False Positive):**
   - **`test_idx = 18096`** (`words = 84`, True `1`, Pred `0`, `P(Pos) = 0.1211`, `logit = -1.9823`): Người viết dùng cấu trúc **bác bỏ kỳ vọng ban đầu** (*"When I first picked this movie up, I expected Pfeiffer was poorly miscast, however, she plays her mob wife role to the hilt"*) kết hợp **nói giảm (litotes)** (*"Not a bad performance from Baldwin, either"*). Phân tích đóng góp `tfidf * w` lộ rõ hai hạn chế kinh điển của TF-IDF Uni+Bigram:
     - *Rò rỉ trọng số unigram phủ định:* Dù mô hình đã học và kích hoạt đúng bigram `not bad (+0.176)` (cùng `enjoy +0.351`, `performance +0.158`), biểu diễn `ngram_range=(1,2)` vẫn **đồng thời giữ nguyên unigram `bad (-0.567)`** tách rời từ chính cụm *"Not a bad"*, khiến tổng đóng góp riêng của cụm này vẫn bị âm (`+0.176 - 0.567 = -0.391`).
     - *Không phân biệt phạm vi kỳ vọng và thực tế:* Các từ `poorly (-0.623)` và `miscast (-0.316)` nằm trong mệnh đề giả định ban đầu đã bị phủ định bởi `"however"`, nhưng mô hình cộng trực tiếp chúng vào tổng điểm cùng `baldwin (-0.339)` và `don (-0.286)`, kéo mạnh dự đoán về Negative.
   - **`test_idx = 696`** (`words = 130`, True `0`, Pred `1`, `P(Pos) = 0.7614`, `logit = +1.1602`): Review mở đầu bằng phủ định *"OK so it's not great either, but only because of how great Laurel and Hardy have been in the past"* rồi nêu điều kiện giả định không có thật (*"If this film received a total overhaul... added a nice unobtrusive background music then this film would truly start to take shape"*). Từ `great` xuất hiện hai lần (một lần bị phủ định, một lần để khen tác phẩm cũ trong quá khứ) đóng góp tới `+0.805`, cộng thêm `nice (+0.164)` trong câu điều kiện giả định (*counterfactual*) và `worth (+0.156)`, áp đảo `badly (-0.378)` và `ok (-0.207)`. Điều này cho thấy bigram kề nhau chưa đủ để phân biệt từ khen thuộc về bộ phim đang đánh giá hay thuộc về mệnh đề so sánh/giả định.

3. **`test_idx = 7110` (Sarcasm / Irony — False Positive):**
   - **Thông số mẫu:** True `0 (Negative)` | Pred `1 (Positive)` | `P(Pos) = 0.7687`, `logit = +1.2012` (`words = 114`).
   - **Phân tích nguyên nhân gốc rễ:** Toàn bộ bài review là một chuỗi châm biếm phóng đại: tác giả khuyên người xem *"buy a couple quarts of rum"* để chịu đựng bộ phim, rồi liệt kê mỉa mai *"gunfights that were so well choreographed that John Woo himself was jealous"*, *"wonderful special effects"*, *"Academy Award winning acting"*, trước khi chốt hạ bằng câu lật ngược *"every single gangsta in the film seemed to be doing a bad 'Scarface' impersonation"*. Do TF-IDF + LR chỉ xử lý theo **nghĩa đen bề mặt (literal lexical polarity)** mà không có tri thức nền (*world knowledge*) hay suy luận ngữ dụng (*pragmatics*), các từ khen cường điệu `wonderful (+0.450)`, `favorite (+0.414)`, `entertaining (+0.276)`, `masterpiece (+0.246)`, `master (+0.136)` dễ dàng áp đảo tín hiệu tiêu cực thực sự từ `bad (-0.443)` và `rent (-0.128)`.

4. **`test_idx = 18147` & `test_idx = 5995` (Mixed Sentiment / Discourse Contrast — FN & FP):**
   - **`test_idx = 18147`** (*"So-Bad-It's-Good"*, True `1`, Pred `0`, `P(Pos) = 0.0379`, `logit = -3.2330`): Tác giả thừa nhận hàng loạt điểm yếu kỹ thuật (*"awful, badly acted, avoid at all costs... no plot to spoil... The acting is so bad"*), nhưng xoay trục bằng liên từ tương phản *"However, there is a fine line between plain awful and absolutely hilarious and believe me this film is the latter"*. Vì mô hình tuyến tính chỉ cộng trọng số độc lập theo tần suất mà không hiểu vai trò chốt ý của mệnh đề sau `"However"`, loạt từ tiêu cực `awful (-1.102)`, `bad (-0.406)`, `avoid (-0.354)`, `badly (-0.343)`, `plot (-0.315)` đè bẹp tín hiệu khen thực sự là `hilarious (+0.242)` và `worth (+0.142)`.
   - **`test_idx = 5995`** (*Khen diễn viên, chê kịch bản*, True `0`, Pred `1`, `P(Pos) = 0.7942`, `logit = +1.3507`): Người viết khen dàn sao rất mạnh (*"a great cast... gorgeous Jasmine Guy that would make it worth seeing on its own"*), rồi phủ nhận bộ phim ở vế sau `"..but the story just doesnt hold up interest or give the great cast enough to..."`. Mô hình cộng dồn `great (+0.790)`, `worth (+0.153)`, `worth seeing (+0.141)` mà không nắm bắt được sự chuyển hướng sau `"but"`; đồng thời lỗi viết tắt thiếu dấu nháy `"doesnt"` làm mất kết nối với các mẫu phủ định chuẩn. (Cơ chế tương tự cũng xảy ra theo chiều ngược lại ở `test_idx = 15074` — chê đoạn mở đầu `boring -0.500`, `bad -0.421`, `money -0.666` nhưng càng xem càng thích `entertaining +0.262`, `hooked +0.191`, dẫn tới FN với `P(Pos) = 0.0373`.)

5. **`test_idx = 12061` (Ground-Truth Label Noise trong IMDb — High-Confidence FP):**
   - **Thông số mẫu:** True `0 (Negative)` | Pred `1 (Positive)` | `P(Pos) = 0.9710`, `logit = +3.5124` | Toàn văn (79 từ): *"This movie was pure genius. John Waters is brilliant. It is hilarious and I am not sick of it even after seeing it about 20 times... Johnny Depp is magnificent... probably my favorite. I give it 9.5/10. Rent it today!"*.
   - **Phân tích nguyên nhân gốc rễ:** Xét về nội dung ngôn ngữ, bài viết là một lời khen tuyệt đối (thậm chí tự chấm điểm **9.5/10**), nên dự đoán `Positive` của mô hình với các đóng góp `favorite (+0.517)`, `great (+0.497)`, `today (+0.472)`, `brilliant (+0.437)`, `beautiful (+0.371)` là **hoàn toàn hợp lý**. Sai lệch này không xuất phát từ lỗi của mô hình mà là **nhiễu nhãn gốc (label noise)** tồn tại sẵn trong bộ dữ liệu `stanfordnlp/imdb`. Mẫu này cho thấy trong tập Test thực tế luôn tồn tại một phần sai số bất khả kháng (*irreducible error*), và việc soi các lỗi có độ tự tin rất cao (`P > 0.95`) giúp phân tách rõ đâu là hạn chế thuật toán và đâu là nhiễu dữ liệu.

**Tổng kết hướng cải thiện từ phân tích lỗi:** Mô hình `TF-IDF (Uni+Bi 20k, neg-safe) + LR` hoạt động rất vững trên các review có cực tính từ vựng trực tiếp (`3957`, `19263`, `8943`), nhưng chạm trần xung quanh `0.8859` vì bản chất cộng tuyến tính độc lập không mô hình hóa được cấu trúc diễn ngôn dài (`however`/`but`), phạm vi phủ định kết hợp giả định (`18096`, `696`) và ngữ dụng mỉa mai (`7110`). Để khắc phục nhóm lỗi này một cách căn bản, bước tiếp theo phù hợp là chuyển sang các mô hình biểu diễn ngữ cảnh sâu (như Transformer tinh chỉnh — BERT/RoBERTa/DeBERTa) có cơ chế self-attention nắm bắt quan hệ phụ thuộc tầm xa giữa các mệnh đề.
