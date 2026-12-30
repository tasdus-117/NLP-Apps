# LAB 02 — Error Analysis (Dữ liệu thực nghiệm thật từ `stanfordnlp/imdb`)

Báo cáo phân tích lỗi dự đoán dựa trên dữ liệu thực nghiệm trích trực tiếp từ các mô hình N-gram đã huấn luyện trên 25,000 bài đánh giá phim `stanfordnlp/imdb` (`ngram_lm.py` + `experiments.ipynb`).

## 1. Bảng kết quả thực nghiệm thật (`lab02/results.csv`)

### 1.1. Corpus Statistics (Exp 1)
- Dataset: `stanfordnlp/imdb` (`train` split, 25,000 docs)
- Split (document-level, `seed=42`):
  - Train (80%): `20,000` docs | `273,285` sentences | `4,681,614` tokens
  - Validation (10%): `2,500` docs | `34,578` sentences | `587,267` tokens
  - Test (10%): `2,500` docs | `33,775` sentences | `579,178` tokens
  - Total: `25,000` docs | `341,638` sentences | `5,848,059` tokens | `80,338` raw unique tokens
- Train Vocabulary (`unk_threshold = 2`, gồm `<UNK>` và `</s>`): `45,316`

| Model | Total Occurrences | Unique n-grams | Hapax (`freq = 1`) | Hapax (%) |
| --- | ---: | ---: | ---: | ---: |
| Unigram | 5,848,059 | 80,338 | 30,627 | 38.12% |
| Bigram | 5,506,421 | 1,294,611 | 924,830 | 71.44% |
| Trigram | 5,174,062 | 3,171,246 | 2,717,186 | 85.68% |

### 1.2. Validation Tuning Summary (Exp 2)

| Model | `k = 0 (MLE)` Val PPL | `k = 1e-4` Val PPL | `k = 1e-3` Val PPL | `k = 1e-2` Val PPL | `k = 0.1` Val PPL | `k = 1.0 (Laplace)` Val PPL | `best_k` (Val) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unigram (`n=1`) | 893.33 | **893.33** | 893.33 | 893.34 | 893.40 | 894.52 | `0.0001` |
| Bigram (`n=2`) | inf | 509.74 | **406.05** | 411.22 | 625.96 | 1,548.23 | `0.001` |
| Trigram (`n=3`) | inf | 2,050.46 | **1,669.51** | 2,176.58 | 4,280.14 | 10,116.48 | `0.001` |

### 1.3. Full Perplexity & Unseen Rates (Exp 3 — `results.csv`)

```csv
model,n,smoothing,k,train_ppl,val_ppl,test_ppl,unseen_rate_test
Unigram,1,MLE,0.0,926.4,893.33,893.17,0.0
Unigram,1,Laplace,1.0,927.09,894.52,894.33,0.0
Unigram,1,Add-k (Val-tuned),0.0001,926.4,893.33,893.17,0.0
Bigram,2,MLE,0.0,112.62,inf,inf,0.1503
Bigram,2,Laplace,1.0,1347.32,1548.23,1541.35,0.1503
Bigram,2,Add-k (Val-tuned),0.001,131.74,406.05,401.68,0.1503
Trigram,3,MLE,0.0,14.52,inf,inf,0.4809
Trigram,3,Laplace,1.0,6807.79,10116.48,10102.54,0.4809
Trigram,3,Add-k (Val-tuned),0.001,54.06,1669.51,1647.44,0.4809
```

- Unseen context rate trên Test: Unigram `0.0000` | Bigram `0.0000` | Trigram `0.1489` (14.89% bigram contexts ở Test chưa từng xuất hiện trên Train).

---

## 2. Dữ liệu thật cho `error_analysis.md` (Trích từ tập Test, mô hình Trigram `best_k=0.001` & Laplace `k=1.0`)

Độ chính xác trên mẫu 200 vị trí ngẫu nhiên (`seed=42`) thuộc tập Test:
- Bigram (`best_k=0.001`): Top-1 = `13.0%` (26/200), Top-5 = `30.5%` (61/200)
- Trigram (`best_k=0.001`): Top-1 = `16.0%` (32/200), Top-5 = `33.5%` (67/200)

### 2.1. 5 trường hợp dự đoán ĐÚNG thật từ tập Test

1. **Case C1 (`test_sent[11]`):**
   - **Câu gốc (Test):** `there's absolutely nothing in the way of a plot that you might miss if you were otherwise preoccupied`
   - **Context (Trigram):** `"a plot"` (số lần xuất hiện trên Train: `299`)
   - **Actual next word:** `"that"` (`in_vocab=True`)
   - **Predicted Top-1:** `"that"`
   - **Xác suất:** `P_addk(k=0.001) = 0.130697` | `P_laplace(k=1.0) = 0.001008`
   - **Top-5 (Add-k):** `that (0.13070), to (0.07261), and (0.06099), but (0.03485), device (0.03485)`

2. **Case C2 (`test_sent[28]`):**
   - **Câu gốc (Test):** `the movie won grand jury prize at the sundance film festival`
   - **Context (Trigram):** `"grand jury"` (số lần xuất hiện trên Train: `3`)
   - **Actual next word:** `"prize"` (`in_vocab=True`)
   - **Predicted Top-1:** `"prize"`
   - **Xác suất:** `P_addk(k=0.001) = 0.062112` | `P_laplace(k=1.0) = 0.000088`
   - **Top-5 (Add-k):** `prize (0.06211), 0 (0.00002), 00 (0.00002), 000 (0.00002), 00001 (0.00002)`

3. **Case C3 (`test_sent[30]`):**
   - **Câu gốc (Test):** `i appreciate this type of movie because it does not carry the hollywood baggage`
   - **Context (Trigram):** `"movie because"` (số lần xuất hiện trên Train: `218`)
   - **Actual next word:** `"it"` (`in_vocab=True`)
   - **Predicted Top-1:** `"it"`
   - **Xác suất:** `P_addk(k=0.001) = 0.250653` | `P_laplace(k=1.0) = 0.001471`
   - **Top-5 (Add-k):** `it (0.25065), i (0.11014), of (0.08735), it's (0.04558), the (0.04558)`

4. **Case C4 (`test_sent[35]`):**
   - **Câu gốc (Test):** `the only thing i am not sure about is the title`
   - **Context (Trigram):** `"i am"` (số lần xuất hiện trên Train: `1,991`)
   - **Actual next word:** `"not"` (`in_vocab=True`)
   - **Predicted Top-1:** `"not"`
   - **Xác suất:** `P_addk(k=0.001) = 0.142906` | `P_laplace(k=1.0) = 0.006172`
   - **Top-5 (Add-k):** `not (0.14291), a (0.12081), sure (0.04518), glad (0.02603), so (0.02357)`

5. **Case C5 (`test_sent[61]`):**
   - **Câu gốc (Test):** `what i found more interesting was the depiction of the foster family system`
   - **Context (Trigram):** `"interesting was"` (số lần xuất hiện trên Train: `9`)
   - **Actual next word:** `"the"` (`in_vocab=True`)
   - **Predicted Top-1:** `"the"`
   - **Xác suất:** `P_addk(k=0.001) = 0.073662` | `P_laplace(k=1.0) = 0.000110`
   - **Top-5 (Add-k):** `the (0.07366), going (0.01843), happening (0.01843), how (0.01843), that (0.01843)`

### 2.2. 5 trường hợp dự đoán SAI thật từ tập Test

1. **Case E1 (`test_sent[77]`) — OOV target word (`homerun` không thuộc vocab Train):**
   - **Câu gốc (Test):** `incredibly different if he hit a homerun at a key baseball game`
   - **Context (Trigram):** `"hit a"` (số lần xuất hiện trên Train: `29`)
   - **Actual next word:** `"homerun"` (`in_vocab=False`, ánh xạ về `<UNK>`)
   - **Predicted Top-1:** `"deer"`
   - **Xác suất:** `P_addk(top1) = 0.053838`, `P_addk(actual→<UNK>) = 0.013470` | `P_laplace(top1) = 0.000110`, `P_laplace(actual→<UNK>) = 0.000044`
   - **Top-5 (Add-k):** `deer (0.05384), home (0.02693), parked (0.02693), bridge (0.01347), buck (0.01347)`

2. **Case E2 (`test_sent[80]`) — Unseen Trigram Context (`train_count = 0`):**
   - **Câu gốc (Test):** `mike larry gets his wish yet soon realizes that his new life`
   - **Context (Trigram):** `"wish yet"` (số lần xuất hiện trên Train: `0`)
   - **Actual next word:** `"soon"` (`in_vocab=True`)
   - **Predicted Top-1:** `"0"` (mọi từ đều có xác suất đều `1 / 45316 = 0.000022`, tie-break theo thứ tự từ điển)
   - **Xác suất:** `P_addk(top1) = 0.000022`, `P_addk(actual) = 0.000022` | `P_laplace(top1) = 0.000022`, `P_laplace(actual) = 0.000022`
   - **Top-5 (Add-k):** `0 (0.00002), 00 (0.00002), 000 (0.00002), 00001 (0.00002), 001 (0.00002)`

3. **Case E3 (`test_sent[81]`) — Context phổ biến nhưng Trigram mục tiêu chưa xuất hiện (Data sparsity / thiếu ngữ cảnh dài):**
   - **Câu gốc (Test):** `isn't exactly as he hoped it would be`
   - **Context (Trigram):** `"as he"` (số lần xuất hiện trên Train: `811`)
   - **Actual next word:** `"hoped"` (`in_vocab=True`)
   - **Predicted Top-1:** `"is"`
   - **Xác suất:** `P_addk(top1) = 0.117948`, `P_addk(actual) = 0.000001` | `P_laplace(top1) = 0.002211`, `P_laplace(actual) = 0.000022`
   - **Top-5 (Add-k):** `is (0.11795), was (0.05606), does (0.03270), has (0.02803), did (0.02336)`

4. **Case E4 (`test_sent[82]`) — Cạnh tranh cú pháp (`actual` đứng #2 trong Top-5):**
   - **Câu gốc (Test):** `i must say this movie really impressed me`
   - **Context (Trigram):** `"say this"` (số lần xuất hiện trên Train: `186`)
   - **Actual next word:** `"movie"` (`in_vocab=True`)
   - **Predicted Top-1:** `"is"`
   - **Xác suất:** `P_addk(top1) = 0.190220`, `P_addk(actual) = 0.134020` | `P_laplace(top1) = 0.000989`, `P_laplace(actual) = 0.000703`
   - **Top-5 (Add-k):** `is (0.19022), movie (0.13402), film (0.06053), because (0.04324), was (0.04324)`

5. **Case E5 (`test_sent[84]`) — Cạnh tranh cấu trúc diễn đạt (`actual` đứng #5 trong Top-5):**
   - **Câu gốc (Test):** `it mixed and i must say the concept is really interesting and`
   - **Context (Trigram):** `"must say"` (số lần xuất hiện trên Train: `163`)
   - **Actual next word:** `"the"` (`in_vocab=True`)
   - **Predicted Top-1:** `"that"`
   - **Xác suất:** `P_addk(top1) = 0.288029`, `P_addk(actual) = 0.043208` | `P_laplace(top1) = 0.001341`, `P_laplace(actual) = 0.000220`
   - **Top-5 (Add-k):** `that (0.28803), i (0.09121), this (0.06241), it (0.04801), the (0.04321)`

---

## 3. Dữ liệu thật Application 2 — Continuation Ranking (Total vs Length-Normalized Log Prob)

Ví dụ tiêu biểu minh họa tác động chuẩn hóa độ dài (`avg_log_prob` vs `total_log_prob`):
- **Prefix (`Example 2`):** `"an hour and"`
  - Bigram (`k=0.001`):
    - True continuation (`"forty five minutes is not enough time for this cause"`, 11 tokens): `total_log_prob = -50.9045` (rank 2), `avg_log_prob = -4.6277` (**rank 1**)
    - Short truncated (`"forty five"`, 3 tokens): `total_log_prob = -16.3729` (rank 1), `avg_log_prob = -5.4576` (**rank 2**)
    - Shuffled (`"this five enough time cause for is minutes not forty"`, 11 tokens): `total_log_prob = -102.0522` (rank 3), `avg_log_prob = -9.2775` (**rank 3**)
  - Trigram (`k=0.001`):
    - True continuation (11 tokens): `total_log_prob = -59.9532` (rank 2), `avg_log_prob = -5.4503` (**rank 1**)
    - Short truncated (3 tokens): `total_log_prob = -17.6591` (rank 1), `avg_log_prob = -5.8864` (**rank 2**)
    - Shuffled (11 tokens): `total_log_prob = -123.9109` (rank 3), `avg_log_prob = -11.2646` (**rank 3**)

---

## Phân tích nguyên nhân của sinh viên

### 1. Phân tích các trường hợp dự đoán ĐÚNG

- **Trường hợp 1 — Case C3 (`test_sent[30]`): `"movie because"` $\to$ `"it"`**
  - **Bằng chứng:** Ngữ cảnh `"movie because"` xuất hiện `218` lần trong tập Train; mô hình Trigram (`k = 0.001`) chọn đúng Top-1 `"it"` với xác suất `0.250653`, bỏ xa các ứng viên tiếp theo là `"i"` (`0.11014`) và `"of"` (`0.08735`).
  - **Nguyên nhân:** Đây là mẫu cú pháp–miền dữ liệu rất đặc trưng của bài đánh giá phim IMDb: người viết nhắc tới `"movie"` rồi dùng liên từ `"because"` để giải thích lý do, nên chủ ngữ tự nhiên nhất của mệnh đề nguyên nhân là đại từ quy chiếu số ít `"it"`. Vì cả hai điều kiện cùng hội tụ — tần suất ngữ cảnh đủ dày (`218` lượt) và ràng buộc cú pháp mạnh nằm gọn trong cửa sổ 2 từ — mô hình Trigram ước lượng xác suất rất sắc nét. So với Laplace (`P_laplace = 0.001471`), Add-$k$ với `k = 0.001` giữ lượng cộng thêm ở mẫu số nhỏ (`k|V| = 45.316` thay vì `45,316`), nhờ đó xác suất đúng không bị san phẳng.

- **Trường hợp 2 — Case C2 (`test_sent[28]`): `"grand jury"` $\to$ `"prize"`**
  - **Bằng chứng:** Dù ngữ cảnh `"grand jury"` chỉ xuất hiện đúng `3` lần trong tập Train, Trigram vẫn dự đoán chính xác Top-1 `"prize"` với `P_addk = 0.062112`, trong khi 4 vị trí còn lại trong Top-5 đều rơi xuống mức sàn làm mịn `0.00002` (`0`, `00`, `000`, `00001`).
  - **Nguyên nhân:** `"grand jury prize"` là một cụm từ cố định (collocation / tên giải thưởng điện ảnh quen thuộc, xuất hiện ngay trước cụm `"at the sundance film festival"`). Dù số lần xuất hiện trên Train rất nhỏ (`3`), phân bố từ theo sau lại tập trung tuyệt đối vào duy nhất `"prize"`, nên xác suất của `"prize"` vẫn vượt trội hơn hẳn mọi từ chưa thấy khác. Trường hợp này thể hiện thế mạnh rõ nhất của Trigram trong việc ghi nhớ các cụm 3 từ cố định; đồng thời cho thấy Laplace (`k = 1.0`) làm loãng xác suất từ `0.062112` xuống còn `0.000088` (gần bằng mức đều `1/45316 ≈ 0.000022`), lý giải vì sao Trigram Laplace có Test PPL tới `10,102.54`.

- **Trường hợp 3 — Case C4 (`test_sent[35]`): `"i am"` $\to$ `"not"`**
  - **Bằng chứng:** Ngữ cảnh `"i am"` xuất hiện rất dày trên Train (`1,991` lần); từ thật `"not"` đạt Top-1 với `P_addk = 0.142906`, dẫn trước `"a"` (`0.12081`) và `"sure"` (`0.04518`).
  - **Nguyên nhân:** Trong văn phong nhận xét cá nhân trên IMDb, mẫu câu ngôi thứ nhất dạng phủ định (`"i am not sure"`, `"i am not a fan"`, ...) có tần suất rất cao. Nhờ mẫu thống kê lớn (`1,991` lượt), ước lượng tần suất của Trigram ổn định, ít bị nhiễu bởi phần cộng thêm `k|V| = 45.316`, giúp dự đoán đúng từ phủ định `"not"` ngay tại Top-1.

### 2. Phân tích các trường hợp dự đoán SAI

- **Trường hợp 1 — Case E1 (`test_sent[77]`): OOV target word (`"hit a"` $\to$ `"homerun"`, dự đoán `"deer"`)**
  - **Bằng chứng:** Ngữ cảnh `"hit a"` xuất hiện `29` lần trên Train; từ đích `"homerun"` không nằm trong từ vựng (`in_vocab=False`, bị ánh xạ về `<UNK>` với `P_addk = 0.013470`), còn mô hình dự đoán Top-1 `"deer"` (`0.053838`) và Top-2 `"home"` (`0.02693`).
  - **Nguyên nhân:** Lỗi bắt nguồn từ hai cơ chế kết hợp:
    1. **Ngoài từ vựng (OOV) & biến thể chính tả:** Từ `"homerun"` viết liền có tần suất nhỏ hơn `unk_threshold = 2` trên Train nên bị quy về `<UNK>`, khiến mô hình từ cấp độ từ không thể sinh đúng chuỗi `"homerun"` — dù dạng viết tách `"home [run]"` thực tế đã được mô hình xếp ngay ở Top-2 (`"home": 0.02693`).
    2. **Thiên lệch miền và thiếu ngữ cảnh ngoài cửa sổ 2 từ:** Với 29 lần xuất hiện của `"hit a"` trong các bài review phim, các ngữ cảnh tai nạn giao thông (`"hit a deer"`, `"hit a parked [car]"`) phổ biến hơn ngữ cảnh bóng chày (`"at a key baseball game"` nằm ở vế sau, ngoài tầm nhìn của Trigram).

- **Trường hợp 2 — Case E2 (`test_sent[80]`): Unseen Trigram Context & thiếu Backoff (`"wish yet"` $\to$ `"soon"`, dự đoán `"0"`)**
  - **Bằng chứng:** Context `"wish yet"` có `train_count = 0`; mọi từ trong `45,316` từ vựng đều nhận cùng một xác suất `1 / 45316 = 0.000022` ở cả Add-$k$ (`k = 0.001`) lẫn Laplace (`k = 1.0`), dẫn tới việc cơ chế phá hòa theo thứ tự từ điển chọn các token số `"0", "00", "000", ...`.
  - **Nguyên nhân:** Đây là hệ quả trực tiếp của tỷ lệ `unseen_context_rate = 14.89%` ở Trigram trên tập Test. Do Add-$k$ smoothing phẳng tính $P(w \mid h) = \frac{0 + k}{0 + k|V|} = \frac{1}{|V|}$ khi $C(h) = 0$ mà **không có cơ chế backoff/interpolation** lùi về Bigram $P(w \mid \text{"yet"})$ hay Unigram $P(w)$, mô hình hoàn toàn mất tín hiệu ngôn ngữ khi gặp ngữ cảnh mới và rơi về đoán đều vô nghĩa. Chính các vị trí có xác suất sàn `0.000022` như Case E2 đã kéo mạnh Test PPL của Trigram lên `1,647.44`.

- **Trường hợp 3 — Case E3 (`test_sent[81]`): Data sparsity & thiếu ngữ cảnh xa (`"as he"` $\to$ `"hoped"`, dự đoán `"is"`)**
  - **Bằng chứng:** Context `"as he"` rất phổ biến trên Train (`811` lần), nhưng từ thật `"hoped"` chỉ nhận `P_addk = 0.000001` (tương ứng `count("as he hoped") = 0` trong Train), trong khi Top-5 toàn là các trợ động từ chung chung (`is: 0.11795`, `was: 0.05606`, `does: 0.03270`, `has: 0.02803`, `did: 0.02336`).
  - **Nguyên nhân:** Dù ngữ cảnh `"as he"` rất dày dữ liệu, tổ hợp cụ thể `"as he hoped"` lại vắng mặt trong Train (góp phần tạo nên `unseen_rate_test = 48.09%`). Hơn nữa, vì giả định Markov bậc 2 chỉ xét `"as he"` mà bỏ qua cụm `"isn't exactly"` đứng ngay phía trước, mô hình không nắm bắt được sắc thái so sánh kỳ vọng (`isn't exactly as he hoped/expected`), nên chỉ chọn động từ xuất hiện nhiều nhất sau `"as he"` là `"is"`.

- **Trường hợp 4 — Case E4 (`test_sent[82]`): Cạnh tranh cú pháp hợp lệ (`"say this"` $\to$ `"movie"`, dự đoán `"is"`)**
  - **Bằng chứng:** Context `"say this"` xuất hiện `186` lần trên Train; Top-1 là `"is"` (`0.19022`), trong khi từ thật `"movie"` đứng sát ngay vị trí **#2** (`0.13402`), theo sau là từ đồng nghĩa `"film"` ở **#3** (`0.06053`).
  - **Nguyên nhân:** Sau cụm `"i must say this"`, cả hai cấu trúc ngữ pháp đều hoàn toàn tự nhiên trong review phim: `"this"` làm đại từ chủ ngữ (`"say this is ..."`) hoặc `"this"` làm từ hạn định bổ nghĩa cho danh từ (`"say this movie/film ..."`). Mô hình thực tế đã hiểu rất sát ngữ cảnh miền phim ảnh (xếp `"movie"` ở #2 và `"film"` ở #3 — phản ánh lý do Top-5 accuracy của Trigram đạt `33.5%`, hơn gấp đôi Top-1 `16.0%`), nhưng vì ngôn ngữ tự nhiên có nhiều cách tiếp nối hợp lệ từ cùng một tiền tố 2 từ nên Top-1 vẫn bị tính là sai. (Hiện tượng tương tự lặp lại ở Case E5: sau `"must say"`, cấu trúc đầy đủ `"must say that"` có xác suất `0.28803` vượt trội cách lược bỏ `"that"` là `"must say the"` ở vị trí #5 với `0.04321`.)

### 3. Nhận xét Continuation Ranking (Total Log Prob vs Length-Normalized Avg Log Prob)

Từ kết quả thực nghiệm thật ở Mục 3 (prefix `"an hour and"`):

- **Vì sao `total_log_prob` thiên vị chuỗi ngắn:** Với mỗi token $w_t$, vì $P(w_t \mid h_t) \in (0, 1]$ nên $\log P(w_t \mid h_t) \le 0$. Do đó `total_log_prob` là tổng các số âm cộng dồn theo độ dài $N$: chuỗi càng dài thì càng bị cộng thêm nhiều số âm và càng bị thiệt thòi, bất kể nội dung tự nhiên hơn. Cụ thể, chuỗi bị cắt cụt `Short truncated` (`"forty five"`, 3 tokens) chỉ phải cộng 3 số âm nên đạt `total_log_prob = -16.3729` (Bigram) và `-17.6591` (Trigram), xếp **Hạng 1** — đánh bại câu tiếp nối thật đầy đủ 11 tokens (`-50.9045` ở Bigram và `-59.9532` ở Trigram, bị đẩy xuống **Hạng 2**).
- **Cách `avg_log_prob` khắc phục:** Khi chuẩn hóa theo độ dài bằng trung bình log-probability trên mỗi token $\text{avg\_log\_prob} = \frac{1}{N} \sum_{t=1}^{N} \log P(w_t \mid h_t)$ (tương đương $-\ln PP$), ta loại bỏ hoàn toàn thiên lệch độ dài và đánh giá trực tiếp độ tự nhiên trung bình của từng bước chuyển từ. Kết quả xếp hạng được khôi phục chính xác trên cả hai mô hình:
  - **Bigram (`k = 0.001`):** `True continuation` (`-4.6277`, **rank 1**) > `Short truncated` (`-5.4576`, **rank 2**) > `Shuffled` (`-9.2775`, **rank 3**).
  - **Trigram (`k = 0.001`):** `True continuation` (`-5.4503`, **rank 1**) > `Short truncated` (`-5.8864`, **rank 2**) > `Shuffled` (`-11.2646`, **rank 3**).
- **Nhận xét bổ sung:** Chuỗi xáo trộn `Shuffled` (cùng độ dài 11 tokens với câu thật) luôn đứng cuối (**rank 3**) với khoảng cách rất lớn (`-9.2775` ở Bigram và `-11.2646` ở Trigram) vì phá vỡ trật tự cú pháp cục bộ. Điều này xác nhận `avg_log_prob` là thước đo phù hợp để xếp hạng các ứng viên có độ dài khác nhau trong ứng dụng thực tế.
