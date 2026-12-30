# LAB 02 — Predictions Before Experiment & Post-Experiment Verification

Tài liệu này ghi lại nguyên văn 5 dự đoán trước thực nghiệm từ bản viết tay `23001947_NguyenChiHoangTu_lab02.pdf` (trang 2, Mục 12), bổ sung **Lý do (Reason)** và **Độ tin cậy (Confidence)** cho từng dự đoán, sau đó đối chiếu với số liệu thực nghiệm thật từ `lab02/results.csv`.

---

## 1. Năm dự đoán trước thực nghiệm (Mục 12)

1. **Prediction 1 (Vocabulary size):** *"Không tăng về Vocab."*
   - **Diễn giải:** Kích thước tập từ vựng $|V|$ giữ nguyên không đổi khi chuyển từ mô hình Unigram ($n = 1$) sang Bigram ($n = 2$) và Trigram ($n = 3$).
   - **Reason (Lý do):** Tập từ vựng $V$ được xác định từ tập các token đơn lẻ trên tập Train (sau khi áp ngưỡng tần suất `unk_threshold` và thêm ký hiệu đặc biệt như `<UNK>`, `</s>`). Việc tăng bậc $n$ chỉ thay đổi độ dài ngữ cảnh ghép cặp từ các token sẵn có trong $V$, không tạo ra thêm từ đơn mới.
   - **Confidence (Độ tin cậy):** **High (95%)** — đây là tính chất định nghĩa của tập từ vựng từ đơn trong N-gram LM.

2. **Prediction 2 (Unique n-grams theo `n`):** *"Số các unique n-grams sẽ tăng khi n tăng."*
   - **Reason (Lý do):** Số tổ hợp khả dĩ tăng theo hàm mũ $|V|^n$. Dù ngôn ngữ tự nhiên tuân theo quy tắc cú pháp nên chỉ sử dụng một phần rất nhỏ của không gian $|V|^n$, số lượng cặp 2 từ (bigram) và bộ 3 từ (trigram) riêng biệt xuất hiện trong corpus vẫn lớn hơn rất nhiều so với số từ đơn (unigram), kèm theo tỷ lệ các n-gram chỉ xuất hiện 1 lần (hapax) tăng mạnh.
   - **Confidence (Độ tin cậy):** **High (95%)**.

3. **Prediction 3 (Zero-probability ở Trigram):** *"Mô hình trigram có zero probability cao."*
   - **Reason (Lý do):** Để một trigram $(w_{t-2}, w_{t-1}, w_t)$ có xác suất MLE khác $0$, cả chuỗi 3 từ liên tiếp đó phải từng xuất hiện trong tập Train. Với tập dữ liệu hữu hạn và từ vựng lớn, phần lớn các bộ 3 từ hợp lệ trên tập Val/Test chưa từng xuất hiện khi huấn luyện, nên tỷ lệ n-gram chưa thấy (unseen rate / zero-probability ở MLE) của Trigram sẽ cao hơn nhiều so với Bigram và Unigram.
   - **Confidence (Độ tin cậy):** **High (90%)**.

4. **Prediction 4 (Perplexity của Trigram):** *"Mô hình trigram có perplexity thấp."*
   - **Reason (Lý do):** Theo kỳ vọng ban đầu trước khi phân tách kỹ Train vs Test, Trigram tận dụng ngữ cảnh dài hơn (2 từ trước thay vì 1 từ hoặc 0 từ) nên thu hẹp mạnh tập ứng viên từ tiếp theo, gán xác suất cao hơn cho từ đúng và làm giảm Perplexity — đặc biệt rõ rệt trên tập huấn luyện (hoặc khi dữ liệu đủ lớn và có smoothing tốt). Tuy vậy, trên tập kiểm thử (Test), nếu độ thưa dữ liệu (sparsity) quá cao thì lợi thế này có nguy cơ bị đảo ngược.
   - **Confidence (Độ tin cậy):** **Medium (60%)** — tin cậy cao đối với **Train PPL** (trên MLE/Add-$k$ nhỏ), nhưng thận trọng đối với **Test PPL** do rủi ro data sparsity và over-smoothing.

5. **Prediction 5 (Trigram vs Bigram trên corpus hữu hạn):** *"Corpus nhỏ chưa chắc trigram tốt hơn bigram."*
   - **Reason (Lý do):** Khi kích thước corpus bị giới hạn so với không gian tổ hợp $|V|^3$, Trigram rất dễ overfitting (nhớ vẹt cụm từ trên Train) trong khi gặp tỷ lệ lớn unseen trigram và unseen context trên Test. Với các phương pháp smoothing cơ bản như Laplace hoặc Add-$k$ phẳng (không có backoff/interpolation), ước lượng tần suất của Bigram dày đặc và ổn định hơn nên Bigram hoàn toàn có thể đạt Test Perplexity thấp hơn Trigram.
   - **Confidence (Độ tin cậy):** **High (85%)**.

---

## 2. Số liệu thực nghiệm thật để đối chiếu (`lab02/results.csv`)

### 2.1. Corpus Statistics (Exp 1)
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

### 2.2. Validation Tuning Summary (Exp 2)

| Model | `k = 0 (MLE)` Val PPL | `k = 1e-4` Val PPL | `k = 1e-3` Val PPL | `k = 1e-2` Val PPL | `k = 0.1` Val PPL | `k = 1.0 (Laplace)` Val PPL | `best_k` (Val) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unigram (`n=1`) | 893.33 | **893.33** | 893.33 | 893.34 | 893.40 | 894.52 | `0.0001` |
| Bigram (`n=2`) | inf | 509.74 | **406.05** | 411.22 | 625.96 | 1,548.23 | `0.001` |
| Trigram (`n=3`) | inf | 2,050.46 | **1,669.51** | 2,176.58 | 4,280.14 | 10,116.48 | `0.001` |

### 2.3. Full Perplexity & Unseen Rates (Exp 3 — `results.csv`)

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

## 3. Đối chiếu sau thực nghiệm

### Bảng tổng hợp kiểm chứng 5 dự đoán

| # | Dự đoán ban đầu (PDF) | Bằng chứng thực nghiệm (`results.csv` & Exp 1–3) | Kết luận |
| :---: | --- | --- | :---: |
| **1** | Không tăng về Vocab | Cả $n = 1, 2, 3$ dùng chung Train Vocabulary $|V| = 45,316$ (`80,338` raw unique tokens toàn corpus). | **Đúng** |
| **2** | Số unique n-grams tăng khi $n$ tăng | Unique n-grams: `80,338` (Uni) $\to$ `1,294,611` (Bi) $\to$ `3,171,246` (Tri); Hapax tăng `38.12%` $\to$ `71.44%` $\to$ `85.68%`. | **Đúng** |
| **3** | Mô hình trigram có zero probability cao | `unseen_rate_test`: Unigram `0.0000` $\to$ Bigram `0.1503` $\to$ Trigram `0.4809` (+ `14.89%` unseen context); MLE Test PPL = `inf`. | **Đúng** |
| **4** | Mô hình trigram có perplexity thấp | **Train PPL** thấp nhất ở MLE (`14.52`) và Add-$k$ `0.001` (`54.06`); nhưng **Test PPL** cao nhất ở cả Laplace (`10,102.54`) lẫn Add-$k$ `0.001` (`1,647.44`, kém Bigram `401.68` và cả Unigram `893.17`). | **Đúng một phần** *(chỉ đúng trên Train, sai trên Test)* |
| **5** | Corpus nhỏ chưa chắc trigram tốt hơn bigram | Ngay cả trên 20,000 docs Train (`4.68M` tokens), **Bigram Add-k (`401.68`)** vượt trội **Trigram Add-k (`1,647.44`)** gấp `4.10` lần trên Test. | **Đúng** |

### Phân tích chi tiết từng dự đoán

1. **Prediction 1 — Được xác nhận hoàn toàn:** Tập từ vựng Train cố định ở $|V| = 45,316$ (với `unk_threshold = 2`, bao gồm `<UNK>` và `</s>`) cho cả Unigram, Bigram và Trigram. Thay đổi bậc $n$ không làm thay đổi $|V|$.

2. **Prediction 2 — Được xác nhận hoàn toàn:** Số lượng unique n-grams tăng rất mạnh theo $n$: Bigram (`1,294,611`) gấp **16.11 lần** Unigram (`80,338`), còn Trigram (`3,171,246`) gấp **39.47 lần** Unigram. Song song đó, tỷ lệ hapax (`freq = 1`) tăng từ `38.12%` lên `71.44%` và đạt tới **`85.68%`** ở Trigram — bằng chứng định lượng rõ rệt cho hiện tượng data sparsity khi tăng bậc $n$.

3. **Prediction 3 — Được xác nhận hoàn toàn:** Trên tập Test (`579,178` tokens), tỷ lệ n-gram chưa từng thấy trong Train (`unseen_rate_test`) ở Trigram lên tới **`48.09%`** (gần một nửa số trigram ở Test chưa từng gặp khi huấn luyện), gấp hơn 3 lần Bigram (`15.03%`). Riêng ở Unigram, nhờ ánh xạ từ hiếm/OOV về `<UNK>` (`unk_threshold = 2`), `unseen_rate_test = 0.0000` nên Unigram MLE vẫn cho Test PPL hữu hạn (`893.17`), trong khi Bigram MLE và Trigram MLE đều bị xác suất bằng $0$ và cho `Val/Test PPL = inf`.

4. **Prediction 4 — Chỉ đúng trên tập Train (MLE & Add-$k$ nhỏ), SAI trên tập Test và với Laplace (`k = 1.0`):**
   - **Phân biệt Train PPL vs Test PPL:** Trên tập Train, Trigram thực sự có Perplexity thấp nhất khi không bị over-smooth: với MLE, Train PPL giảm mạnh từ `926.40` (Unigram) $\to$ `112.62` (Bigram) $\to$ **`14.52`** (Trigram); với Add-$k$ tối ưu trên Validation (`k = 0.001`), Train PPL cũng giảm từ `926.40` $\to$ `131.74` $\to$ **`54.06`**. Tuy nhiên, trên tập Test chưa thấy, Trigram bị tổng quát hóa kém nghiêm trọng: Train PPL = `54.06` nhưng Test PPL vọt lên **`1,647.44`** (gấp `30.47` lần Train PPL), cao hơn cả Bigram (`401.68`) lẫn Unigram (`893.17`).
   - **Phân biệt Laplace (`k = 1.0`) vs Add-$k$ (`best_k = 0.001`):** Với Laplace `k = 1.0`, do mẫu số bị cộng thêm `|V| = 45,316` quá lớn so với tần suất của hầu hết ngữ cảnh Trigram, ngay cả **Train PPL** của Trigram cũng bị đẩy lên `6,807.79` và **Test PPL** vọt lên `10,102.54`. Tinh chỉnh $k$ xuống `0.001` giúp giảm Trigram Test PPL đi **6.13 lần** (từ `10,102.54` xuống `1,647.44`) và Bigram Test PPL đi **3.84 lần** (từ `1,541.35` xuống `401.68`), nhưng vẫn chưa đủ để Trigram vượt qua Bigram do thiếu cơ chế backoff/interpolation cho `14.89%` unseen bigram context.
   - **Rút kinh nghiệm:** Phát biểu ban đầu ở Mục 12 chưa tách rõ Train và Test; thực nghiệm cho thấy mô hình bậc cao chỉ luôn có PPL thấp hơn trên tập huấn luyện, còn trên tập kiểm thử thì phụ thuộc quyết định vào độ thưa dữ liệu và phương pháp làm mịn.

5. **Prediction 5 — Được xác nhận mạnh mẽ:** Không chỉ trên corpus nhỏ, mà ngay trên tập huấn luyện IMDb khá lớn (`20,000` bài đánh giá, `4,681,614` tokens), **Bigram Add-k (`k = 0.001`, Test PPL = `401.68`)** vẫn vượt trội hoàn toàn so với **Trigram Add-k (`k = 0.001`, Test PPL = `1,647.44`)** và cả Unigram (`893.17`). Với smoothing Add-$k$ phẳng, bậc $n = 2$ đạt điểm cân bằng tốt nhất giữa thông tin ngữ cảnh và độ tin cậy của ước lượng thống kê.
