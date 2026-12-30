# Lab 02: N-gram Language Modeling

Thư mục triển khai mô hình ngôn ngữ thống kê N-gram (`n = 1, 2, 3`) bằng Python thuần (không dùng thư viện LM như `nltk.lm` hay `kenlm`), đánh giá trên tập dữ liệu thực tế `stanfordnlp/imdb` với Maximum Likelihood Estimation (MLE) và Add-`k` smoothing (bao gồm Laplace `k = 1.0` và `k` tối ưu trên tập Validation).

---

## 1. Cấu trúc thư mục & Deliverables

| Tệp | Mô tả |
| --- | --- |
| `ngram_lm.py` | Cài đặt thuần Python lớp `NGramLanguageModel` (`fit`, `probability`, `log_probability`, `sentence_log_probability`, `sentence_probability`, `perplexity`, `unseen_ngram_rate`, `next_word_distribution`, `predict_next_word`, `rank_continuations`) và hàm tiền xử lý thống nhất `tokenize_sentences` / `tokenize`, kèm bộ unit/smoke tests trong `__main__`. |
| `experiments.ipynb` | Notebook thực nghiệm đã chạy hoàn chỉnh (0 lỗi): Exp 1 (thống kê corpus & Zipf), Exp 2 (quét `k` trên Validation), Exp 3 (Train/Val/Test Perplexity & tỷ lệ unseen n-grams), Application 1 (Next-Word Prediction trên tập Test thật) và Application 2 (Continuation Ranking có chuẩn hóa độ dài). |
| `results.csv` | Bảng kết quả thực nghiệm Perplexity & `unseen_rate_test` xuất trực tiếp từ Exp 3. |
| `unigram_freq.png`, `bigram_freq.png`, `trigram_freq.png` | 3 biểu đồ phân bố tần suất Zipf trên thang log-log sinh từ tập IMDb 25,000 văn bản. |
| `error_analysis.md` | Báo cáo phân tích lỗi dự đoán (phần sinh viên tự hoàn thiện từ các ví dụ tập Test thật). |
| `reflection.md` | Báo cáo tự phản tư cá nhân (phần sinh viên tự hoàn thiện). |
| `23001947_NguyenChiHoangTu_lab02.pdf` | Báo cáo PDF của sinh viên. |
| `README.md` | Tài liệu kỹ thuật, hướng dẫn tái lập và chính sách sử dụng AI. |

---

## 2. Môi trường & Reproducibility Log

- **Python:** `3.12.0`
- **Thư viện lõi cho LM:** Chỉ dùng thư viện chuẩn Python (`collections.Counter`, `math`, `re`).
- **Thư viện hỗ trợ thực nghiệm:** `datasets` (chạy offline từ cache cục bộ), `pandas`, `matplotlib`, `nbclient`, `nbformat`.
- **Dataset:** `stanfordnlp/imdb` (split `train`, **25,000** movie reviews).
- **Document-level Split:** `80% Train / 10% Validation / 10% Test` với `random.Random(42)` — tách ở cấp độ văn bản trước khi tách câu để đảm bảo **0% data leakage**.
  - Train: `20,000` docs | `273,285` sentences | `4,681,614` tokens
  - Validation: `2,500` docs | `34,578` sentences | `587,267` tokens
  - Test: `2,500` docs | `33,775` sentences | `579,178` tokens
  - Tổng cộng: `25,000` docs | `341,638` sentences | `5,848,059` tokens | `80,338` raw unique tokens
- **Vocabulary & OOV:** `unk_threshold = 2` trên tập Train $\Rightarrow |V| = 45,316$ (gồm `<UNK>` và `</s>`; không đưa `<s>` vào tập từ vựng dự đoán).
- **Padding nhất quán:** `pad_len = n - 1` (`0` với Unigram, `1` với Bigram, `2` với Trigram) và thêm `</s>` ở cuối câu, đảm bảo mọi bậc `n = 1, 2, 3` đều đánh giá trên cùng số lượng token dự đoán `len(tokens) + 1` và $\sum_{w \in V} P(w \mid \text{context}) = 1.0$.

---

## 3. Hướng dẫn chạy & kiểm chứng

### Chạy unit / smoke tests cho `ngram_lm.py`
```powershell
python lab02/ngram_lm.py
```
Kiểm chứng tự động:
1. Tổng phân bố xác suất điều kiện bằng `1.0` cho `n = 1, 2, 3` trên cả ngữ cảnh đã thấy và chưa thấy.
2. Unigram (`n = 1`) không đưa `<s>` vào từ vựng hay tập đếm.
3. MLE (`k = 0`) trả về `0.0` / `-inf` / `inf` an toàn khi gặp n-gram chưa thấy (không lỗi chia cho 0 hay `math.log(0)`).
4. Add-`k` (`k > 0`) cho Perplexity hữu hạn trên tập kiểm thử.
5. Cơ chế `<UNK>` (`unk_threshold = 2`) ánh xạ nhất quán cho cả từ mục tiêu và ngữ cảnh đầu vào.
6. `rank_continuations()` tính đồng thời `total_log_prob` và `avg_log_prob` (chuẩn hóa độ dài).

### Chạy lại toàn bộ `experiments.ipynb` (offline)
```powershell
Set-Location lab02
$env:HF_HUB_OFFLINE="1"
$env:HF_DATASETS_OFFLINE="1"
python -c "import nbformat; from nbclient import NotebookClient; nb=nbformat.read('experiments.ipynb', as_version=4); NotebookClient(nb, timeout=300, kernel_name='python3').execute(); nbformat.write(nb, 'experiments.ipynb')"
```

---

## 4. Tóm tắt kết quả thực nghiệm

### Corpus Statistics (Experiment 1 — IMDb 25,000 docs)

| Model | Total Occurrences | Unique n-grams | Hapax (`freq = 1`) | Hapax (%) |
| --- | ---: | ---: | ---: | ---: |
| Unigram | 5,848,059 | 80,338 | 30,627 | 38.12% |
| Bigram | 5,506,421 | 1,294,611 | 924,830 | 71.44% |
| Trigram | 5,174,062 | 3,171,246 | 2,717,186 | 85.68% |

### Perplexity & Unseen Rate (Experiment 3 — trích từ `results.csv`)

| Model | `n` | Smoothing | `k` | Train PPL | Val PPL | Test PPL | Unseen Rate (Test) |
| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: |
| Unigram | 1 | MLE | 0.0 | 926.40 | 893.33 | 893.17 | 0.0000 |
| Unigram | 1 | Laplace | 1.0 | 927.09 | 894.52 | 894.33 | 0.0000 |
| Unigram | 1 | Add-k (Val-tuned) | 0.0001 | 926.40 | 893.33 | 893.17 | 0.0000 |
| Bigram | 2 | MLE | 0.0 | 112.62 | inf | inf | 0.1503 |
| Bigram | 2 | Laplace | 1.0 | 1,347.32 | 1,548.23 | 1,541.35 | 0.1503 |
| Bigram | 2 | Add-k (Val-tuned) | 0.001 | 131.74 | 406.05 | 401.68 | 0.1503 |
| Trigram | 3 | MLE | 0.0 | 14.52 | inf | inf | 0.4809 |
| Trigram | 3 | Laplace | 1.0 | 6,807.79 | 10,116.48 | 10,102.54 | 0.4809 |
| Trigram | 3 | Add-k (Val-tuned) | 0.001 | 54.06 | 1,669.51 | 1,647.44 | 0.4809 |

### Next-Word Prediction trên tập Test thật (Application 1 — mẫu 200 vị trí, `seed=42`)

| Model | `best_k` (Val) | Top-1 Accuracy | Top-5 Accuracy |
| --- | ---: | ---: | ---: |
| Bigram | 0.001 | 13.0% (26/200) | 30.5% (61/200) |
| Trigram | 0.001 | 16.0% (32/200) | 33.5% (67/200) |

---

## 5. AI Usage Policy

- **Phạm vi AI hỗ trợ:** Sửa lỗi kỹ thuật trong cài đặt thuần Python (`ngram_lm.py`: sửa padding Unigram, xử lý `k=0` an toàn, chuẩn hóa OOV cho context, bổ sung `rank_continuations` chuẩn hóa độ dài và unit tests), chuẩn hóa pipeline thực nghiệm reproducible trên `stanfordnlp/imdb` (`experiments.ipynb`, `results.csv`, biểu đồ Zipf), và biên soạn tài liệu kỹ thuật `README.md`.
- **Phạm vi sinh viên tự thực hiện:** Toàn bộ phần tính tay (`calculations.md`), dự đoán trước thực nghiệm (`prediction.md`), diễn giải các mục `[STUDENT_TODO]` trong `experiments.ipynb`, phân tích lỗi dự đoán (`error_analysis.md`), phản tư cá nhân (`reflection.md`) và bảo vệ vấn đáp thuộc quyền và trách nhiệm hoàn thiện của sinh viên.
