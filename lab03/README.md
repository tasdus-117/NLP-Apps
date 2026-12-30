# Lab 03 — Word Representations: Co-occurrence, Word2Vec & Semantic Search

Thực nghiệm xây dựng và đánh giá các biểu diễn từ (Word-Context Co-occurrence bằng NumPy thuần, Word2Vec CBOW/Skip-gram, khảo sát context window & embedding dimension, đánh giá nội tại Similarity/Analogy và ứng dụng Semantic Search) trên dữ liệu văn bản thật **`stanfordnlp/imdb`**.

## 1. Cấu trúc Deliverables (`lab03/`)

| Tệp | Mô tả |
| :--- | :--- |
| `cooccurrence.py` | Module NumPy thuần cài đặt `tokenize_text`, `build_vocabulary` (`min_count`, `max_vocab`, lọc `stopwords`), `build_cooccurrence_matrix` (đối xứng), `compute_sparsity`, `cosine_similarity` (an toàn khi `norm == 0`), `most_similar` (xử lý OOV), và bộ 5 unit/smoke tests tích hợp. Không dùng `gensim`/`Word2Vec` hay `sklearn`. |
| `word_embedding.ipynb` | Notebook thực nghiệm chính (import trực tiếp `cooccurrence.py`), chạy đầy đủ Experiment 1–4, Evaluation (Word Similarity & Analogy), Application (Semantic Search) và xuất `results.csv`. Đã thực thi đầy đủ với 0 lỗi. |
| `results.csv` | Bảng tổng hợp 125 dòng kết quả định lượng thật từ toàn bộ Exp 1–4, Evaluation và Semantic Search. |
| `README.md` | Tài liệu kỹ thuật, hướng dẫn tái lập, bảng tổng hợp kết quả và chính sách sử dụng AI. |
| `calculations.md`, `prediction.md`, `error_analysis.md`, `reflection.md` | Các tài liệu tính tay, dự đoán trước thực nghiệm, phân tích lỗi và tự phản tư do sinh viên trực tiếp viết. |

*(Lưu ý: Tệp nộp nhầm `BT1_23001947_RE_066.pdf` không thuộc phạm vi môn học đã được dọn dẹp khỏi thư mục.)*

---

## 2. Nguồn dữ liệu & Thiết kế chống Data Leakage

- **Bộ dữ liệu**: `stanfordnlp/imdb` (`plain_text`), nạp cục bộ ở chế độ offline từ HuggingFace cache (`HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`).
- **Tập huấn luyện & khảo sát chính (Exp 1–3, Evaluation)**: Lấy mẫu phân tầng cố định (`seed=42`) **2,000 review thật** (1,000 negative + 1,000 positive) từ `imdb["train"]`:
  - Tokenize đầy đủ bằng regex `[a-z]+` (sau khi bỏ thẻ HTML `<br />`): **471,093 tokens**, 24,918 từ duy nhất, **6,884 từ có tần suất $\ge 5$** (dùng cho Word2Vec để giữ cấu trúc ngữ pháp/đại từ).
  - Tokenize lọc stopwords (`DEFAULT_STOPWORDS`, `min_token_len=2`): **224,285 tokens** (trung bình 112.1 tokens/review), giới hạn `max_vocab=2,000` cho ma trận Co-occurrence (Exp 1).
- **Quy trình chống Data Leakage (Exp 4 — Downstream Sentiment Classification)**:
  - Tách phân tầng 2,000 review có nhãn bằng `train_test_split(..., test_size=0.2, stratify=labels, random_state=42)` $\rightarrow$ **1,600 train (800 pos / 800 neg)** và **400 test (200 pos / 200 neg)**.
  - Word2Vec cho từng chiều `d in [50, 100, 300]` được huấn luyện **duy nhất trên 1,600 review train** (`vocab = 5,976`); 400 review test hoàn toàn tách biệt trong bước học embedding.
  - Biểu diễn tài liệu bằng trung bình vector từ hợp lệ (lọc stopwords), huấn luyện `LogisticRegression(max_iter=1000, random_state=42)` trên train và đánh giá Accuracy + Macro-F1 trên test.
- **Tập chỉ mục Semantic Search (Application)**: Lấy mẫu **300 review thật hoàn toàn chưa từng thấy** (150 neg + 150 pos, `seed=42`) từ `imdb["test"]`.

---

## 3. Hướng dẫn chạy & tái lập

### Chạy unit/smoke tests cho `cooccurrence.py` (NumPy thuần)
```powershell
cd C:\Users\tasdus_117\Desktop\NLP-Apps\lab03
python cooccurrence.py
```
*(Mặc định không ghi đè `results.csv` tổng hợp của notebook; truyền thêm `--export` nếu muốn xuất demo ra `results.csv`.)*

### Chạy toàn bộ notebook `word_embedding.ipynb` (chế độ offline)
```powershell
$env:HF_HUB_OFFLINE="1"
$env:HF_DATASETS_OFFLINE="1"
cd C:\Users\tasdus_117\Desktop\NLP-Apps\lab03
jupyter nbconvert --to notebook --execute --inplace word_embedding.ipynb
```

---

## 4. Tóm tắt kết quả thực nghiệm (từ `results.csv`)

### Experiment 1 — Pure-NumPy Co-occurrence Matrix (`|V| = 2,000`, `15,625 KB`)

| Window | Build Time (s) | Non-Zero / 4,000,000 | Sparsity (%) | `film-movie` | `good-great` | `bad-terrible` | `actor-actress` | `director-film` | `good-bad` | `film-car` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.0695 | 147,054 | 96.32% | 0.8442 | 0.7830 | 0.7254 | 0.4939 | 0.3955 | 0.7603 | 0.1864 |
| 2 | 0.1055 | 277,343 | 93.07% | 0.8698 | 0.8450 | 0.7595 | 0.5686 | 0.6485 | 0.8520 | 0.2762 |
| 5 | 0.2656 | 580,507 | 85.49% | 0.8060 | 0.8985 | 0.8373 | 0.7098 | 0.8615 | 0.9151 | 0.4866 |

### Experiment 2 — Co-occurrence (`w=5`) vs Word2Vec CBOW (`sg=0`) vs Skip-gram (`sg=1`)

| Mô hình | Vocab | Dim | Train Time (s) | Matrix Size (KB) | `film-movie` | `actor-actress` | `bad-terrible` | `good-bad` | `film-car` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Co-occurrence (`w=5`) | 2,000 | 2,000 | 0.2656 | 15,625.0 | 0.8060 | 0.7098 | 0.8373 | 0.9151 | 0.4866 |
| Word2Vec CBOW (`sg=0`) | 6,884 | 100 | 0.9899 | 2,689.1 | 0.9151 | 0.9077 | 0.7185 | 0.7508 | -0.0408 |
| Word2Vec Skip-gram (`sg=1`) | 6,884 | 100 | 3.2256 | 2,689.1 | 0.8059 | 0.7725 | 0.6842 | 0.5912 | 0.2267 |

### Experiment 3 — Context Window Sweep (Word2Vec Skip-gram, `d=100`, `epochs=10`)

| Word Pair | Nhóm | Window = 2 (1.86s) | Window = 5 (3.34s) | Window = 10 (5.85s) | $\Delta$ (`W10 - W2`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `film - movie` | Synonym | 0.8678 | 0.8366 | 0.7238 | -0.1440 |
| `good - great` | Synonym | 0.6007 | 0.5422 | 0.4877 | -0.1130 |
| `bad - terrible` | Synonym | 0.6871 | 0.6753 | 0.6293 | -0.0578 |
| `actor - actress` | Role_Pair | 0.8388 | 0.7619 | 0.6199 | -0.2189 |
| `director - film` | Topical | 0.3263 | 0.3155 | 0.3837 | +0.0574 |
| `funny - comedy` | Topical | 0.4595 | 0.5065 | 0.4689 | +0.0094 |
| `good - bad` | Antonym | 0.6237 | 0.5641 | 0.5956 | -0.0282 |
| `film - car` | Unrelated | 0.2780 | 0.2137 | 0.1897 | -0.0883 |

### Experiment 4 — Embedding Dimension Sweep (Anti-Leakage: 1,600 Train / 400 Test)

| Dimension | Vocab (Train) | Train Time (s) | Model Size (KB) | `sim(film, movie)` | `sim(actor, actress)` | Analogy (`actor-man+woman`) | Train Acc | Test Acc | Test Macro-F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 50 | 5,976 | 2.3832 | 1,167.2 | 0.9153 | 0.8333 | `actress` (0.758) | 0.7856 | 0.7650 | 0.7649 |
| **100** | **5,976** | **2.5606** | **2,334.4** | **0.7972** | **0.7762** | **`actress` (0.695)** | **0.7881** | **0.7775** | **0.7775** |
| 300 | 5,976 | 3.8273 | 7,003.1 | 0.7435 | 0.7534 | `actress` (0.695) | 0.7831 | 0.7625 | 0.7624 |

### Evaluation & Semantic Search Highlights
- **Intrinsic Word Similarity (12 cặp thật, Skip-gram `d=100, w=5`)**: Trung bình nhóm `Synonym/Role = 0.7725`, `Synonym = 0.6389`, `Antonym = 0.5216` (`good-bad = 0.5912`), `Topical = 0.4306`, `Unrelated = 0.2605`.
- **Intrinsic Word Analogy (6 phép toán thật)**: Đạt **Hit@1 = 83.33% (5/6)** và **Hit@5 = 83.33% (5/6)** (`actor-man+woman -> actress`, `good-bad+worse -> better`, `bad-good+better -> worse`, `he-his+her -> she`, `man-boy+girl -> woman`; thất bại ở `king-man+woman -> stephen` do đặc thù miền dữ liệu IMDb có nhiều nhắc tới *Stephen King*).
- **Semantic Search (300 unseen IMDb reviews, 4 truy vấn)**: Trên 3/4 truy vấn có `Exact_All_Docs = 0`, Semantic Search vẫn xếp hạng ổn định với Top-3 Mean Cosine đạt `0.7529–0.8371` (cao hơn Top-3 Keyword Search `0.6991–0.7793`) và truy xuất được các tài liệu liên quan ngữ nghĩa dù có `0` từ khóa khớp trực tiếp trong Top-10 (tối đa 4/10 tài liệu ở truy vấn `scary horror monster killer`).

---

## 5. Reproducibility Log

- **OS / Environment**: Windows, Python `3.12.0`
- **Thư viện chính**: `numpy==2.5.2`, `pandas==3.0.6`, `gensim==4.4.0`, `scikit-learn==1.9.1`, `datasets==5.1.0`
- **Random Seed**: `SEED = 42` (sampling IMDb, `train_test_split`, `Word2Vec`, `LogisticRegression`)
- **Offline Dataset Cache**: `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1` (`stanfordnlp/imdb`, `plain_text`)
- **Lưu ý tái lập đa luồng**: `Word2Vec` chạy với `workers=4` có thể dao động nhỏ ở chữ số thập phân thứ 2–3 giữa các lần chạy do thứ tự cập nhật song song của Hogwild SGD; kết quả chuẩn của lần chạy xác nhận được lưu trực tiếp trong `word_embedding.ipynb` và `results.csv`.

---

## 6. AI Usage Policy

- **Phạm vi hỗ trợ kỹ thuật của AI**: Tái cấu trúc `cooccurrence.py` theo NumPy thuần và bổ sung unit/smoke tests; xây dựng pipeline thực nghiệm trên dữ liệu thật `stanfordnlp/imdb` trong `word_embedding.ipynb` (loại bỏ data leakage ở Exp 4, nâng cấp Semantic Search, chuẩn hóa xuất `results.csv`); soạn tài liệu kỹ thuật `README.md`.
- **Phạm vi sinh viên tự thực hiện**: Toàn bộ các phần dự đoán trước thực nghiệm (`prediction.md`), tính toán bằng tay (`calculations.md`), phân tích lỗi định tính (`error_analysis.md`), tự diễn giải các mục `[STUDENT_TODO]` trong notebook và phản tư cá nhân (`reflection.md`).
