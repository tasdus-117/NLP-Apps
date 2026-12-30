# Lab 04 — Text Classification on IMDb Sentiment Reviews

Xây dựng, đối chứng và đánh giá pipeline phân loại cảm xúc nhị phân (**Negative = 0**, **Positive = 1**) trên tập dữ liệu **IMDb Movie Reviews (`stanfordnlp/imdb`, 25,000 train / 25,000 test)** với các biểu diễn văn bản thưa (**BoW**, **TF-IDF Unigram**, **TF-IDF Uni+Bigram**) và dày (**Average Word2Vec**), kết hợp **Logistic Regression** và **LinearSVC**.

---

## 1. Cấu trúc Deliverables

| File | Vai trò |
| :--- | :--- |
| `preprocessing.py` | Module tiền xử lý & trích xuất đặc trưng tái sử dụng: `clean_text`, `clean_corpus`, `tokenize_for_w2v`, `load_imdb_splits` (offline cache), `inspect_dataset`, `count_cross_split_duplicates`, `build_vectorizer` (hỗ trợ `NEGATION_SAFE_STOPWORDS`), `fit_transform_split` (chống data leakage) kèm 5 smoke tests tự kiểm chứng. |
| `classification.ipynb` | Notebook thực nghiệm end-to-end (import từ `preprocessing.py`, tải dữ liệu đúng 1 lần): Data Inspection (Train & Test), kiểm chứng chống Data Leakage, Exp 2–5, Confusion Matrix, trích xuất trọng số `clf.coef_[0]`, lọc mẫu lỗi thật kèm đóng góp `tfidf * weight`, và Inference Demo. |
| `results.csv` | Bảng tổng hợp metrics chuẩn gọn (7 cấu hình thực nghiệm: Accuracy, Precision, Recall, Macro-F1, F1_Neg, F1_Pos, Vec/Fit/Total Time). |
| `confusion_matrix.png` | Biểu đồ Confusion Matrix độ phân giải cao (180 DPI) so sánh Baseline (`TF-IDF Uni 10k + LR`) và Best Model (`TF-IDF Uni+Bi 20k neg-safe + LR`) trên toàn bộ 25,000 mẫu Test. |
| `calculations.md` | Tính toán tay toán học (TF-IDF, Logistic Regression logit/sigmoid, metrics) — phần bài làm của sinh viên. |
| `prediction.md` | Dự đoán trước thực nghiệm (5 giả thuyết) — phần bài làm của sinh viên. |
| `error_analysis.md` | Phân tích định tính mẫu đúng/sai — phần bài làm của sinh viên. |
| `reflection.md` | Tổng kết đối chiếu giả thuyết với thực nghiệm & AI Assistance Statement — phần bài làm của sinh viên. |

---

## 2. Chống Data Leakage & Tiền xử lý Bảo toàn Phủ định

1. **Zero Data Leakage (`fit_transform_split`):**
   - Mọi bộ biểu diễn (`CountVectorizer`, `TfidfVectorizer`) chỉ gọi `.fit_transform(X_train)` và `.transform(X_test)`. Từ vựng và trọng số IDF hoàn toàn không nhìn thấy tập Test.
   - Mô hình **Word2Vec (`dim=100`, Skip-gram)** trong Exp 3 được huấn luyện độc quyền trên `X_train` (`vocab = 29,786`, token coverage trên Test = `97.79%`, `0` văn bản OOV hoàn toàn).
2. **Làm sạch HTML (`clean_text`):**
   - Loại bỏ toàn bộ `14,665` review chứa `<br />` ở tập Train và `14,535` review chứa `<br />` ở tập Test (`0` thẻ `<br>` còn sót lại sau làm sạch), giải mã HTML entities và chuẩn hóa khoảng trắng.
3. **Stopwords bảo toàn từ phủ định (`NEGATION_SAFE_STOPWORDS`):**
   - Tập stopwords mặc định `'english'` của scikit-learn xóa mất các từ phủ định quan trọng (`not`, `no`, `never`, `nor`, `cannot`, `none`, `nothing`, ...), làm biến mất hoàn toàn các bigram như `"not good"` (`w = -2.6571`), `"not worth"` (`w = -2.8811`), `"not bad"` (`w = +1.1419`).
   - `NEGATION_SAFE_STOPWORDS` giữ lại 10 từ phủ định cốt lõi trong khi vẫn lọc các từ chức năng nhiễu, giúp Exp 5b (`Uni+Bi 20k, negation_safe`) vượt Exp 5c (`Uni+Bi 20k, english`) từ `0.8822` lên **`0.8859`** Macro-F1 khi cố định cùng `max_features=20,000`.

---

## 3. Môi trường & Reproducibility Log

- **Dataset:** `stanfordnlp/imdb` (`plain_text`, cache HuggingFace cục bộ với `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`)
  - **Train:** 25,000 mẫu (12,500 Neg / 12,500 Pos), 0 missing, 98 duplicates sau clean (96 raw), độ dài từ: `min=10, median=173, mean=231.49, p90=454, max=2,459`.
  - **Test:** 25,000 mẫu (12,500 Neg / 12,500 Pos), 0 missing, 201 duplicates sau clean (199 raw), độ dài từ: `min=4, median=170, mean=226.25, p90=439, max=2,235`.
  - **Cross-split overlap (`train ∩ test`):** 123 văn bản trùng khớp chính xác (`0.49%` tập Test).
- **Runtime Environment:**
  - Python `3.12.0`
  - `scikit-learn == 1.9.1` | `gensim == 4.4.0` | `pandas == 3.0.6` | `numpy == 2.5.2` | `matplotlib == 3.11.2`
  - `RANDOM_STATE = 42` cố định cho `numpy`, `LogisticRegression`, `LinearSVC`, và `Word2Vec` (`seed=42`, `workers=4`).

---

## 4. Hướng dẫn Chạy & Tái lập Kết quả

Chạy từ thư mục `lab04/`:

```powershell
# 1. Chạy smoke tests kiểm chứng module preprocessing.py (chống leakage, clean <br />, giữ phủ định, offline cache)
python preprocessing.py

# 2. Chạy toàn bộ notebook end-to-end (hoặc mở trong Jupyter / VS Code và Run All)
python -c "import nbformat; from nbclient import NotebookClient; nb = nbformat.read('classification.ipynb', as_version=4); NotebookClient(nb, timeout=300, kernel_name='python3').execute(); nbformat.write(nb, 'classification.ipynb')"
```

---

## 5. Kết quả Thực nghiệm (`results.csv`)

Đánh giá trên toàn bộ **25,000 mẫu Test IMDb** (`C = 1.0`, `RANDOM_STATE = 42`):

| Experiment | Model | Vocab | Accuracy | Precision | Recall | Macro-F1 | F1 (Neg) | F1 (Pos) | Vec (s) | Fit (s) | Total (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Exp2_Baseline` | TF-IDF (Uni 10k, neg-safe) + LR | 10,000 | 0.8806 | 0.8806 | 0.8806 | 0.8806 | 0.8803 | 0.8809 | 3.62 | 0.17 | 3.80 |
| `Exp3_Comparison` | BoW (Uni 10k, neg-safe) + LR | 10,000 | 0.8496 | 0.8497 | 0.8496 | 0.8495 | 0.8512 | 0.8479 | 3.79 | 0.95 | 4.74 |
| `Exp3_Comparison` | TF-IDF (Uni 10k, neg-safe) + LinearSVC | 10,000 | 0.8608 | 0.8610 | 0.8608 | 0.8608 | 0.8625 | 0.8591 | 3.62 | 0.39 | 4.01 |
| `Exp3_Comparison` | Avg Word2Vec (dim=100, train-only) + LR | 29,786 | 0.8324 | 0.8325 | 0.8324 | 0.8324 | 0.8333 | 0.8316 | 34.17 | 0.05 | 34.22 |
| `Exp5a_Uni_NegSafe` | TF-IDF (Uni 20k, neg-safe) + LR | 20,000 | 0.8808 | 0.8808 | 0.8808 | 0.8808 | 0.8807 | 0.8810 | 3.52 | 0.14 | 3.67 |
| `Exp5b_UniBi_NegSafe` | **TF-IDF (Uni+Bi 20k, neg-safe) + LR** | **20,000** | **0.8859** | **0.8859** | **0.8859** | **0.8859** | **0.8856** | **0.8862** | 11.61 | 0.16 | 11.77 |
| `Exp5c_UniBi_English` | TF-IDF (Uni+Bi 20k, english) + LR | 20,000 | 0.8822 | 0.8822 | 0.8822 | 0.8822 | 0.8819 | 0.8825 | 11.70 | 0.27 | 11.97 |

- **Baseline Confusion Matrix:** `TN=10,981 | FP=1,519 (6.08%) | FN=1,466 (5.86%) | TP=11,034` (tổng lỗi: `2,985`).
- **Best Model Confusion Matrix (`Exp5b_UniBi_NegSafe`):** `TN=11,038 | FP=1,462 (5.85%) | FN=1,391 (5.56%) | TP=11,109` (tổng lỗi: `2,853`, giảm `132` lỗi so với Baseline).

---

## 6. AI Usage Policy (Minh bạch ranh giới)

- **Phạm vi hỗ trợ kỹ thuật được phép:** Chuẩn hóa cấu trúc module `preprocessing.py`, viết smoke tests chống data leakage, cấu trúc pipeline thực nghiệm có kiểm soát biến trong `classification.ipynb`, sinh biểu đồ (`confusion_matrix.png`), bảng metrics (`results.csv`), và code lọc dữ kiện thực nghiệm (trọng số, mẫu test đúng/sai kèm đóng góp `tfidf * weight`).
- **Phạm vi bài làm cá nhân của sinh viên (KHÔNG sinh tự động):** Toàn bộ phần tính tay (`calculations.md`), dự đoán trước thực nghiệm (`prediction.md`), diễn giải phân tích lỗi (`error_analysis.md`), nhận xét tự luận (`[STUDENT_TODO]` trong notebook) và tổng kết đối chiếu (`reflection.md`) do sinh viên tự thực hiện và chịu trách nhiệm học thuật.
