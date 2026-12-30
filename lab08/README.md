# Lab 08 — Fine-Tuning Pretrained Transformers (BERT) for Sentiment Classification

Thư mục `lab08/` triển khai trọn vẹn chuỗi bài tập về **Tokenization (WordPiece & Attention Mask)**, **Fine-tuning Pretrained Transformer (`google-bert/bert-base-uncased`)**, **5 thí nghiệm định lượng (Exp 1–5)**, **phân tích độ tự tin (Confidence Analysis)** và **phân tích lỗi (Error Analysis)** trên tập dữ liệu `stanfordnlp/imdb` và `fancyzhx/amazon_polarity`.

---

## 1. Cấu trúc Deliverables (`lab08/`)

| # | File | Vai trò & Nội dung |
|---:|---|---|
| 1 | `pretrained_classification.py` | Script độc lập minh họa tokenization (`padding=True`, `truncation=True`), `[CLS]` pooling và classification head `Linear(768, 2)` (`IMDbClassifier`). |
| 2 | `tokenization.ipynb` | **Section 12 — Tokenization & Attention Mask**: tách subword WordPiece, special tokens (`[CLS]=101`, `[SEP]=102`, `[PAD]=0`, `[UNK]=100`), batch padding, thống kê truncation trên IMDb (`64/128/256/512`), và kiểm định bất biến padding (`padding invariance`) với `IMDbClassifier`. |
| 3 | `fine_tuning.ipynb` | **Experiments 1–5 & Evaluation**: huấn luyện & đánh giá thực tế trên GPU (BF16) cho cả 5 thí nghiệm, bảng High/Medium/Low confidence trên đủ 25,000 mẫu test IMDb, trích xuất toàn văn mẫu đúng/sai (IMDb & Amazon), và xuất `results.csv` + 3 biểu đồ PNG. |
| 4 | `results.csv` | Bảng tổng hợp số liệu định lượng đầy đủ cho Exp 1–5 và bảng High/Medium/Low confidence (25,000 test IMDb). |
| 5 | `data_efficiency.png` | Biểu đồ Exp 3: Test Accuracy & Macro-F1 của Pretrained BERT vs From-Scratch BERT tại `10%, 25%, 50%, 100%` dữ liệu huấn luyện (tập con phân tầng lồng nhau). |
| 6 | `confusion_matrix.png` | Ma trận nhầm lẫn 2×2 (Negative vs Positive, kèm số lượng & tỷ lệ %) trên toàn bộ 25,000 mẫu test IMDb. |
| 7 | `confidence_analysis.png` | Phân phối confidence (Correct vs Incorrect) với các ngưỡng `0.70` / `0.90` và biểu đồ đối chiếu Accuracy vs Mean Confidence theo nhóm Low / Medium / High. |
| 8 | `calculations.md` | Bài tính cá nhân: MLM Cross-Entropy Loss (Section 9) và Tokenization thủ công (Section 10). |
| 9 | `prediction.md` | Giả thuyết trước thí nghiệm (Prediction 1–3) và đối chiếu sau thí nghiệm của sinh viên. |
| 10 | `error_analysis.md` | Phân tích lỗi chi tiết, confidence analysis và trả lời 6 câu hỏi bắt buộc (Section 20, 21, 28) của sinh viên. |
| 11 | `reflection.md` | Khai báo sử dụng AI (Section 24), Individual Learning Check (Section 27) và Reflection cá nhân (Section 29). |
| 12 | `README.md` | Tài liệu tổng quan, Reproducibility Log, hướng dẫn chạy, bảng kết quả và AI Usage Policy. |

---

## 2. Reproducibility Log

| Hạng mục | Cấu hình thực nghiệm đã kiểm chứng |
|---|---|
| **GPU** | `NVIDIA GeForce RTX 5060 Ti` (`17.07 GB` VRAM) |
| **Precision** | BF16 mixed precision (`torch.amp.autocast('cuda', dtype=torch.bfloat16)`) |
| **OS** | `Windows-11-10.0.26300-SP0` |
| **Python** | `3.12.0` |
| **PyTorch** | `2.14.0+cu132` |
| **Transformers** | `5.22.2` |
| **Datasets** | `5.1.0` |
| **Scikit-learn** | `1.9.1` |
| **Pretrained Checkpoint** | `google-bert/bert-base-uncased` (109,483,778 tham số; head `Linear(768, 2)` = 1,538 tham số) |
| **Datasets** | `stanfordnlp/imdb` (`20,000 train / 5,000 stratified val / 25,000 test`) & `fancyzhx/amazon_polarity` (`400,000 test`) |
| **Random Seed** | `SEED = 42` |
| **Optimizer** | `AdamW(lr=2e-5, weight_decay=0.01)` + gradient clipping (`max_norm=1.0`) |
| **Training Budget** | `epochs = 3`, `batch_size = 32`, `max_length = 128` (mặc định; Exp 4 thử `64, 128, 256`) |
| **Model Selection** | Best checkpoint theo **Validation Macro-F1** (không dùng tập test để chọn model) |
| **CUDA Peak Memory** | Đo riêng từng lần chạy bằng `torch.cuda.reset_peak_memory_stats()` + `torch.cuda.max_memory_allocated()` (MiB) |

---

## 3. Hướng dẫn chạy lại (Commands)

Chạy từ thư mục gốc `NLP-Apps/` (hỗ trợ chạy hoàn toàn offline nếu đã có Hugging Face cache cục bộ):

```powershell
# (Tùy chọn) Bật chế độ offline nếu đã cache sẵn model & datasets
$env:HF_HUB_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"

# 1. Chạy script kiểm thử tokenization + IMDbClassifier head
python -B lab08/pretrained_classification.py

# 2. Chạy notebook Section 12 — Tokenization & Attention Mask
python -B -c "import nbformat, nbclient; nb=nbformat.read('lab08/tokenization.ipynb', as_version=4); nbclient.NotebookClient(nb, timeout=300, kernel_name='python3', resources={'metadata':{'path':'lab08'}}).execute(); nbformat.write(nb, 'lab08/tokenization.ipynb')"

# 3. Chạy notebook Experiments 1–5 + Evaluation + Plots + results.csv
python -B -c "import nbformat, nbclient; nb=nbformat.read('lab08/fine_tuning.ipynb', as_version=4); nbclient.NotebookClient(nb, timeout=1800, kernel_name='python3', resources={'metadata':{'path':'lab08'}}).execute(); nbformat.write(nb, 'lab08/fine_tuning.ipynb')"
```

---

## 4. Tổng hợp Kết quả Thực nghiệm (`results.csv`)

### Exp 1 — From-Scratch vs. Pretrained BERT (`100% IMDb = 20,000`, `max_length = 128`)

| Mode | Trainable Params | Best Epoch | Val Macro-F1 | Test Accuracy | Test Macro-F1 | Train Time (s) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `scratch` | 109,483,778 | 3 | 0.826279 | **0.803040** | **0.802681** | 221.50 | 3131.27 |
| `pretrained` | 109,483,778 | 2 | 0.882188 | **0.878080** | **0.877857** | 204.36 | 3131.27 |

- Chênh lệch (Pretrained − Scratch): **+7.504 điểm % Accuracy**, **+7.518 điểm % Macro-F1**.

### Exp 2 — Frozen Encoder vs. Full Fine-Tuning (`100% IMDb`, `max_length = 128`)

| Mode | Trainable Params | Best Epoch | Val Macro-F1 | Test Accuracy | Test Macro-F1 | Train Time (s) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `frozen` (`encoder.eval()` + `no_grad`) | 1,538 | 3 | 0.739710 | **0.753040** | **0.752858** | 60.50 | 845.19 |
| `pretrained` (Full Fine-Tuning) | 109,483,778 | 2 | 0.882188 | **0.878080** | **0.877857** | 204.36 | 3131.27 |

- Chênh lệch (Fine-Tuning − Frozen): **+12.504 điểm % Accuracy**, **+12.500 điểm % Macro-F1** (tốn thêm `143.86s` và `2286.08 MiB` VRAM).

### Exp 3 — Data Efficiency (`10%, 25%, 50%, 100%` Nested Stratified Subsets, `max_length = 128`)

| Fraction | # Train | Pretrained Acc | Scratch Acc | Gap Acc (pp) | Pretrained F1 | Scratch F1 | Gap F1 (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10% | 2,000 | 0.847680 | 0.500000 | +34.768 | 0.847063 | 0.333333 | +51.373 |
| 25% | 5,000 | 0.865520 | 0.684840 | +18.068 | 0.865362 | 0.663678 | +20.168 |
| 50% | 10,000 | 0.872080 | 0.788560 | +8.352 | 0.871862 | 0.787263 | +8.460 |
| 100% | 20,000 | 0.878080 | 0.803040 | +7.504 | 0.877857 | 0.802681 | +7.518 |

- Giảm từ 100% xuống 10%: Pretrained chỉ giảm **3.040 điểm % Accuracy** (`0.87808 → 0.84768`), trong khi Scratch giảm **30.304 điểm %** (`0.80304 → 0.50000`). Xem đồ thị tại [`data_efficiency.png`](data_efficiency.png).

### Exp 4 — Sequence Length & Computational Cost (`Pretrained BERT`, `100% IMDb`)

| Max Length | Best Epoch | Val Macro-F1 | Test Accuracy | Test Macro-F1 | Train Time (s) | Peak VRAM (MiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 3 | 0.842599 | **0.832120** | **0.832120** | 129.74 | 2332.48 |
| 128 | 2 | 0.885547 | **0.881120** | **0.881040** | 208.98 | 3131.27 |
| 256 | 1 | 0.910197 | **0.917160** | **0.917137** | 401.19 | 4737.54 |

- Tăng `64 → 256`: Accuracy tăng **+8.504 điểm %**, thời gian tăng **3.09×** (`129.74s → 401.19s`), Peak VRAM tăng **2.03×** (`2332.48 → 4737.54 MiB`).

### Exp 5 — Domain Shift (`stanfordnlp/imdb` → `fancyzhx/amazon_polarity`)

| Domain | Dataset (Test Split) | # Examples | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| Domain A (In-domain) | `stanfordnlp/imdb` | 25,000 | **0.878080** | 0.880860 | 0.878080 | **0.877857** |
| Domain B (Zero-shot) | `fancyzhx/amazon_polarity` | 400,000 | **0.895258** | 0.902408 | 0.895258 | **0.894790** |

### Đánh giá Chi tiết & Bảng High / Medium / Low Confidence (25,000 IMDb Test)

- **Confusion Matrix** ([`confusion_matrix.png`](confusion_matrix.png)): `TN = 10,442`, `FP = 2,058`, `FN = 990`, `TP = 11,510` (Tổng đúng: `21,952`, Tổng sai: `3,048`).
- **Per-Class Metrics**:
  - `negative`: Precision `0.9134`, Recall `0.8354`, F1 `0.8726` (`support = 12,500`)
  - `positive`: Precision `0.8483`, Recall `0.9208`, F1 `0.8831` (`support = 12,500`)

| Confidence Group | Count | % of Test | Correct | Errors | Accuracy | Mean Confidence | Conf − Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| **High (`≥ 0.90`)** | 19,637 | 78.55% | 18,469 | 1,168 | **94.05%** | 98.16% | +4.11 pp |
| **Medium (`[0.70, 0.90)`)** | 3,300 | 13.20% | 2,295 | 1,005 | **69.55%** | 81.52% | +11.97 pp |
| **Low (`< 0.70`)** | 2,063 | 8.25% | 1,188 | 875 | **57.59%** | 60.29% | +2.71 pp |
| **Total** | **25,000** | **100.00%** | **21,952** | **3,048** | **87.81%** | — | — |

Xem biểu đồ phân phối và hiệu chuẩn tại [`confidence_analysis.png`](confidence_analysis.png).

---

## 5. AI Usage Policy

- **Phạm vi hỗ trợ AI (cho phép & minh bạch)**: Cấu trúc mã nguồn thực nghiệm, kiểm thử tự động (`tokenization.ipynb`, `fine_tuning.ipynb`, `pretrained_classification.py`), xuất biểu đồ, chuẩn hóa log tái lập (`README.md`, `results.csv`) và dọn vệ sinh repository (`.gitignore`).
- **Phạm vi sinh viên tự thực hiện (không để AI viết thay)**: Các bài tính lý thuyết (`calculations.md`), giả thuyết trước thí nghiệm (`prediction.md`), phân tích nguyên nhân lỗi & trả lời câu hỏi (`error_analysis.md`), và phần suy ngẫm/kiểm tra kiến thức cá nhân (`reflection.md`). Các mục cần diễn giải cá nhân trong notebook đều được gắn nhãn `[STUDENT_TODO]`.
