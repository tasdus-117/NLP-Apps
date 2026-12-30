# Lab 05 — Sequence Classification with RNN, LSTM, and GRU

## 1. Mô tả tổng quan
Bài lab thực hiện phân loại cảm xúc nhị phân (Positive / Negative) trên bộ dữ liệu **IMDb Movie Reviews** (`stanfordnlp/imdb`, 25,000 train / 25,000 test) nhằm đối chiếu biểu diễn Bag-of-Words (**TF-IDF + Logistic Regression**) với các mô hình chuỗi tuần tự (**Simple RNN**, **LSTM**, **GRU**) trong PyTorch.

Các trọng tâm kỹ thuật trong mã nguồn:
- Tự cài đặt `SimpleRNNCell(nn.Module)` bằng `nn.Parameter` (`W_xh`, `W_hh`, `b_h`) và đối chứng sai số forward + gradient backward với `torch.nn.RNNCell` (`MAE < 1e-6`).
- Chia tập dữ liệu phân tầng **20,000 train / 5,000 validation** (`seed = 42`), giữ nguyên **25,000 test** độc lập và xây dựng từ điển hoàn toàn trên tập train (không data leakage).
- Áp dụng `torch.nn.utils.rnn.pack_padded_sequence(..., batch_first=True, enforce_sorted=False)` trong `SequenceClassifier` để `h_n[-1]` luôn trích xuất trạng thái ẩn tại token thật cuối cùng thay vì bị suy biến do post-padding `<PAD>`.

## 2. Cấu trúc thư mục

```text
lab05/
├── rnn_cell.py                    # Custom SimpleRNNCell + kiểm thử 1-step, T=5 multi-step & backward
├── sequence_classification.ipynb  # Notebook thực nghiệm đầy đủ (Exp 1–6, Learning Curves, Demo)
├── results.csv                    # Bảng kết quả tổng hợp (TF-IDF, RNN/LSTM/GRU, SeqLen 50/100/200)
├── learning_curves.png            # Train/Val Loss và Val Macro-F1 qua 8 epochs (RNN, LSTM, GRU)
├── confusion_matrix.png           # Confusion Matrix của mô hình neural tốt nhất (GRU, N=25,000 test)
├── README.md                      # Tài liệu hướng dẫn, Reproducibility Log và bảng kết quả
├── prediction.md                  # Dự đoán trước thực nghiệm (sinh viên tự viết)
├── calculations.md                # Tính toán tay RNN/LSTM gates (sinh viên tự viết)
├── error_analysis.md              # Phân tích lỗi dự đoán (sinh viên tự viết)
├── reflection.md                  # Tổng kết & đối chiếu với Lab 04 (sinh viên tự viết)
├── results_csv/                   # Các bảng CSV chi tiết theo từng thí nghiệm
│   ├── results.csv
│   ├── results_evaluation.csv
│   ├── results_exp4.csv
│   ├── results_exp5.csv
│   └── results_exp6.csv
└── results_img/                   # Các hình ảnh trực quan hóa đồng bộ từ notebook
    ├── learning_curves.png
    ├── confusion_matrix.png
    ├── exp5_plots.png
    └── exp6_position_plot.png
```

## 3. Reproducibility Log

| Hạng mục | Cấu hình thực tế |
|---|---|
| OS / Platform | Windows |
| Python | `3.12.0` |
| PyTorch | `2.14.0+cu132` |
| GPU | `NVIDIA GeForce RTX 5060 Ti` (`15.90 GB` VRAM) |
| Random Seed | `42` (`random`, `numpy`, `torch`, `torch.cuda`, `train_test_split`, `DataLoader`) |
| Dataset | `stanfordnlp/imdb` (nạp từ cache cục bộ với `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`) |
| Data Split | `20,000` train / `5,000` val (stratified, `seed=42`) / `25,000` test |
| Tokenizer & Vocab | Regex `[a-z0-9']+` (sau khi bỏ `<br />`), `VOCAB_SIZE = 20,000` xây dựng chỉ trên tập train (`<PAD>=0`, `<UNK>=1`) |
| Neural Config (Exp 4) | `embed_dim=128`, `hidden_dim=128`, `dropout=0.3`, `max_len=200`, `batch_size=64`, `epochs=8`, `Adam(lr=1e-3)`, `grad_clip=1.0`, `pack_padded_sequence`, chọn best checkpoint theo `Val Macro-F1` |

## 4. Hướng dẫn chạy

1. **Kiểm thử Custom RNN Cell** (single-step, multi-step `T=5, batch_size=4`, và backward gradients đối chứng `nn.RNNCell`):
   ```bash
   python rnn_cell.py
   ```
   Kết quả kỳ vọng: `MAE = 0.00e+00 (< 1e-6)` cho cả forward và tất cả gradient (`W_xh`, `W_hh`, `b_h`, `x_seq`, `h_0`).

2. **Chạy toàn bộ notebook thực nghiệm** (sử dụng cache Hugging Face cục bộ):
   ```bash
   # PowerShell
   $env:HF_HUB_OFFLINE="1"; $env:HF_DATASETS_OFFLINE="1"
   python -c "import nbformat, nbclient; nb = nbformat.read('sequence_classification.ipynb', as_version=4); nbclient.NotebookClient(nb, timeout=600, kernel_name='python3').execute(); nbformat.write(nb, 'sequence_classification.ipynb')"
   ```
   Hoặc mở trực tiếp `sequence_classification.ipynb` trong Jupyter / VS Code và chọn **Run All**.

## 5. Tổng hợp kết quả thực nghiệm (trích từ `results.csv`)

### 5.1 Baseline vs Simple RNN / LSTM / GRU (IMDb Test, $N = 25{,}000$)

| Model | Representation | MaxLen | Params | Best Epoch | Train Time (s) | Peak GPU (MB) | Val Loss | Test Acc | Test Prec (Macro) | Test Rec (Macro) | Test Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + LogisticRegression | TF-IDF (1–2 gram, 20k) | — | 20,001 | — | 13.55 | 0.00 | 0.2696 | **0.8999** | 0.9000 | 0.8999 | **0.8999** |
| Simple RNN | Embedding(128) + Packed RNN | 200 | 2,593,153 | 7 | 59.07 | 155.75 | 0.5461 | 0.7326 | 0.7360 | 0.7326 | 0.7317 |
| LSTM | Embedding(128) + Packed LSTM | 200 | 2,692,225 | 8 | 40.33 | 190.49 | 0.4057 | 0.8444 | 0.8464 | 0.8444 | 0.8441 |
| **GRU** | Embedding(128) + Packed GRU | 200 | 2,659,201 | 8 | 40.54 | 190.32 | **0.3683** | **0.8609** | 0.8610 | 0.8609 | **0.8609** |

- **Confusion Matrix (Best GRU, $N=25{,}000$ test):** `TN = 10,831 (43.32%)`, `FP = 1,669 (6.68%)`, `FN = 1,808 (7.23%)`, `TP = 10,692 (42.77%)`.

### 5.2 Experiment 5 — Sequence Length Trade-off (Packed GRU, 8 Epochs)

| `max_length` | `% Tokens Retained` | Train Time (s) | Peak GPU (MB) | Val Loss | Test Accuracy | Test Macro-F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 21.55% | 14.15 | 136.89 | 0.5304 | 0.7632 | 0.7631 |
| 100 | 41.62% | 22.54 | 156.35 | 0.4249 | 0.8170 | 0.8169 |
| 200 | 68.73% | 40.54 | 190.32 | 0.3683 | 0.8609 | 0.8609 |

### 5.3 Experiment 6 — Long-Range Position Test (60 mẫu duy nhất / vị trí, 180 mẫu tổng)

| Sentiment Clause Position | N | Simple RNN Acc | LSTM Acc | GRU Acc |
|---|---:|---:|---:|---:|
| Start | 60 | 0.6167 | 0.9667 | 0.9667 |
| Middle | 60 | 0.7167 | 0.8500 | 0.9000 |
| End | 60 | 0.7500 | 0.7167 | 0.7833 |

## 6. AI Usage Policy (Minh bạch sử dụng AI)
- **Phạm vi hỗ trợ kỹ thuật của AI**: Gỡ lỗi pipeline huấn luyện (`pack_padded_sequence`, loại bỏ data leakage, sửa bug inference checkpoint chưa train), cấu trúc hóa code kiểm thử `rnn_cell.py`, trực quan hóa biểu đồ (`learning_curves.png`, `confusion_matrix.png`, `exp5_plots.png`, `exp6_position_plot.png`), xuất `results.csv` và chuẩn hóa `README.md`.
- **Phạm vi bắt buộc sinh viên tự thực hiện**: Toàn bộ phần tính toán tay (`calculations.md`), dự đoán trước thực nghiệm (`prediction.md`), phân tích lỗi dựa trên các mẫu test thật (`error_analysis.md`), tổng kết phản tư (`reflection.md`) và các mục `[STUDENT_TODO]` trong `sequence_classification.ipynb`.
