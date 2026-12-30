# LAB 07 — Transformer Architecture

Bài lab phân loại cảm xúc IMDb bằng Transformer Encoder tự triển khai (không dùng `nn.MultiheadAttention` hay `nn.TransformerEncoderLayer`) và đối chiếu với LSTM. Notebook đã lưu kết quả các bài 11–12, 19–23 và 25; báo cáo phân tích lỗi và đối chiếu dự đoán nằm trong các file Markdown riêng.

## Cấu trúc thư mục

```text
lab07/
├── README.md
├── transformer_classification.ipynb  # Code, bảng và output thực nghiệm
├── positional_encoding.py            # Sinusoidal PE (hàm + nn.Module) kèm unit tests
├── transformer_block.py              # MultiHeadSelfAttention & TransformerBlock tự ghép (dropout cấu hình được)
├── positional_encoding.png           # Ảnh deliverable chính (đồng bộ từ images/)
├── attention_heads.png               # Ảnh deliverable chính (đồng bộ từ images/)
├── learning_curves.png               # Ảnh deliverable chính (đồng bộ từ images/)
├── confusion_matrix.png              # Ảnh deliverable chính (đồng bộ từ images/)
├── calculations.md
├── prediction.md
├── error_analysis.md
├── reflection.md
├── results.csv                       # 10 lượt train độc lập
├── images/                           # Toàn bộ biểu đồ chính và bổ sung
└── artifacts/
    ├── experiments_19_22/            # Checkpoint, JSON, metric và diversity
    ├── experiment_25/                # Checkpoint và kết quả Mean/CLS-style
    ├── error_analysis/               # Dự đoán test và tensor attention 6 mẫu
    └── summary/                      # Dữ liệu vẽ hình và manifest nguồn
```

Bốn ảnh deliverable chính được đặt tại **root `lab07/`** và giữ bản đồng bộ trong **`images/`** để bảo toàn mọi liên kết hiện có. Các ảnh bổ sung nằm trong `images/`.

## Bốn hình chính

| Hình | Root `lab07/` | Bản trong `images/` | Nội dung | Dữ liệu gốc |
|---|---|---|---|---|
| Positional encoding | [positional_encoding.png](positional_encoding.png) | [images/positional_encoding.png](images/positional_encoding.png) | PE minh họa `d_model=4, pos=0,1,2` | [Ma trận PE](artifacts/summary/positional_encoding.npz) |
| Attention heads | [attention_heads.png](attention_heads.png) | [images/attention_heads.png](images/attention_heads.png) | Layer 1, 4 heads, validation index 86, loại PAD | [Tensor attention](artifacts/summary/validation_attention.pt) |
| Learning curves | [learning_curves.png](learning_curves.png) | [images/learning_curves.png](images/learning_curves.png) | Loss/F1 train và validation qua 3 epochs, Transformer/LSTM | [History từng epoch](artifacts/summary/training_history.csv) |
| Confusion matrix | [confusion_matrix.png](confusion_matrix.png) | [images/confusion_matrix.png](images/confusion_matrix.png) | 25.000 test, Transformer chuẩn 4 heads/T=128 | [Ma trận đếm](artifacts/summary/confusion_matrix.csv), [dự đoán từng mẫu](artifacts/error_analysis/test_predictions.csv) |

Bốn hình này đều được xuất từ dữ liệu thực nghiệm thật. Confusion matrix có hàng là nhãn thật, cột là nhãn dự đoán; thứ tự Negative, Positive (`TN=9712, FP=2788, FN=1940, TP=10560`, `accuracy=0.81088`).

## Các hình bổ sung

| Nội dung | File trong `images/` |
|---|---|
| Số heads: F1 và thời gian | [heads_f1_time.png](images/heads_f1_time.png) |
| Diversity trên 3 câu validation | [Mẫu 1](images/attention_example_1.png), [mẫu 2](images/attention_example_2.png), [mẫu 3](images/attention_example_3.png) |
| Transformer so với LSTM | [transformer_vs_lstm_learning_curves.png](images/transformer_vs_lstm_learning_curves.png) |
| Sequence length | [length_f1_time_memory.png](images/length_f1_time_memory.png) |
| Mean so với CLS-style pooling | [pooling_comparison.png](images/pooling_comparison.png) |
| Attention của 3 mẫu đúng và 3 mẫu sai | Sáu file `error_attention_test_*.png`, được liên kết trong [error_analysis.md](error_analysis.md) |

## Mô-đun lõi và kiểm thử nhanh (CPU)

- [positional_encoding.py](positional_encoding.py): triển khai hàm `sinusoidal_positional_encoding(max_len, d_model, dtype, device)` và lớp `SinusoidalPositionalEncoding(nn.Module)` (buffer `pe` shape `(1, max_len, d_model)`, hỗ trợ `float32`/`float64`, tương thích `strict=True` với `position.pe` trong các checkpoint đã lưu). Chạy `python -B positional_encoding.py` để kiểm chứng khớp 100% giá trị tính tay `d_model=4, pos=0,1,2` trong `calculations.md`, tính phân biệt theo vị trí, không có NaN/Inf và bảo toàn shape/gradient.
- [transformer_block.py](transformer_block.py): triển khai `MultiHeadSelfAttention` và `TransformerBlock` (Post-LayerNorm, tham số `dropout: float = 0.1` cấu hình được, tương thích 100% với toàn bộ checkpoint `.pt` đã lưu). Chạy `python -B transformer_block.py` để kiểm chứng shape, gradient hữu hạn, permutation equivariance và bắt lỗi cấu hình không hợp lệ.

## Dữ liệu và kết quả

Dùng `stanfordnlp/imdb` như LAB 05: 20.000 train, 5.000 validation, 25.000 test chính thức; seed 42. Tokenizer `lower().split()`, vocabulary chỉ fit trên train. Chi tiết split/vocabulary nằm trong [data_protocol.json](artifacts/experiments_19_22/data_protocol.json).

[results.csv](results.csv) chỉ giữ metric và cấu hình tổng hợp, **một hàng cho mỗi lượt train độc lập** (10 lượt). Checkpoint 4 heads/T=128 được tái sử dụng ở nhiều bài nhưng không đếm lại thành lượt train mới. Accuracy, macro Precision/Recall/F1 và tỷ lệ token giữ lại ở dạng 0–1. Hai cấu hình pooling bài 25 đều có `[CLS]`, khác baseline không `[CLS]` của bài 19.

Tensor attention, ma trận PE, loss từng epoch và nhãn/dự đoán từng mẫu được giữ riêng trong `artifacts/summary/` để có thể vẽ lại mà không cần huấn luyện lại. Xem [nguồn dữ liệu từng hình](artifacts/summary/README.md), [manifest kiểm tra](artifacts/summary/manifest.json) và [bản đồ đường dẫn ảnh cũ/mới](artifacts/summary/image_locations.json).

Thời gian huấn luyện giữ nguyên từ lần chạy thực tế và có bao gồm validation. Bài 19–22 không warm-up riêng; bài 25 warm-up một bước rồi reset trọng số/optimizer/seed trước khoảng đo. Kết quả này đo với một seed trên NVIDIA GeForce RTX 5060 Ti, không phải kết luận tốc độ cho mọi phần cứng.

## Notebook và báo cáo

- [transformer_classification.ipynb](transformer_classification.ipynb): giữ nguyên chỉ số 72 cell để bảo toàn mọi trích dẫn trong báo cáo. Các bài 11–12 và mô hình bài 19–25 đều import trực tiếp từ `positional_encoding.py` và `transformer_block.py` (0 lời gọi `nn.MultiheadAttention` hay `nn.TransformerEncoderLayer`).
- [prediction.md](prediction.md): dự đoán ban đầu trước thí nghiệm, không sửa theo kết quả.
- [error_analysis.md](error_analysis.md): bằng chứng thực tế và heatmap của 6 mẫu test.
- [reflection.md](reflection.md): đối chiếu dự đoán và khai báo hỗ trợ AI.
- [calculations.md](calculations.md): bài tập tính tay do sinh viên tự thực hiện/xác minh.

## Reproducibility Log & AI Usage Policy

### Reproducibility Log
- **Seed & Split cố định:** `seed = 42`; split IMDb 20.000/5.000/25.000 khóa bằng SHA256 trong `artifacts/experiments_19_22/data_protocol.json`.
- **Checkpoints IMDb đã lưu (không huấn luyện lại):** lưu tại `artifacts/experiments_19_22/` và `artifacts/experiment_25/`; đã xác minh nạp thành công checkpoint `transformer_h4_t128_fac251c06717.pt` trên CPU với `strict=True` bằng `SinusoidalPositionalEncoding` + `TransformerBlock` (`max_abs_diff` buffer `pe` = `0.0`, tái lập `validation_attention.pt` với sai số float32 `3.87e-7`).
- **Kiểm chứng CPU đã chạy:**
  - `python -B lab07/positional_encoding.py` → PASS toàn bộ unit tests (a–d).
  - `python -B lab07/transformer_block.py` → PASS toàn bộ kiểm tra shape, backward/gradient, permutation equivariance và `ValueError`.
  - Chạy lại các cell CPU Bài 11 (Cells 32, 34, 36) và Bài 12 (Cells 39, 41, 43) dùng `sinusoidal_positional_encoding` + `MultiHeadSelfAttention` (không retrain các cell GPU Bài 19–25).
  - Xác minh trực tiếp `artifacts/summary/validation_attention.pt` và sửa lỗi đọc nhầm cột ở Cell 52 (`2:know` → `3:why`, trọng số trung bình `0.4163`).

### AI Usage Policy (minh bạch phạm vi hỗ trợ)
- **Phần hỗ trợ kỹ thuật đã thực hiện:** chuẩn hóa mô-đun `positional_encoding.py`, mở rộng tham số `dropout` trong `transformer_block.py`, thay thế hoàn toàn `nn.MultiheadAttention` trong notebook bằng `MultiHeadSelfAttention` tự triển khai, chạy kiểm chứng unit tests/cell CPU, đồng bộ 4 ảnh deliverable ra root `lab07/`, dọn file thừa và đối chiếu số liệu từ artifacts thật.
- **Phần sinh viên cần tự thực hiện độc lập (KHÔNG viết thay):**
  1. Bổ sung nội dung **LayerNorm** vào Mục 15 của [calculations.md](calculations.md).
  2. Tự diễn giải các attention heads và rà soát các mục `[STUDENT_TODO]` trong [transformer_classification.ipynb](transformer_classification.ipynb) (đối chiếu với [prediction.md](prediction.md)).
  3. Hoàn thiện phần `TODO` phân tích learning curves & confusion matrix ở Mục 6 của [error_analysis.md](error_analysis.md).
  4. Tự viết Mục 29 (*Reflection & Individual Learning Check*) và cập nhật xác nhận cá nhân trong [reflection.md](reflection.md).
