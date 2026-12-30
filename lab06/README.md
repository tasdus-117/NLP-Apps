# Lab 06 — Self-Attention Mechanism (NumPy & Custom PyTorch)

## Tổng quan
Lab 06 triển khai cơ chế **Scaled Dot-Product Attention** và **Self-Attention** từ đầu (không sử dụng `torch.nn.MultiheadAttention` hay `keras.layers.Attention`), khảo sát định lượng ảnh hưởng của hệ số tỷ lệ $\sqrt{d_k}$ và nhiệt độ $T$, so sánh **LSTM** với **Self-Attention** trên bài toán phân loại cảm xúc **IMDb (25,000 mẫu test)**, đồng thời đo thực tế chi phí thời gian và bộ nhớ GPU theo độ dài chuỗi $T$.

---

## Cấu trúc thư mục

```text
lab06/
├── attention_numpy.py            # Cài đặt NumPy thuần: softmax, entropy, scaled_dot_product_attention, self_attention_numpy + smoke tests
├── self_attention.ipynb          # Notebook thực nghiệm đầy đủ (đã chạy sạch 0 lỗi)
├── results.csv                   # Bảng tổng hợp kết quả thật (Scaling, Temperature, IMDb 25k Test, Exp 5 GPU Cost)
├── confusion_matrix.png          # Ma trận nhầm lẫn thật của SelfAttentionClassifier trên 25,000 mẫu test IMDb (2 lớp)
├── attention_heatmap.png         # Attention Heatmap thật trích từ SelfAttentionClassifier đã train (đã loại <PAD>)
├── calculations.md               # Bài tập tính toán bằng tay của sinh viên
├── prediction.md                 # Dự đoán trước thực nghiệm của sinh viên
├── error_analysis.md             # Phân tích lỗi của sinh viên
├── reflection.md                 # Phản tư & so sánh Lab05 vs Lab06 của sinh viên
├── README.md                     # Tài liệu hướng dẫn & Reproducibility Log
├── results_csv/
│   ├── results.csv                       # Bản đồng bộ của results.csv tại root
│   ├── results_scaling_temperature.csv   # Kết quả chi tiết Exp 2B (Scaling d_k & Temperature T)
│   ├── results_exp4_attention.csv        # So sánh LSTMClassifier vs SelfAttentionClassifier trên IMDb 25k test
│   ├── results_exp5_attention_cost.csv   # Benchmark thời gian & Peak GPU Memory theo T trên GPU
│   └── imdb_error_audit_samples.csv      # 4 mẫu dự đoán đúng & 8 mẫu dự đoán sai thật trên IMDb test (kèm top-5 attention tokens)
└── results_img/
    ├── attention_visualization.png              # Exp 1: Phân phối trọng số attention (NumPy)
    ├── exp2_query_sensitivity.png               # Exp 2: Thay đổi phân phối khi đổi Query
    ├── exp_scaling_temperature.png              # Exp 2B: Scaling (Unscaled vs Scaled) & Temperature (T)
    ├── experiment_3_attention_visualization.png # Exp 3: Minh họa toy self-attention (NumPy)
    ├── results_exp4_attention_table.png         # Exp 4: So sánh metrics & chi phí train LSTM vs Self-Attention
    ├── confusion_matrix.png                     # Bản đồng bộ của confusion_matrix.png tại root
    ├── exp5_attention_cost.png                  # Exp 5: Thời gian Fwd+Bwd (ms) & Peak GPU Memory (MB) theo T
    └── attention_heatmap.png                    # Bản đồng bộ của attention_heatmap.png tại root
```

---

## Reproducibility Log

| Thành phần | Cấu hình ghi nhận |
| :--- | :--- |
| **Phần cứng GPU** | NVIDIA GeForce RTX 5060 Ti (17.07 GB VRAM) |
| **Phần mềm** | Python `3.12.0`, PyTorch `2.14.0+cu132`, NumPy `2.5.2`, Pandas `3.0.6`, scikit-learn `1.9.1`, datasets `5.1.0` |
| **Dataset** | `stanfordnlp/imdb` (nạp offline từ HuggingFace cache cục bộ: `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`) |
| **Phân chia dữ liệu** | Train: `20,000` / Val: `5,000` (phân tầng từ `train` gốc, `seed=42`) / Test: `25,000` (độc lập) |
| **Tiền xử lý & Từ điển** | Làm sạch thẻ `<br />`, tách từ regex `[a-z]+(?:'[a-z]+)?`, từ điển `20,000` token (`<PAD>=0`, `<UNK>=1`) xây dựng **duy nhất trên tập train** |
| **Siêu tham số Exp 4** | `MAX_LEN=128`, `EMBED_DIM=128`, `HIDDEN_DIM=128`, `BATCH_SIZE=128`, `EPOCHS=6`, `Adam(lr=1e-3, weight_decay=1e-5)`, `dropout=0.3`, chọn checkpoint tốt nhất theo **Val Macro-F1** |
| **Ràng buộc kỹ thuật** | Không gọi `torch.nn.MultiheadAttention` hay `keras.layers.Attention` ở bất kỳ file nào; `LSTMClassifier` dùng `pack_padded_sequence`; `SelfAttentionClassifier` dùng `q_proj/k_proj/v_proj`, `torch.bmm`, `masked_fill` trên padding keys và **masked mean pooling** |

---

## Hướng dẫn chạy lại

### 1. Chạy unit/smoke tests cho cài đặt NumPy thuần
```bash
python -B attention_numpy.py
```
Kiểm tra: (a) chuẩn hóa tổng trọng số = `1.0`, (b) ổn định số học với logits `1e4`, (c) masking an toàn không gây `NaN`, (d) ảnh hưởng của Temperature `T=0.5, 1.0, 2.0`, (e) nhất quán 2D/3D batch và khớp lời giải Bài 21 (`calculations.md`). Lệnh mặc định **không** ghi đè `results.csv` (có thể truyền `--export <path>` nếu muốn xuất bảng Bài 21).

### 2. Thực thi trọn vẹn Jupyter Notebook
```bash
# Trên Windows PowerShell (offline cache)
$env:HF_HUB_OFFLINE="1"; $env:HF_DATASETS_OFFLINE="1"
jupyter nbconvert --to notebook --execute --inplace self_attention.ipynb
```

---

## Tóm tắt kết quả thực nghiệm thật

### 1. Exp 2B — Scaling ($d_k$) trên $Q, K \sim \mathcal{N}(0, 1)$ ($B=64, T=16$)
| $d_k$ | Unscaled Var | Scaled Var | Unscaled Max Weight | Scaled Max Weight | Unscaled Entropy (nats) | Scaled Entropy (nats) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4 | 4.0359 | 1.0090 | 0.4308 | 0.2379 | 1.7523 | 2.3742 |
| 16 | 16.0290 | 1.0018 | 0.6833 | 0.2395 | 0.9182 | 2.3714 |
| 64 | 65.7788 | 1.0278 | 0.8491 | 0.2508 | 0.3921 | 2.3470 |
| 256 | 258.4045 | 1.0094 | 0.9254 | 0.2512 | 0.1898 | 2.3478 |
| 512 | 510.4383 | 0.9969 | 0.9427 | 0.2452 | 0.1375 | 2.3610 |

### 2. Exp 2B — Temperature ($T$) trên $\mathbf{s}=[1,2,3]$ (`calculations.md`) và điểm số Exp 1
| Temperature ($T$) | `s=[1,2,3]` Max Weight | `s=[1,2,3]` Entropy (nats) | Exp 1 Max Weight (`good`) | Exp 1 Entropy (nats) |
| :---: | :---: | :---: | :---: | :---: |
| 0.25 | 0.9817 | 0.0930 | 0.9769 | 0.1353 |
| 0.50 | 0.8668 | 0.4411 | 0.7639 | 0.9303 |
| 1.00 | 0.6652 | 0.8324 | 0.4161 | 1.8435 |
| 2.00 | 0.5065 | 1.0202 | 0.2290 | 2.1885 |
| 5.00 | 0.4018 | 1.0854 | 0.1431 | 2.2854 |

### 3. Exp 4 — LSTM vs Self-Attention trên `stanfordnlp/imdb` (25,000 mẫu test)
| Model | Best Epoch | Val Macro-F1 | Test Accuracy | Test Macro-P | Test Macro-R | Test Macro-F1 | Train Time (s) | Peak GPU (MB) | Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LSTMClassifier` | 6 | 0.7904 | 0.7917 | 0.8082 | 0.7917 | 0.7889 | 11.065 | 208.76 | 2,692,225 |
| `SelfAttentionClassifier` | 6 | 0.8356 | 0.8217 | 0.8218 | 0.8217 | 0.8217 | 3.311 | 190.07 | 2,609,921 |

- **Confusion Matrix (`SelfAttentionClassifier`, $n=25,000$):** `TN = 10,345 (82.8%)`, `FP = 2,155 (17.2%)`, `FN = 2,302 (18.4%)`, `TP = 10,198 (81.6%)`. Xem chi tiết tại `confusion_matrix.png`.

### 4. Exp 5 — Chi phí thực tế theo độ dài chuỗi $T$ trên RTX 5060 Ti ($B=16, d=128$)
| Sequence Length ($T$) | Matrix Shape | Elements ($T^2$) | Relative $T^2$ (vs $T=32$) | Fwd+Bwd Time (ms) | Peak GPU (MB) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 32 | $32 \times 32$ | 1,024 | 1.0× | 0.6747 | 107.46 |
| 64 | $64 \times 64$ | 4,096 | 4.0× | 0.7125 | 109.71 |
| 128 | $128 \times 128$ | 16,384 | 16.0× | 0.7475 | 114.58 |
| 256 | $256 \times 256$ | 65,536 | 64.0× | 0.7379 | 131.58 |
| 512 | $512 \times 512$ | 262,144 | 256.0× | 1.5507 | 189.58 |
| 1024 | $1024 \times 1024$ | 1,048,576 | 1024.0× | 6.4544 | 401.58 |

---

## Tài liệu tham khảo
1. Vaswani et al. (2017), *Attention Is All You Need*, NeurIPS 2017.
2. Jain & Wallace (2019), *Attention is not Explanation*, NAACL-HLT 2019.

---

## Chính sách sử dụng AI (AI Usage Policy)
- **Phạm vi hỗ trợ kỹ thuật:** Công cụ AI được dùng để hỗ trợ kiểm thử đơn vị (`attention_numpy.py`), sửa lỗi mã nguồn/đường dẫn/đo hiệu năng GPU trong `self_attention.ipynb`, và chuẩn hóa định dạng bảng biểu/README.
- **Phần tự thực hiện của sinh viên:** Toàn bộ bài giải tính tay (`calculations.md`), dự đoán trước thực nghiệm (`prediction.md`), diễn giải lỗi và phân tích trọng số attention (`error_analysis.md`), cũng như phản tư cá nhân (`reflection.md`) thuộc phạm vi tự làm của sinh viên. Mọi diễn giải từ attention heatmap cần tuân thủ nguyên tắc *Attention is not Explanation* (chỉ đặt giả thuyết, không kết luận nhân quả tuyệt đối).
