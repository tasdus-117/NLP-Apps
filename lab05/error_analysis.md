# LAB 05 — Error Analysis & Learning Curves Interpretation (Dữ liệu thật từ Best Packed GRU)

> **Nguồn dữ liệu:** Toàn bộ bảng kết quả, lịch sử Learning Curves, Confusion Matrix và 10 mẫu dự đoán thật (3 đúng + 7 sai) bên dưới được trích trực tiếp từ `sequence_classification.ipynb` (áp dụng `pack_padded_sequence` để xử lý post-padding `<PAD>` trên tập IMDb 20,000 train / 5,000 val / 25,000 test).

## 1. Bảng tổng hợp kết quả (`lab05/results.csv`)

| Experiment | Model | Representation | Max_Length | Pct_Tokens_Retained | Params | Best_Epoch | Train_Time_s | Peak_GPU_Mem_MB | Val_Loss | Test_Accuracy | Test_Precision_Macro | Test_Recall_Macro | Test_Macro_F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exp3_Baseline | TF-IDF + LogisticRegression | TF-IDF (1-2 gram, 20k) | — | 100.00 | 20,001 | — | 13.55 | 0.00 | 0.2696 | 0.8999 | 0.9000 | 0.8999 | 0.8999 |
| Exp4_Arch | Simple RNN | Embedding(128) + Packed Simple RNN | 200 | 68.73 | 2,593,153 | 7 | 59.07 | 155.75 | 0.5461 | 0.7326 | 0.7360 | 0.7326 | 0.7317 |
| Exp4_Arch | LSTM | Embedding(128) + Packed LSTM | 200 | 68.73 | 2,692,225 | 8 | 40.33 | 190.49 | 0.4057 | 0.8444 | 0.8464 | 0.8444 | 0.8441 |
| Exp4_Arch | GRU | Embedding(128) + Packed GRU | 200 | 68.73 | 2,659,201 | 8 | 40.54 | 190.32 | 0.3683 | 0.8609 | 0.8610 | 0.8609 | 0.8609 |
| Exp5_SeqLen | GRU (max_len=50) | Embedding(128) + Packed GRU | 50 | 21.55 | 2,659,201 | 8 | 14.15 | 136.89 | 0.5304 | 0.7632 | 0.7640 | 0.7632 | 0.7631 |
| Exp5_SeqLen | GRU (max_len=100) | Embedding(128) + Packed GRU | 100 | 41.62 | 2,659,201 | 6 | 22.54 | 156.35 | 0.4249 | 0.8170 | 0.8172 | 0.8170 | 0.8169 |
| Exp5_SeqLen | GRU (max_len=200) | Embedding(128) + Packed GRU | 200 | 68.73 | 2,659,201 | 8 | 40.54 | 190.32 | 0.3683 | 0.8609 | 0.8610 | 0.8609 | 0.8609 |

---

## 2. Dữ liệu Learning Curves theo Epoch (Exp 4, `max_len=200`)

### Simple RNN (`Best Epoch = 7`)
| Epoch | Train Loss | Val Loss | Val Acc | Val Macro-F1 |
|---:|---:|---:|---:|---:|
| 1 | 0.6962 | 0.6871 | 0.5500 | 0.5485 |
| 2 | 0.6630 | 0.6625 | 0.6092 | 0.6044 |
| 3 | 0.6470 | 0.6480 | 0.6332 | 0.6192 |
| 4 | 0.6075 | 0.6062 | 0.6804 | 0.6797 |
| 5 | 0.5789 | 0.5806 | 0.7192 | 0.7187 |
| 6 | 0.5435 | 0.6914 | 0.6780 | 0.6777 |
| 7 | 0.5314 | 0.5461 | 0.7442 | 0.7430 |
| 8 | 0.4985 | 0.5360 | 0.7426 | 0.7426 |

### LSTM (`Best Epoch = 8`)
| Epoch | Train Loss | Val Loss | Val Acc | Val Macro-F1 |
|---:|---:|---:|---:|---:|
| 1 | 0.6722 | 0.7807 | 0.5692 | 0.5272 |
| 2 | 0.5973 | 0.5479 | 0.7368 | 0.7363 |
| 3 | 0.5241 | 0.5799 | 0.7480 | 0.7475 |
| 4 | 0.4324 | 0.4700 | 0.8186 | 0.8181 |
| 5 | 0.3663 | 0.4481 | 0.8426 | 0.8425 |
| 6 | 0.3128 | 0.4349 | 0.8496 | 0.8496 |
| 7 | 0.2765 | 0.5024 | 0.8408 | 0.8407 |
| 8 | 0.2487 | 0.4057 | 0.8590 | 0.8589 |

### GRU (`Best Epoch = 8`, Best Neural Model)
| Epoch | Train Loss | Val Loss | Val Acc | Val Macro-F1 |
|---:|---:|---:|---:|---:|
| 1 | 0.6657 | 0.6018 | 0.6790 | 0.6752 |
| 2 | 0.5491 | 0.6254 | 0.7306 | 0.7306 |
| 3 | 0.4295 | 0.3967 | 0.8274 | 0.8267 |
| 4 | 0.3361 | 0.3773 | 0.8572 | 0.8572 |
| 5 | 0.2755 | 0.3609 | 0.8552 | 0.8543 |
| 6 | 0.2322 | 0.3748 | 0.8688 | 0.8685 |
| 7 | 0.2039 | 0.3298 | 0.8780 | 0.8779 |
| 8 | 0.1747 | 0.3683 | 0.8804 | 0.8804 |

---

## 3. Experiment 6 & Application Demo Summary

### Experiment 6 — Long-Range Position Test (60 mẫu duy nhất / vị trí, chiều dài 98–113 tokens)
| Position | N | Simple RNN Acc / Macro-F1 | LSTM Acc / Macro-F1 | GRU Acc / Macro-F1 |
|---|---:|---:|---:|---:|
| Start | 60 | 0.6167 / 0.6033 | 0.9667 / 0.9667 | 0.9667 / 0.9666 |
| Middle | 60 | 0.7167 / 0.7068 | 0.8500 / 0.8500 | 0.9000 / 0.8996 |
| End | 60 | 0.7500 / 0.7377 | 0.7167 / 0.7166 | 0.7833 / 0.7828 |

### Application Demo (Best GRU Checkpoint, Epoch 8)
| Case | Tokens | Prediction | P(Positive) |
|---|---:|---|---:|
| Short Positive | 15 | Positive | 0.9893 |
| Short Negative | 17 | Negative | 0.0010 |
| Negation (Positive) | 16 | Positive | 0.9681 |
| Contrast (Neg -> Pos) | 17 | Positive | 0.6596 |
| Contrast (Pos -> Neg) | 17 | Negative | 0.1698 |
| Long Mixed -> Positive | 35 | Positive | 0.6472 |

---

## 4. Thống kê Confusion Matrix & Mẫu dự đoán thật từ 25,000 test IMDb (Best GRU)

- **Tổng đúng:** `21,523 / 25,000` (`86.09%`) | **Tổng sai:** `3,477 / 25,000` (`13.91%`)
- **Confusion Matrix:** `TN = 10,831 (43.32%)`, `FP = 1,669 (6.68%)`, `FN = 1,808 (7.23%)`, `TP = 10,692 (42.77%)`
- **Tỷ lệ lỗi theo trạng thái cắt chuỗi (`max_length = 200`):**
  - Mẫu **không bị cắt** (`token_len <= 200`): tỷ lệ lỗi **11.03%**
  - Mẫu **bị cắt** (`token_len > 200`): tỷ lệ lỗi **18.17%**

### 4.1 Ba (03) mẫu dự đoán ĐÚNG thật

1. **`test_idx = 16536`** | `true_label = 1 (Positive)` | `pred_label = 1 (Positive)` | `prob_pos = 0.9999` | `token_len = 151` | `truncated = False`
   > "We saw La Spettatrice last night @ the Chicago International Film Festival & we were both immensely moved by it. This is a haunting tale of loneliness & missed connection in which the longing for intimacy conflicts with our fear of revealing too much about ourselves to another. The three leads (Barbora Bobulova as Valeria, Brigitte Catillon as Flavia, Andrea Renzi as Massimo) are all excellent and the dynamic between..."

2. **`test_idx = 1847`** | `true_label = 0 (Negative)` | `pred_label = 0 (Negative)` | `prob_pos = 0.0002` | `token_len = 137` | `truncated = False`
   > "This is one of the worst movies EVER made. I can't believe how bad it was. I was shocked at the awfulness of the "ghoulies" masks. They are OBVIOUSLY Halloween masks! The mouths don't even move when they talk!!!!! Why did they feel the need to make the ghoulies comical and goofy? Whenever they do anything there seems to be this circus-like music and overused BONK and BOING noises when they hit people. The bondage dom..."

3. **`test_idx = 21132`** | `true_label = 1 (Positive)` | `pred_label = 1 (Positive)` | `prob_pos = 0.9961` | `token_len = 2246` | `truncated = True`
   > "There's a sign on The Lost Highway that says:  *MAJOR SPOILERS AHEAD*  (but you already knew that, didn't you?)  Since there's a great deal of people that apparently did not get the point of this movie, I'd like to contribute my interpretation of why the plot makes perfect sense. As others have pointed out, one single viewing of this movie is not sufficient. If you have the DVD of MD, you can "cheat" by looking at Da..."

### 4.2 Bảy (07) mẫu dự đoán SAI thật (để sinh viên tự phân tích nguyên nhân trong `error_analysis.md`)

1. **`test_idx = 22752`** | `true_label = 1 (Positive)` | `pred_label = 0 (Negative)` | `prob_pos = 0.0017` | `token_len = 287` | `truncated = True` *(bị cắt ở token 200)*
   - Đầu review:
     > "This film revolves around an Arabian leader (Amir) who dies and wants to live on. So a Dr. Lloyd Trenton is being paid to transplant Amirs brain into a "willing" participant. But in the Doctors basement his dwarf assistant Dorro (Angelo Rossitto) drains young girls blood for the doctors purposes. So meanwhile Doctor Llyod pays a man to kill the people who assisted Amir into the country (Which is Reed Hadley, Grant Wi..."
   - Cuối review (bị mất do truncation):
     > "...dy (I think) say that it shall be a new country blah blah.  I still don't get the ending but overall this was a very enjoyable piece of smelly cheese.This film features Grant Williams in his second to last film roll. I recommend it for any fan of Al Adamson or if you like Brains."

2. **`test_idx = 19824`** | `true_label = 1 (Positive)` | `pred_label = 0 (Negative)` | `prob_pos = 0.0026` | `token_len = 345` | `truncated = True` *(bị cắt ở token 200)*
   - Đầu review:
     > "Jack Frost 2, is probably the most cheesiest movie I have ever seen in my life. The complete title of the film, is Jack Frost 2: Revenge of the Mutant Killer Snowman. Horror movie fans that have a taste for campy story lines, will be delighted to watch this. This film was straight to video, and for good reasons. Here's why: The acting, was so atrocious, and so terrible, that it could cause one to cry. The main charac..."
   - Cuối review (bị mất do truncation):
     > "...cts weren't very good either. Here's the good points: Jack Frost 2 has lots of blood, that looks pretty realistic. Even though this movie is flawed to hell, it is still entertaining. Overall, Jack Frost 2 is an enjoyable horror movie. The first one was better though. 7 out of 10."

3. **`test_idx = 9377`** | `true_label = 0 (Negative)` | `pred_label = 1 (Positive)` | `prob_pos = 0.9987` | `token_len = 413` | `truncated = True` *(bị cắt ở token 200)*
   - Đầu review:
     > "I know this film was shown on local TV when I was a kid, but I can't remember whether I watched it or not; seeing it now, considering how utterly forgettable it is, I still don't know – so I counted it as a first viewing! There have been several films featuring the title character, a creation of visionary French author Jules Verne; these include: 20,000 LEAGUES UNDER THE SEA (1954; with James Mason in the role), MAST..."
   - Cuối review (bị mất do truncation):
     > "...or whatever reason, Nemo is obsessed with locating the famed Lost Continent).  By the way, having been reduced from a three-part mini-series for theatrical exhibition, the film obviously feels choppy – though one is still able to discern where one episode ended and another began."

4. **`test_idx = 12061`** | `true_label = 0 (Negative)` | `pred_label = 1 (Positive)` | `prob_pos = 0.9994` | `token_len = 81` | `truncated = False`
   > "This movie was pure genius. John Waters is brilliant. It is hilarious and I am not sick of it even after seeing it about 20 times since I bought it a few months ago. The acting is great, although Ricki Lake could have been better. And Johnny Depp is magnificent. He is such a beautiful man and a very talented actor. And seeing most of Johnny's movies, this is probably my favorite. I give it 9.5/10. Rent it today!..."

5. **`test_idx = 3547`** | `true_label = 0 (Negative)` | `pred_label = 1 (Positive)` | `prob_pos = 0.9994` | `token_len = 175` | `truncated = False`
   > "Given this film's incredible reviews I was expecting something truly exceptional. It certainly starts well with witty and sharp dialogue, and a fine cast in place. A series of Robert Altman-style interwoven stories reel the viewer in with some compelling scenes. I found it gripping entertainment right through to the second half of the film when sadly, it collapses like a pack of cards. A series of ludicrous coinciden..."

6. **`test_idx = 21180`** | `true_label = 1 (Positive)` | `pred_label = 0 (Negative)` | `prob_pos = 0.0020` | `token_len = 131` | `truncated = False`
   > "Nothing is worse than the genocides of our world's history. This film attempts to describe the horror faced by one particular family - a common narrative device - in the atomic bomb world of Hiroshima. The most memorable parts are the graphic and saddening images that the people of Hiroshima face in the aftermath of war. The story, however, becomes more concerned with the effect on a specific group of people and how ..."

7. **`test_idx = 22336`** | `true_label = 1 (Positive)` | `pred_label = 0 (Negative)` | `prob_pos = 0.0023` | `token_len = 122` | `truncated = False`
   > "The Standard bearer of all movie serials, the definite good guy - Flash Gordon - versus Bad Guy - Ming the Merciless. Though the special effects seem awful by today's standards, for 1936 they were top notch. But the essence of the story is the battle between Earthman Flash Gordon (Buster Crabbe) versus Emporer Ming of Mongo (Charles Middleton). Crabbe and Middleton are terrific in their parts. And the supporting char..."

---

## Phần tự phân tích của sinh viên

### 1. Diễn giải `learning_curves.png` & `confusion_matrix.png` (RNN vs LSTM vs GRU, 8 epochs)

#### A. Phân tích đường cong học tập (`learning_curves.png`, Exp 4, `max_len = 200`)
- **Tốc độ hội tụ và hiệu năng giữa 3 kiến trúc:**
  - **GRU** hội tụ nhanh và ổn định nhất: chỉ sau 3 epoch, `Val Loss` giảm mạnh từ `0.6018` xuống `0.3967` và `Val Macro-F1` vọt từ `0.6752` lên `0.8267`. Đến epoch 8 (best checkpoint), GRU đạt `Val Macro-F1 = 0.8804` và `Test Macro-F1 = 0.8609` (Test Accuracy `0.8609`).
  - **LSTM** khởi đầu chậm hơn ở epoch 1 (`Val Loss = 0.7807`, `Val Macro-F1 = 0.5272`) nhưng cải thiện rõ rệt từ epoch 2 (`0.7363`) đến epoch 4 (`0.8181`) và đạt đỉnh tại epoch 8 (`Val Loss = 0.4057`, `Val Macro-F1 = 0.8589`, `Test Macro-F1 = 0.8441`). Cấu trúc 3 cổng cùng trạng thái ô nhớ riêng $c_t$ có nhiều tham số hồi quy hơn (`2,692,225` so với `2,659,201` của GRU) nên cần thêm bước cập nhật để ổn định trong 8 epoch.
  - **Simple RNN** hội tụ chậm và kém ổn định nhất: `Train Loss` chỉ giảm chậm từ `0.6962` xuống `0.4985`, xuất hiện nhịp dao động tăng đột biến `Val Loss` tại epoch 6 (`0.6914`, `Val Macro-F1` tụt từ `0.7187` xuống `0.6777`), và chỉ đạt `Test Macro-F1 = 0.7317` tại best epoch 7 — thấp hơn LSTM `-11.24` điểm phần trăm và thấp hơn GRU `-12.92` điểm phần trăm. Điều này phản ánh hạn chế truyền thông tin qua chuỗi dài ~200 token khi không có cơ chế cổng điều tiết.
- **Chênh lệch Train Loss vs Val Loss (dấu hiệu overfitting):**
  - Ở **Simple RNN**, `Train Loss` (`0.4985`) và `Val Loss` (`0.5360`) cùng dừng ở mức cao tại epoch 8 — đây là biểu hiện **underfitting** (mô hình không đủ năng lực biểu diễn chuỗi dài) hơn là overfitting.
  - Ở **LSTM**, từ epoch 5–8 `Train Loss` giảm đều (`0.3663 → 0.2487`) trong khi `Val Loss` giảm chậm và có nhịp nảy tại epoch 7 (`0.5024`) trước khi về `0.4057` (chênh lệch `0.1570`), cho thấy bắt đầu xuất hiện khoảng cách khái quát hóa dù `Val Macro-F1` vẫn tăng.
  - Ở **GRU**, `Train Loss` giảm sâu xuống `0.1747` tại epoch 8, trong khi `Val Loss` chạm đáy ở epoch 7 (`0.3298`) rồi nhích lên `0.3683` ở epoch 8 (chênh lệch `0.1936`) dù `Val Macro-F1` vẫn tăng nhẹ (`0.8779 → 0.8804`). Hiện tượng này cho thấy ở epoch 8 mô hình bắt đầu **quá tự tin (overconfident) trên xác suất đầu ra** ở một số mẫu khó (dấu hiệu overfitting sớm), nên dừng ở epoch 7–8 (hoặc tăng regularization/early stopping theo `Val Loss`) là hợp lý.
- **Vai trò then chốt của `pack_padded_sequence` trong việc khắc phục post-padding `<PAD>`:**
  - Tập IMDb có độ dài lệch phải (`median = 173`, `min = 6`, nhiều review ngắn hơn `max_len = 200`). Nếu chỉ post-padding bằng `<PAD>` rồi lấy trạng thái ẩn ở bước cố định $t = 200$, trạng thái ẩn $h_t$ sau token thật cuối cùng vẫn tiếp tục bị cập nhật lặp lại qua hàng chục đến hàng trăm bước `<PAD>` (dù `padding_idx=0` giữ vector embedding bằng 0, phép biến đổi $W_{hh} h_{t-1} + b_h$ và cổng quên vẫn làm suy hao/trôi tín hiệu ngữ nghĩa thật).
  - Việc dùng `pack_padded_sequence(..., enforce_sorted=False)` buộc RNN/LSTM/GRU dừng cập nhật đúng tại vị trí token thật cuối cùng của từng mẫu (đã kiểm chứng bất biến padding với `max_abs_diff = 0.00e+00`), nhờ đó `h_n[-1]` giữ nguyên trạng thái ngữ nghĩa cuối chuỗi và gradient truyền ngược đi thẳng vào các token thật — đưa LSTM đạt `0.8441` và GRU đạt `0.8609` thay vì sụp đổ hiệu năng.

#### B. Phân tích ma trận nhầm lẫn (`confusion_matrix.png`, Best Packed GRU, $N = 25{,}000$ test)
- Trên 25,000 review test cân bằng tuyệt đối (`12,500` Negative / `12,500` Positive), Best GRU dự đoán đúng `21,523` mẫu (`86.09%`) và sai `3,477` mẫu (`13.91%`), với `TN = 10,831 (43.32%)`, `FP = 1,669 (6.68%)`, `FN = 1,808 (7.23%)`, `TP = 10,692 (42.77%)`.
- **Độ cân bằng giữa hai loại lỗi:** Lỗi `FN` (`1,808`) chỉ nhỉnh hơn `FP` (`1,669`) đúng `139` mẫu (`0.55` điểm phần trăm), tương ứng độ nhạy lớp Negative là `86.65%` và lớp Positive là `85.54%` (`Precision_Macro = 0.8610`, `Recall_Macro = 0.8609`). Mô hình không bị thiên lệch lớp (class bias) rõ rệt; phần lớn sai sót đến từ độ dài chuỗi bị cắt ngắn và cấu trúc diễn ngôn phức tạp.
- **Tác động đo đếm được của cắt chuỗi (`truncation`):** Tỷ lệ lỗi trên các mẫu **không bị cắt** (`token_len <= 200`) chỉ là **11.03%**, trong khi ở các mẫu **bị cắt** (`token_len > 200`) tăng vọt lên **18.17%** (+7.14 điểm phần trăm, cao gấp ~1.65 lần). Điều này khẳng định việc cắt bỏ đuôi review sau token thứ 200 là một nguồn lỗi hệ thống lớn trên IMDb.

---

### 2. Nhận xét Exp 5 (Sequence Length 50 → 100 → 200) & Exp 6 (Long-Range Position)

#### A. Experiment 5 — Đánh đổi giữa độ dài chuỗi, hiệu năng và chi phí tài nguyên (`exp5_plots.png`)
- Khi tăng `max_length` theo cấp số nhân `50 → 100 → 200` trên cùng kiến trúc Packed GRU (`2,659,201` tham số):
  - **Tỷ lệ token giữ lại & Hiệu năng:** Tỷ lệ token giữ lại tăng mạnh `21.55% → 41.62% → 68.73%`, kéo theo `Val Loss` giảm đều (`0.5304 → 0.4249 → 0.3683`) và `Test Macro-F1` tăng rõ rệt **`0.7631 → 0.8169 → 0.8609`** (tổng mức cải thiện `+0.0978`). Kết quả này xác nhận trực tiếp nhận định ở `prediction.md`: review IMDb thường tóm tắt cốt truyện ở đầu và chỉ chốt đánh giá cảm xúc ở giữa hoặc cuối bài, nên cắt quá ngắn ở `50` hay `100` token làm mất phần lớn tín hiệu phân loại.
  - **Hiệu suất biên giảm dần:** Tăng thêm 50 token đầu (`50 → 100`) mang lại `+0.0538` Macro-F1, trong khi tăng gấp đôi thêm 100 token (`100 → 200`) mang lại `+0.0440` Macro-F1.
  - **Chi phí thời gian và VRAM theo độ dài $T$:** Do RNN/GRU xử lý tuần tự từng bước thời gian với độ phức tạp tính toán $\mathcal{O}(T)$ và phải lưu các trạng thái kích hoạt trung gian phục vụ BPTT, tổng thời gian huấn luyện 8 epoch tăng gần tuyến tính: `14.15s → 22.54s → 40.54s` (gấp ~1.59 lần rồi ~1.80 lần, cộng thêm chi phí cố định của DataLoader/Embedding). Đồng thời, `Peak GPU Memory` tăng đều `136.89 MB → 156.35 MB → 190.32 MB` (+19.46 MB khi lên 100 và +33.97 MB khi lên 200, phản ánh phần bộ nhớ động cho các timestep chồng lên nền bộ nhớ tĩnh của bảng embedding và trọng số).

#### B. Experiment 6 — Độ nhạy vị trí mệnh đề cảm xúc (`exp6_position_plot.png`, $N = 60$/vị trí, ~110 tokens)
- Toàn bộ 180 mẫu tổng hợp có độ dài `98–113` token (nằm gọn trong `max_len = 200`, không xảy ra truncation), trong đó mệnh đề mang cảm xúc được đặt ở `Start`, `Middle` hoặc `End` xen kẽ 7 câu đệm trung tính mô tả thông tin phim.
- **Quan sát thực nghiệm thực tế:**
  - **Simple RNN** có độ chính xác tăng dần khi mệnh đề cảm xúc nằm gần cuối chuỗi: `Start = 0.6167` (F1 `0.6033`) → `Middle = 0.7167` (F1 `0.7068`) → `End = 0.7500` (F1 `0.7377`). Xu hướng này cho thấy **thiên lệch gần đây (recency bias)** rất mạnh ở Simple RNN: tín hiệu xuất hiện ở đầu chuỗi bị làm mờ đáng kể sau ~90–100 bước đệm trung tính.
  - **LSTM và GRU** lại đạt độ chính xác cao nhất tại vị trí **`Start`** (`0.9667` ở cả hai mô hình), giảm nhẹ tại `Middle` (LSTM `0.8500`, GRU `0.9000`) và giảm rõ hơn tại `End` (LSTM `0.7167`, GRU `0.7833`). Kết quả này cho thấy hai cơ chế thực nghiệm đáng chú ý: (i) cơ chế cổng giúp LSTM và GRU lưu giữ rất tốt tín hiệu cảm xúc từ đầu chuỗi xuyên qua ~100 token đệm (vượt trội hẳn mức `0.6167` của Simple RNN); (ii) khi 7 câu đệm trung tính kéo dài đứng trước mệnh đề cảm xúc ở vị trí `End`, sự lệch phân bố so với review IMDb tự nhiên (vốn thường mở đầu bằng nhận định cảm xúc) kết hợp với trạng thái cổng đã bão hòa/neo theo đoạn đệm khiến độ nhạy với mệnh đề xuất hiện muộn bị suy giảm.
- **Giới hạn diễn giải (không suy diễn quá mức):** Thí nghiệm 6 chỉ là phép thăm dò thực nghiệm quy mô nhỏ (`N = 60` mẫu tổng hợp/vị trí trên 1 bộ trọng số huấn luyện từ IMDb). Do đó, kết quả này **chỉ minh họa hành vi lưu giữ thông tin theo vị trí và độ nhạy tín hiệu dưới thiết lập thí nghiệm cụ thể, hoàn toàn KHÔNG phải là bằng chứng toán học hay thực nghiệm đầy đủ để chứng minh hiện tượng vanishing gradient**. Để kiểm chứng trực tiếp vanishing gradient cần đo chuẩn đạo hàm $\|\partial \mathcal{L} / \partial h_t\|$ theo từng bước thời gian $t$, phổ giá trị riêng của ma trận Jacobian và thử nghiệm trên tác vụ tổng hợp có kiểm soát trong suốt quá trình huấn luyện.

---

### 3. Phân tích 4 mẫu dự đoán SAI thật từ Mục 4.2 (Best Packed GRU)

1. **Mẫu lỗi 1 (`test_idx = 19824` | `true = 1 (Pos)`, `pred = 0 (Neg)`, `prob_pos = 0.0026`, `token_len = 345`, `truncated = True`):**
   - **Cơ chế lỗi:** **Cắt ngắn chuỗi (`truncation` tại token 200) kết hợp chuyển hướng cảm xúc muộn (late sentiment pivot).**
   - **Phân tích cụ thể:** Trong 200 token đầu mà GRU thực sự được đọc, người viết tập trung liệt kê dày đặc các cụm từ chỉ trích gay gắt về chất lượng phim hạng B (*"most cheesiest movie"*, *"straight to video, and for good reasons"*, *"The acting, was so atrocious, and so terrible, that it could cause one to cry"*). Phần đảo chiều đánh giá sang hướng giải trí tích cực (*"Here's the good points... Even though this movie is flawed to hell, it is still entertaining. Overall, Jack Frost 2 is an enjoyable horror movie... 7 out of 10"*) nằm hoàn toàn ở cuối bài (sau token 200) và bị loại bỏ bởi ngưỡng `max_len = 200`. Vì trạng thái ẩn cuối cùng chỉ nén phần mở đầu toàn tín hiệu tiêu cực, mô hình dự đoán Negative với độ tự tin rất cao (`prob_pos = 0.0026`). (Mẫu `test_idx = 22752` cũng lặp lại cơ chế tương tự khi kết luận *"overall this was a very enjoyable piece... I recommend it"* bị cắt mất ở cuối).

2. **Mẫu lỗi 2 (`test_idx = 3547` | `true = 0 (Neg)`, `pred = 1 (Pos)`, `prob_pos = 0.9994`, `token_len = 175`, `truncated = False`):**
   - **Cơ chế lỗi:** **Chuyển hướng cảm xúc muộn (contrast/reversal ở nửa sau) và mật độ từ vựng tích cực áp đảo ở nửa đầu dẫn đến bão hòa trạng thái ẩn.**
   - **Phân tích cụ thể:** Mẫu này có `175` token nên **không bị cắt chuỗi**, toàn bộ văn bản đều đi qua GRU. Tuy nhiên, phần mở đầu dài chứa mật độ dày đặc các từ/cụm từ mang trọng số tích cực rất mạnh trên IMDb (*"incredible reviews"*, *"truly exceptional"*, *"starts well"*, *"witty and sharp dialogue"*, *"fine cast"*, *"compelling scenes"*, *"gripping entertainment"*). Bước ngoặt phủ định chỉ xuất hiện ở nửa sau qua liên từ *"when sadly, it collapses like a pack of cards. A series of ludicrous coinciden..."*. Ở mô hình GRU 1 chiều, trạng thái ẩn $h_t$ sau khi tích lũy liên tục các tín hiệu khen ngợi đầu câu có thể bị cổng cập nhật giữ chặt (tương đồng với xu hướng nhạy tín hiệu đầu câu quan sát ở Exp 6), khiến tín hiệu phê phán ở nửa sau không đủ mạnh để đảo chiều biểu diễn ẩn đã nén thành một vector 128 chiều duy nhất.

3. **Mẫu lỗi 3 (`test_idx = 21180` | `true = 1 (Pos)`, `pred = 0 (Neg)`, `prob_pos = 0.0020`, `token_len = 131`, `truncated = False`):**
   - **Cơ chế lỗi:** **Nhiễu tương quan giữa từ vựng chủ đề bi kịch và nhãn cảm xúc (topic-vs-sentiment lexical confounding).**
   - **Phân tích cụ thể:** Review chỉ dài `131` token (**không bị truncation**) và đánh giá tích cực một bộ phim lịch sử về thảm họa bom nguyên tử ở Hiroshima. Tuy nhiên, do bản chất chủ đề phim, văn bản chứa hàng loạt từ vựng mang sắc thái u tối/đau thương (*"Nothing is worse"*, *"genocides"*, *"horror"*, *"atomic bomb"*, *"graphic and saddening images"*, *"aftermath of war"*) mà ít xuất hiện các tính từ khen ngợi bề mặt rõ rệt (như *brilliant*, *amazing*). Khi embedding được học từ đầu trên 20,000 mẫu IMDb, các token như *worse*, *horror*, *saddening* mang thiên hướng mạnh về lớp Negative; việc nén tuần tự các token chủ đề này kéo trạng thái ẩn về phía Negative (`prob_pos = 0.0020`) dù ý định người viết là ghi nhận giá trị nhân văn/chân thực của tác phẩm.

4. **Mẫu lỗi 4 (`test_idx = 12061` | `true = 0 (Neg)`, `pred = 1 (Pos)`, `prob_pos = 0.9994`, `token_len = 81`, `truncated = False`):**
   - **Cơ chế lỗi:** **Nhiễu nhãn dữ liệu gốc (ground-truth label noise trong tập IMDb) chứ không phải sai sót suy luận của mô hình.**
   - **Phân tích cụ thể:** Review rất ngắn (`81` token, **không bị cắt**) và toàn bộ nội dung đều ca ngợi trực diện kèm điểm số công khai: *"This movie was pure genius. John Waters is brilliant. It is hilarious... The acting is great... Johnny Depp is magnificent... I give it 9.5/10. Rent it today!"*. Dự đoán `Positive` (`prob_pos = 0.9994`) của GRU hoàn toàn nhất quán với nội dung văn bản, trong khi nhãn gốc `true_label = 0` bị gán sai trong quá trình thu thập bộ dữ liệu chuẩn. Phát hiện này cho thấy một phần trong `13.91%` lỗi test thực chất xuất phát từ nhiễu nhãn tự nhiên của IMDb (trần hiệu năng Bayes < 100%).

> **Tổng kết nguyên nhân lỗi và hướng cải thiện:** Ba nhóm nguyên nhân chính chi phối lỗi của Packed GRU trên IMDb gồm: (1) **cắt chuỗi ở `max_len = 200`** làm mất phần kết luận cuối review (`18.17%` vs `11.03%` lỗi); (2) **nén toàn bộ chuỗi vào một vector ẩn duy nhất ở bước cuối (`h_n[-1]`) theo một chiều**, dễ bị chi phối bởi mật độ từ vựng bề mặt hoặc bỏ sót bước ngoặt cảm xúc ở giữa/cuối; và (3) **nhiễu từ vựng chủ đề và nhiễu nhãn dữ liệu**. Các hướng cải thiện trực tiếp bao gồm tăng `max_len` hoặc kết hợp giữ đầu–đuôi review (head+tail truncation), sử dụng **Bidirectional GRU + Attention / Max-Mean Pooling** thay vì chỉ lấy `h_n[-1]`, và áp dụng pretrained language representations (như Transformer encoder).
