# LAB 06 — Error Analysis (Dữ liệu thật từ `SelfAttentionClassifier` trên 25,000 Test IMDb)

> **Nguồn dữ liệu & Nguyên tắc diễn giải:** Toàn bộ kết quả Scaling/Temperature, LSTM vs Self-Attention, chi phí GPU $\mathcal{O}(T^2)$ và 12 mẫu dự đoán thật (4 đúng + 8 sai kèm Top-5 Attention Weights) dưới đây được trích xuất trực tiếp từ `self_attention.ipynb` (lưu tại `lab06/results.csv` và `lab06/results_csv/`). Mọi diễn giải từ trọng số Attention trong báo cáo này đều tuân thủ nguyên tắc *"Attention is not Explanation"* (Jain & Wallace, 2019): tách bạch rõ **Attention Pattern quan sát được** (chỉ dấu tương quan) và **Giả thuyết nguyên nhân (Hypothesis)**, không đồng nhất trọng số chú ý với cơ chế suy luận nhân quả của mô hình.

## 2. Kết quả Exp 2B — Scaling ($d_k$) & Temperature ($T$) (từ `attention_numpy.py`)

### 2.1 Scaling ($Q, K \sim \mathcal{N}(0, 1)$, $B=64, T=16$, `seed=42`)
| $d_k$ | Unscaled Var | Scaled Var | Unscaled Max Weight | Scaled Max Weight | Unscaled Entropy (nats) | Scaled Entropy (nats) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4 | 4.0359 | 1.0090 | 0.4308 | 0.2379 | 1.7523 | 2.3742 |
| 16 | 16.0290 | 1.0018 | 0.6833 | 0.2395 | 0.9182 | 2.3714 |
| 64 | 65.7788 | 1.0278 | 0.8491 | 0.2508 | 0.3921 | 2.3470 |
| 256 | 258.4045 | 1.0094 | 0.9254 | 0.2512 | 0.1898 | 2.3478 |
| 512 | 510.4383 | 0.9969 | 0.9427 | 0.2452 | 0.1375 | 2.3610 |

- **Đối chứng bài tay `calculations.md` ($d_k=4, QK^T=[4, 2, 0]$):**
  - Unscaled softmax: `[0.8668, 0.1173, 0.0159]` | Max = `0.8668` | Entropy = `0.4411 nats`
  - Scaled softmax: `[0.6652, 0.2447, 0.0900]` | Max = `0.6652` | Entropy = `0.8324 nats`

### 2.2 Temperature ($T \in \{0.25, 0.5, 1.0, 2.0, 5.0\}$)
| Temperature ($T$) | `s=[1,2,3]` Weights | `s=[1,2,3]` Max Weight | `s=[1,2,3]` Entropy (nats) | Exp 1 Max Weight (`good`) | Exp 1 Entropy (nats) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.25 | `[0.0003, 0.0180, 0.9817]` | 0.9817 | 0.0930 | 0.9769 | 0.1353 |
| 0.50 | `[0.0159, 0.1173, 0.8668]` | 0.8668 | 0.4411 | 0.7639 | 0.9303 |
| 1.00 | `[0.0900, 0.2447, 0.6652]` | 0.6652 | 0.8324 | 0.4161 | 1.8435 |
| 2.00 | `[0.1863, 0.3072, 0.5065]` | 0.5065 | 1.0202 | 0.2290 | 2.1885 |
| 5.00 | `[0.2693, 0.3289, 0.4018]` | 0.4018 | 1.0854 | 0.1431 | 2.2854 |

- **Đối chứng Bài 21 (`calculations.md`) qua `self_attention_numpy`:**
  - $A = [[0.4011, 0.4011, 0.1978],\ [0.2840, 0.5760, 0.1400],\ [0.2483, 0.5035, 0.2483]]$
  - $Z = [[1.4011, 1.1978],\ [1.5760, 1.4320],\ [1.5035, 1.5035]]$

---

## 3. Kết quả Exp 4 — LSTM vs Self-Attention trên `stanfordnlp/imdb` (25,000 mẫu test)

| Model | Best Epoch | Val Macro-F1 | Test Accuracy | Test Macro-Precision | Test Macro-Recall | Test Macro-F1 | Train Time (s) | Peak GPU (MB) | Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LSTMClassifier` | 6 | 0.7904 | 0.7917 | 0.8082 | 0.7917 | 0.7889 | 11.065 | 208.76 | 2,692,225 |
| `SelfAttentionClassifier` | 6 | 0.8356 | 0.8217 | 0.8218 | 0.8217 | 0.8217 | 3.311 | 190.07 | 2,609,921 |

- **Confusion Matrix thật của `SelfAttentionClassifier` trên 25,000 test IMDb:**
  - True Negative (Neg → Neg): **10,345 (82.8%)**
  - False Positive (Neg → Pos): **2,155 (17.2%)**
  - False Negative (Pos → Neg): **2,302 (18.4%)**
  - True Positive (Pos → Pos): **10,198 (81.6%)**

---

## 4. Kết quả Exp 5 — Chi phí thực tế theo Sequence Length $T$ trên GPU ($B=16, d=128$)

| Sequence Length ($T$) | Attention Shape | Matrix Elements ($T^2$) | Relative $T^2$ (vs $T=32$) | Measured Fwd+Bwd (ms) | Measured Peak GPU (MB) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 32 | $32 \times 32$ | 1,024 | 1.0× | 0.6747 | 107.46 |
| 64 | $64 \times 64$ | 4,096 | 4.0× | 0.7125 | 109.71 |
| 128 | $128 \times 128$ | 16,384 | 16.0× | 0.7475 | 114.58 |
| 256 | $256 \times 256$ | 65,536 | 64.0× | 0.7379 | 131.58 |
| 512 | $512 \times 512$ | 262,144 | 256.0× | 1.5507 | 189.58 |
| 1024 | $1024 \times 1024$ | 1,048,576 | 1024.0× | 6.4544 | 401.58 |

- Ghi chú đối chiếu Prediction 4: Khi $T$ tăng gấp đôi từ `512` lên `1024`, thời gian Fwd+Bwd tăng ~`4.16×` (`1.55 ms -> 6.45 ms`) và mức tăng Peak GPU Memory cũng tăng gần `4×` (`+58 MB` cho `256->512` so với `+212 MB` cho `512->1024`), xác nhận thực nghiệm quy luật $\mathcal{O}(T^2)$ ở chế độ compute/memory-bound (còn ở $T \le 256$, thời gian gần phẳng ~`0.7 ms` do overhead khởi chạy CUDA kernel).

---

## 5. Kết quả Application — 6 câu ngữ cảnh (từ checkpoint `SelfAttentionClassifier` đã train thật)

| Case | Pred | P(Positive) | Top-3 Received Attention Tokens | Sentence |
| :--- | :---: | :---: | :--- | :--- |
| Negation (`'not'`) | Negative | 0.0111 | `boring(0.280), completely(0.137), at(0.121)` | *"This movie was not good at all and completely boring"* |
| Contrast (`'but'`) | Positive | 0.9527 | `wonderful(0.197), slow(0.140), beginning(0.121)` | *"The beginning was very slow, but the ending was truly wonderful"* |
| Clear Positive | Positive | 0.9934 | `brilliant(0.210), great(0.148), masterpiece(0.115)` | *"An absolutely brilliant masterpiece with outstanding acting and great pacing"* |
| Clear Negative | Negative | 0.0061 | `awful(0.280), worst(0.249), terrible(0.121)` | *"Worst film I have ever seen, terrible script and awful acting"* |
| Double Negation / Mixed | Positive | 0.5646 | `enjoyable(0.169), bad(0.128), silly(0.116)` | *"It is not bad, actually quite enjoyable despite some silly moments"* |
| Long Contrast | Negative | 0.0857 | `dull(0.229), story(0.070), weak(0.063)` | *"I expected a dull disaster after the weak trailer, yet the director delivered a touching and memorable story"* |

---

## 6. Mẫu dự đoán ĐÚNG & SAI thật từ 25,000 test IMDb (để sinh viên tự phân tích trong `error_analysis.md`)

Nguồn: `lab06/results_csv/imdb_error_audit_samples.csv` (trích trực tiếp từ `SelfAttentionClassifier` đã train thật, `MAX_LEN=128`).

### 6.1 Các mẫu dự đoán ĐÚNG thật (4 mẫu)

1. **`test_idx=15583`** | True: `Positive` | Pred: `Positive` | `prob_pos=0.9954` | Tokens used: `63`
   - **Top-5 Attention Tokens:** `surprised (pos=25, w=0.0609); amazing (pos=15, w=0.0362); sweet (pos=4, w=0.0293); age (pos=7, w=0.0245); nerdy (pos=44, w=0.0237)`
   - **Excerpt:** *"This is a very sweet coming-of-age movie, very funny, and Russell Crowe is amazing! Those who know him only from Gladiator will be surprised to see the range of his acting abilities. Arthur Baskin (his character) is one of the best onscreen nerdy virgins I have ever seen1 Watch this movie--how can we get it re-released..."*

2. **`test_idx=4021`** | True: `Negative` | Pred: `Negative` | `prob_pos=0.0050` | Tokens used: `74`
   - **Top-5 Attention Tokens:** `avoid (pos=65, w=0.0410); premise (pos=49, w=0.0331); poor (pos=4, w=0.0318); express (pos=2, w=0.0313); minutes (pos=31, w=0.0266)`
   - **Excerpt:** *"Words cannot express how poor this film is. There is no plot, the acting is appalling, basically the whole film is a joke. With a running time of 97 minutes, it's about 96 minutes too long. It might have been OK as a short sketch on a comedy show, but the premise is way too flimsy to work for that amount of time withou..."*

3. **`test_idx=23666`** | True: `Positive` | Pred: `Positive` | `prob_pos=0.8500` | Tokens used: `128`
   - **Top-5 Attention Tokens:** `unique (pos=4, w=0.0150); outstanding (pos=94, w=0.0141); middle (pos=37, w=0.0139); days (pos=43, w=0.0137); really (pos=9, w=0.0135)`
   - **Excerpt:** *"The Polish brothers are unique film artists, and they've really pushed the envelope here. A fantasy that has points in common with "Wings of Desire," "Northfork" tells the story of a '50s era small town in the middle of nowhere that is two days shy of being inundated and submerged thanks to the U.S. government's desire..."*

4. **`test_idx=2209`** | True: `Negative` | Pred: `Negative` | `prob_pos=0.1500` | Tokens used: `128`
   - **Top-5 Attention Tokens:** `falls (pos=12, w=0.0143); devoid (pos=90, w=0.0141); glance (pos=82, w=0.0137); unlikable (pos=68, w=0.0135); sadly (pos=9, w=0.0134)`
   - **Excerpt:** *"The comparisons between the 1995 version and this are inevitable. Sadly, this version falls far short. The casting is uninspired and the acting wooden. One gets the impression the director did not read the book,so did not understand the characters. Sir Walter Elliot is portrayed as pompous but his inadvertent silliness..."*

### 6.2 Các mẫu dự đoán SAI thật (8 mẫu — 4 False Positives & 4 False Negatives)

5. **`test_idx=4118` (False Positive)** | True: `Negative` | Pred: `Positive` | `prob_pos=0.9911` | Tokens used: `61`
   - **Top-5 Attention Tokens:** `great (pos=46, w=0.0467); done (pos=20, w=0.0322); screenplay (pos=16, w=0.0296); fu (pos=8, w=0.0294); really (pos=18, w=0.0275)`
   - **Excerpt:** *"This is definitely one of the best Kung fu movies in the history of Cinema. The screenplay is really well done (which is not often the case for this type of movies) and you can see that Chuck (in one of his first role)is a great actor. The final fight with the sherif deputy in the bullring is a masterpiece!"*

6. **`test_idx=12061` (False Positive)** | True: `Negative` | Pred: `Positive` | `prob_pos=0.9884` | Tokens used: `77`
   - **Top-5 Attention Tokens:** `brilliant (pos=8, w=0.0396); today (pos=76, w=0.0329); great (pos=36, w=0.0314); magnificent (pos=48, w=0.0302); rent (pos=74, w=0.0273)`
   - **Excerpt:** *"This movie was pure genius. John Waters is brilliant. It is hilarious and I am not sick of it even after seeing it about 20 times since I bought it a few months ago. The acting is great, although Ricki Lake could have been better. And Johnny Depp is magnificent. He is such a beautiful man and a very talented actor. And..."*

7. **`test_idx=313` (False Positive)** | True: `Negative` | Pred: `Positive` | `prob_pos=0.9855` | Tokens used: `42`
   - **Top-5 Attention Tokens:** `put (pos=23, w=0.0494); rent (pos=32, w=0.0445); tonight (pos=35, w=0.0387); doubt (pos=4, w=0.0332); hilarious (pos=7, w=0.0327)`
   - **Excerpt:** *"This is, without a doubt, the most hilarious movie I've ever seen. Seriously, if the makers of this movie are ever discovered, they'll put guys like Jim Carrey out of a job. Rent "Jack-O" tonight! Believe me, you won't regret it!"*

8. **`test_idx=6194` (False Positive)** | True: `Negative` | Pred: `Positive` | `prob_pos=0.9851` | Tokens used: `128`
   - **Top-5 Attention Tokens:** `brilliant (pos=108, w=0.0329); sometimes (pos=27, w=0.0135); romantic (pos=17, w=0.0134); joy (pos=66, w=0.0132); character (pos=119, w=0.0132)`
   - **Excerpt:** *"I love musicals, all of them, from joyous Oklahoma, to Poignant Porgy and Bess, to the touching romantic "Damn Yankees." And I know most of the songs, sometimes singing them spontaneously, with a crowd or humming them alone. In a "real" musical, as differentiated from this vaudeville show, every song is painstakingly c..."*

9. **`test_idx=18147` (False Negative)** | True: `Positive` | Pred: `Negative` | `prob_pos=0.0097` | Tokens used: `128`
   - **Top-5 Attention Tokens:** `awful (pos=17, w=0.0494); awful (pos=62, w=0.0494); bad (pos=78, w=0.0246); avoid (pos=20, w=0.0231); write (pos=41, w=0.0229)`
   - **Excerpt:** *"Right, here we go, you have probably read in previous reviews on this film that it is awful, badly acted, avoid at all costs. Well i suppose in some ways this is true, it is fair to say that you couldn't write a spoiler in this comment as there is no plot to spoil. However, there is a fine line between plain awful and ..."*

10. **`test_idx=23174` (False Negative)** | True: `Positive` | Pred: `Negative` | `prob_pos=0.0126` | Tokens used: `66`
    - **Top-5 Attention Tokens:** `boring (pos=46, w=0.0601); lame (pos=51, w=0.0574); laughable (pos=21, w=0.0453); stupid (pos=49, w=0.0362); annoying (pos=54, w=0.0262)`
    - **Excerpt:** *"Sam Firstenberg's "Ninja 3:The Domination" mixes martial arts with "The Exorcist" like horror.The horror elements thrown on screen are simply laughable,but the film works as a mindless action/martial arts flick.The fight scenes are well-choreographed and exciting,and the film is never boring.So forget stupid dialogue,l..."*

11. **`test_idx=16734` (False Negative)** | True: `Positive` | Pred: `Negative` | `prob_pos=0.0132` | Tokens used: `128`
    - **Top-5 Attention Tokens:** `horrible (pos=40, w=0.0797); lame (pos=43, w=0.0237); bad (pos=62, w=0.0218); ridiculous (pos=127, w=0.0185); couldn't (pos=57, w=0.0170)`
    - **Excerpt:** *"LOL. The mere fact that I start off my review with 'lol' says it all. I used to watch this movie all the time as a kid; and even then I sensed the silliness of it all. The low budget, horrible acting and lame script was ever apparent back then. I watched it again yesterday and just couldn't stop laughing. It's so bad i..."*

12. **`test_idx=15150` (False Negative)** | True: `Positive` | Pred: `Negative` | `prob_pos=0.0168` | Tokens used: `128`
    - **Top-5 Attention Tokens:** `awful (pos=81, w=0.0684); horrible (pos=86, w=0.0611); worst (pos=59, w=0.0566); tries (pos=95, w=0.0131); compared (pos=46, w=0.0125)`
    - **Excerpt:** *"There is only one film I can think of that might be as good or better than this one when it comes to Bugs Bunny and Daffy Duck--ALI BABA BUNNY. However, determining which is THE best is irrelevant--just watch them both and enjoy. I compared this to ALI BABA BUNNY because both feature Daffy at his absolute worst--greedy..."*

## Phần tự phân tích của sinh viên

### 1. Diễn giải Scaling ($d_k$), Temperature ($T$), LSTM vs Self-Attention & GPU $\mathcal{O}(T^2)$

#### 1.1 Vai trò của Scaling ($\frac{1}{\sqrt{d_k}}$) và Temperature ($T$) (Exp 2B)
- **Hiệu ứng Scaling theo chiều $d_k$:** Với $Q, K \sim \mathcal{N}(0, 1)$ ($B=64, T=16$), phương sai điểm số tích vô hướng $QK^T$ khi **không scale** tăng gần như tuyến tính theo $d_k$: từ `4.0359` ($d_k=4$) lên `16.0290` ($d_k=16$), `65.7788` ($d_k=64$), `258.4045` ($d_k=256$) và `510.4383` ($d_k=512$). Khi biên độ logits phình to, hàm Softmax rơi vào vùng bão hòa (saturation): trọng số cực đại trung bình tăng vọt từ `0.4308` lên `0.9427`, đồng thời entropy sụp giảm mạnh từ `1.7523 nats` xuống chỉ còn `0.1375 nats` tại $d_k=512$ (phân bố gần như suy biến về dạng one-hot, khiến gradient qua Softmax rất nhỏ và dễ gây tiêu biến gradient). Ngược lại, khi chia cho $\sqrt{d_k}$, phương sai được giữ ổn định quanh `1.0` (`0.9969` đến `1.0278`), trọng số cực đại ổn định quanh `0.2379–0.2512` và entropy duy trì quanh `2.3470–2.3742 nats` bất chấp $d_k$ tăng gấp 128 lần.
- **Hiệu ứng Temperature ($T$):** Tham số nhiệt độ $T$ trong $\text{softmax}(\mathbf{s}/T)$ kiểm soát trực tiếp độ sắc nét (sharpness) của phân bố trọng số. Trên vector bài tay $\mathbf{s}=[1,2,3]$, khi giảm $T$ xuống `0.25`, phân bố trở nên cực nhọn (`Max Weight = 0.9817`, `Entropy = 0.0930 nats`); tại $T=0.50$, kết quả `[0.0159, 0.1173, 0.8668]` (`Entropy = 0.4411 nats`) khớp hoàn toàn với trường hợp Unscaled của $QK^T=[4,2,0]$ trong `calculations.md`. Ngược lại, khi tăng $T$ lên `2.00` và `5.00`, phân bố phẳng dần (`Max Weight` giảm từ `0.6652` tại $T=1.00$ xuống `0.5065` và `0.4018`; `Entropy` tăng từ `0.8324` lên `1.0202` và `1.0854 nats`, tiệm cận entropy đều $\ln 3 \approx 1.0986$ nats). Xu hướng tương tự xuất hiện trên câu Exp 1 (`good`: `0.9769` tại $T=0.25$ → `0.4161` tại $T=1.00$ → `0.1431` tại $T=5.00$, entropy tăng từ `0.1353` lên `2.2854 nats`). Về bản chất toán học, phép chia $\sqrt{d_k}$ chính là lựa chọn nhiệt độ chuẩn hóa $T = \sqrt{d_k}$ để giữ phân bố Softmax ở vùng hoạt động có gradient lành mạnh.

#### 1.2 So sánh `LSTMClassifier` và `SelfAttentionClassifier` trên IMDb 25,000 mẫu test (Exp 4)
- **Chất lượng phân loại:** Ở cùng cấu hình `MAX_LEN=128`, `EMBED_DIM=128`, `HIDDEN_DIM=128` và `Best Epoch = 6`, `SelfAttentionClassifier` đạt **Test Macro-F1 = `0.8217`** (`Test Accuracy = 0.8217`, `Macro-P = 0.8218`, `Macro-R = 0.8217`, `Val Macro-F1 = 0.8356`), vượt trội so với `LSTMClassifier` (**Test Macro-F1 = `0.7889`**, `Test Accuracy = 0.7917`, `Val Macro-F1 = 0.7904`) lần lượt **+0.0328 Macro-F1** và **+3.00 điểm phần trăm Accuracy**, dù sử dụng ít tham số hơn (`2,609,921` so với `2,692,225`).
- **Hiệu năng huấn luyện và sự cân bằng lỗi:** `SelfAttentionClassifier` chỉ tốn **`3.311 s`** huấn luyện (nhanh hơn **3.34×** so với `11.065 s` của LSTM) và dùng ít Peak GPU Memory hơn ở độ dài `128` (`190.07 MB` so với `208.76 MB`). Trên Confusion Matrix 25,000 mẫu test (`confusion_matrix.png`), mô hình phân loại cân đối giữa hai lớp với `TN = 10,345 (82.8%)`, `TP = 10,198 (81.6%)`, `FP = 2,155 (17.2%)` và `FN = 2,302 (18.4%)` — không bị lệch nghiêm trọng về một lớp duy nhất.
- **Quan sát từ `attention_heatmap.png` và 6 câu kiểm thử ngữ cảnh (Mục 5):** Các bản đồ nhiệt trích từ mô hình đã train cho thấy trọng số chú ý thường tập trung vào một số từ cảm xúc nổi bật trong câu (ví dụ ở câu Negation *"This movie was not good at all and completely boring"*, `P(Pos)=0.011`, nhiều query dồn trọng số về cột `boring` như `not → boring: 0.71`, `boring → boring: 1.00`, `and → boring: 0.35`; ở câu Contrast *"The beginning was very slow, but the ending was truly wonderful"*, `P(Pos)=0.953`, cột `wonderful` và `slow` cùng nhận trọng số cao, trong đó `very → wonderful: 0.46`; ở câu Double Negation / Mixed, `P(Pos)=0.565`, trọng số phân tán giữa `enjoyable`, `bad`, `silly` như `is → enjoyable: 0.54`, `silly → bad: 0.26`). Tuy nhiên, trên câu Long Contrast (*"I expected a dull disaster after the weak trailer, yet the director delivered a touching and memorable story"*), mô hình dự đoán sai thành Negative (`P(Pos)=0.0857`) với Top-3 token nhận chú ý cao nhất là `dull (0.229)`, `story (0.070)`, `weak (0.063)`. Theo nguyên tắc *"Attention is not Explanation"* (Jain & Wallace, 2019), đây là **chỉ dấu tương quan** gợi mở giả thuyết rằng kiến trúc single-head Self-Attention không có Positional Encoding khó phân định phạm vi mệnh đề tương phản (`yet ...`), chứ không phải lời giải thích nhân quả đầy đủ.

#### 1.3 Chi phí thực tế theo Sequence Length $T$ trên GPU (Exp 5)
- **Hai chế độ thực thi rõ rệt trên RTX 5060 Ti ($B=16, d=128$):**
  - *Vùng chuỗi ngắn ($T \le 256$):* Dù số phần tử ma trận $T^2$ tăng 64× từ `1,024` ($T=32$) lên `65,536` ($T=256$), thời gian Fwd+Bwd gần như đi ngang trong khoảng `0.6747–0.7475 ms` (`0.6747`, `0.7125`, `0.7475`, `0.7379 ms`) và Peak GPU Memory chỉ nhích dần từ `107.46 MB` lên `131.58 MB`. Nguyên nhân là ở kích thước tensor nhỏ, GPU chưa bão hòa năng lực tính toán song song nên độ trễ bị chi phối bởi overhead khởi chạy CUDA kernel và dung lượng bộ nhớ nền của PyTorch.
  - *Vùng compute/memory-bound ($T \ge 512$):* Khi $T$ tăng gấp đôi từ `256` lên `512`, thời gian tăng `2.10×` (`0.7379 → 1.5507 ms`) và bộ nhớ tăng thêm `+58.00 MB` (`131.58 → 189.58 MB`). Khi $T$ tiếp tục tăng gấp đôi từ `512` lên `1024`, thời gian Fwd+Bwd vọt lên `6.4544 ms` (tăng **4.16×**) và bộ nhớ tăng thêm `+212.00 MB` lên `401.58 MB` (mức tăng bộ nhớ gấp ~`3.66×` bước trước đó).
- **Ý nghĩa thực nghiệm:** Số liệu xác nhận trực tiếp quy luật bậc hai $\mathcal{O}(T^2)$ của Prediction 4 khi vượt ngưỡng overhead phần cứng. Điều này lý giải sự đánh đổi cốt lõi giữa Lab 05 và Lab 06: tại `MAX_LEN=128`, Self-Attention vừa nhanh hơn vừa tiết kiệm VRAM hơn LSTM nhờ song song hóa toàn phần, nhưng nếu mở rộng lên văn bản dài ($T \ge 1024$), chi phí ma trận $T \times T$ sẽ nhanh chóng tăng bùng nổ.

---

### 2. Phân tích 4 mẫu dự đoán SAI thật từ Mục 6.2 (2 False Positives & 2 False Negatives)

> **Lưu ý phương pháp luận:** Trong toàn bộ 4 mẫu lỗi dưới đây, Top-5 Attention Tokens chỉ phản ánh **phân bố trọng số trung bình nhận được trong ma trận $A$** (một dấu hiệu tương quan). Theo Jain & Wallace (2019), đầu ra cuối cùng còn phụ thuộc vào phép chiếu Value $V$, masked mean pooling và lớp phân loại tuyến tính; do đó mọi phân tích nguyên nhân đều được đặt dưới dạng **giả thuyết (hypothesis)** cần kiểm chứng thêm.

1. **Mẫu lỗi 1 — `test_idx=313` (False Positive | True: `Negative` | Pred: `Positive` | `prob_pos=0.9855` | `42` tokens):**
   - *Ngữ cảnh trích đoạn:* Bình luận cực ngắn về bộ phim kinh dị hạng B *"Jack-O"* với giọng điệu châm biếm rõ rệt (*"This is, without a doubt, the most hilarious movie I've ever seen... they'll put guys like Jim Carrey out of a job. Rent 'Jack-O' tonight! Believe me, you won't regret it!"*). Mẫu chỉ có `42` token nên **không** bị cắt cụt bởi `MAX_LEN=128`.
   - *Attention Pattern quan sát được:* Top-5 token nhận trọng số cao nhất lần lượt là `put (pos=23, w=0.0494)`, `rent (pos=32, w=0.0445)`, `tonight (pos=35, w=0.0387)`, `doubt (pos=4, w=0.0332)` và `hilarious (pos=7, w=0.0327)`. Trọng số phân bổ khá đều (~`0.03–0.05`) và xuất hiện cả các từ ngữ cảnh/hành động (`put`, `rent`, `tonight`) bên cạnh tính từ cảm xúc (`hilarious`).
   - *Giả thuyết nguyên nhân (Hypothesis):* Giả thuyết chính là **bất lực trước châm biếm ngữ dụng (sarcasm) và thiếu tri thức ngoại ngữ cảnh**. Ở tầng bề mặt từ vựng, bình luận không chứa bất kỳ từ chê bai tường minh nào mà dùng trọn bộ khuôn mẫu khen ngợi/khuyến nghị (*"without a doubt"*, *"most hilarious"*, *"Rent ... tonight"*, *"won't regret it"*). Một mô hình Self-Attention 1 tầng huấn luyện từ đầu trên 20,000 mẫu IMDb khó suy luận được rằng việc khen một phim kinh dị rẻ tiền là *"hài hơn Jim Carrey"* thực chất là lời mỉa mai. Việc `put` và `rent` đứng đầu Top-5 cũng là minh chứng cho thấy trọng số attention cao không đồng nghĩa trực tiếp với lý do ngữ nghĩa duy nhất khiến xác suất đạt `0.9855`; tín hiệu tích cực rất có thể được cộng dồn qua toàn bộ vector Value $V$ của câu trong bước masked mean pooling.

2. **Mẫu lỗi 2 — `test_idx=6194` (False Positive | True: `Negative` | Pred: `Positive` | `prob_pos=0.9851` | `128` tokens):**
   - *Ngữ cảnh trích đoạn:* Tác giả mở đầu bằng đoạn khen ngợi dài dành cho các vở nhạc kịch kinh điển (*"I love musicals... joyous Oklahoma, Poignant Porgy and Bess, touching romantic 'Damn Yankees'"*) rồi mới bắt đầu đặt đối lập với bộ phim đang phê bình (*"In a 'real' musical, as differentiated from this vaudeville show..."*). Mẫu chạm trần **`128` tokens** (bị cắt cụt phần sau).
   - *Attention Pattern quan sát được:* Trong 128 token đầu tiên, Top-5 token nhận trọng số cao nhất gồm `brilliant (pos=108, w=0.0329)`, `sometimes (pos=27, w=0.0135)`, `romantic (pos=17, w=0.0134)`, `joy (pos=66, w=0.0132)` và `character (pos=119, w=0.0132)` — đa phần là các từ tích cực hoặc trung tính thuộc phần mô tả chuẩn mực nhạc kịch.
   - *Giả thuyết nguyên nhân (Hypothesis):* Có hai giả thuyết cộng hưởng: (i) **mất thông tin do cắt cụt độ dài (`MAX_LEN=128`)**, khiến phần lập luận chê bai trọng tâm nằm phía sau vị trí thứ 128 bị loại bỏ hoàn toàn khỏi đầu vào; và (ii) **nhầm lẫn đối tượng cảm xúc (target-aspect confusion)** vì kiến trúc không có Positional Encoding và gom toàn câu bằng masked mean pooling, nên khó tách biệt các tính từ khen ngợi dành cho phim tham chiếu (*Oklahoma*, *Damn Yankees*) với đánh giá dành cho bộ phim mục tiêu. Trọng số nổi bật tại `brilliant`, `romantic`, `joy` chỉ củng cố giả thuyết về sự áp đảo của miền từ vựng tích cực trong cửa sổ 128 token, không chứng minh rằng riêng các token này quyết định nhân quả toàn bộ kết quả.

3. **Mẫu lỗi 3 — `test_idx=23174` (False Negative | True: `Positive` | Pred: `Negative` | `prob_pos=0.0126` | `66` tokens):**
   - *Ngữ cảnh trích đoạn:* Bình luận thừa nhận yếu tố kinh dị ngớ ngẩn nhưng khen phim giải trí tốt (*"The horror elements... are simply laughable, but the film works as a mindless action/martial arts flick. The fight scenes are well-choreographed and exciting, and the film is never boring. So forget stupid dialogue, l..."*). Mẫu chỉ dài `66` tokens nên **không** bị cắt cụt.
   - *Attention Pattern quan sát được:* Toàn bộ Top-5 token nhận trọng số cao nhất đều là các tính từ mang sắc thái tiêu cực mạnh: `boring (pos=46, w=0.0601)`, `lame (pos=51, w=0.0574)`, `laughable (pos=21, w=0.0453)`, `stupid (pos=49, w=0.0362)` và `annoying (pos=54, w=0.0262)`. Các từ chuyển hướng hoặc đảo cực ngay gần đó (`but`, `never`, `forget`) không xuất hiện trong Top-5.
   - *Giả thuyết nguyên nhân (Hypothesis):* Vì toàn bộ văn bản nằm gọn trong 66 token, nguyên nhân nhiều khả năng đến từ hạn chế cấu trúc của mô hình: (i) **thiếu Positional Encoding** làm mất ràng buộc thứ tự cục bộ cho các cặp phủ định liền kề như `"never boring"` hay `"forget stupid dialogue, lame..."`; và (ii) **tín hiệu tương phản bị lấn át trong không gian biểu diễn** khi nhiều từ tiêu cực mạnh xuất hiện cùng lúc trong một câu ngắn, tạo ra các thành phần âm có biên độ lớn khi cộng gộp qua masked mean pooling. Ta chỉ xem sự tập trung trọng số vào `boring`, `lame`, `laughable`, `stupid`, `annoying` là **dấu hiệu tương quan** phù hợp với giả thuyết trên, không khẳng định mô hình "bỏ qua từ `never`" hay đồng nhất bảng Top-5 này với quy trình suy luận bên trong mạng.

4. **Mẫu lỗi 4 — `test_idx=16734` (False Negative | True: `Positive` | Pred: `Negative` | `prob_pos=0.0132` | `128` tokens):**
   - *Ngữ cảnh trích đoạn:* Bình luận mang phong cách *"tệ đến mức giải trí"* (*"so bad it's good"*): người xem liệt kê hàng loạt khuyết điểm (*"silliness"*, *"low budget, horrible acting and lame script"*) nhưng lại đánh giá tích cực vì trải nghiệm hài hước (*"LOL... watched it again yesterday and just couldn't stop laughing. It's so bad i..."*). Mẫu chạm giới hạn **`128` tokens** (bị cắt đúng đoạn giải thích *"so bad it's good"* và phần kết phía sau).
   - *Attention Pattern quan sát được:* Top-5 token nhận trọng số cao nhất là `horrible (pos=40, w=0.0797)`, `lame (pos=43, w=0.0237)`, `bad (pos=62, w=0.0218)`, `ridiculous (pos=127, w=0.0185)` và `couldn't (pos=57, w=0.0170)`, trong đó `horrible` có trọng số vượt trội hơn hẳn 4 token còn lại.
   - *Giả thuyết nguyên nhân (Hypothesis):* Giả thuyết đặt ra là sự kết hợp giữa **cảm xúc nghịch lý theo thành ngữ** (*"so bad it's good"*, khen một bộ phim vì nó tệ một cách hài hước) và **cắt cụt thông tin tại `MAX_LEN=128`**. Trong tập huấn luyện IMDb, các từ như `horrible`, `lame`, `bad`, `ridiculous` có tương quan thống kê rất mạnh với nhãn Negative, nên phép chiếu Value $V$ và tầng tuyến tính đầu ra dễ đẩy logit sâu về phía Negative (`prob_pos=0.0132`) khi thiếu ngữ cảnh kết luận phía sau token thứ 128 và thiếu biểu diễn vị trí/ngữ dụng sâu để đảo cực cụm *"so bad it's..."*. Tương tự các mẫu trên, trọng số cao ở `horrible (w=0.0797)` là chỉ dấu tương quan đáng chú ý trong tầng attention, không được diễn giải thành bằng chứng nhân quả tuyệt đối rằng mô hình "chỉ nhìn vào từ `horrible` để phán đoán sai".

#### Tóm tắt hướng cải thiện rút ra từ Error Analysis (Giả thuyết kỹ thuật)
- **Bổ sung Positional Encoding (sinusoidal hoặc learned) + Multi-Head Attention:** Giúp mô hình phân biệt quan hệ thứ tự cục bộ (như `never boring`, `forget stupid`, mệnh đề trước/sau `but`/`yet`) thay vì đối xử chuỗi như tập hợp bất biến với hoán vị.
- **Tăng độ dài ngữ cảnh hoặc áp dụng chiến lược trích đoạn đầu + cuối (head+tail truncation):** Giảm tỷ lệ mất kết luận đánh giá ở các mẫu dài chạm trần `MAX_LEN=128` như `test_idx=6194` và `test_idx=16734`, đồng thời cân nhắc chi phí $\mathcal{O}(T^2)$ đã đo ở Exp 5.
- **Dùng biểu diễn tiền huấn luyện (pretrained Transformer) hoặc kiểm chứng giải thích bằng perturbation/gradient:** Nâng cao khả năng nhận diện mỉa mai (`test_idx=313`) và thành ngữ *"so bad it's good"* (`test_idx=16734`), đồng thời tránh dựa duy nhất vào attention heatmap khi đánh giá hành vi mô hình.
