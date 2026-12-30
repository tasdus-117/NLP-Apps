# 28. So sánh LAB 05 và LAB 06

## 1. Bảng so sánh đặc tính giữa hai phương pháp

| Đặc tính | RNN / LSTM / GRU | Attention Mechanism |
| :--- | :---: | :---: |
| **Thứ tự chuỗi** | $\checkmark$ | $\times$ (cần Positional Encoding) |
| **Trạng thái ẩn đệ quy** | $\checkmark$ | Không bắt buộc |
| **Tính toán tuần tự** | $\checkmark$ | Không bắt buộc |
| **Tương tác trực tiếp giữa các token** | Limited | $\checkmark$ |
| **Tương tác khoảng cách xa** | Difficult | Easier |
| **Tính toán song song** | Limited | $\checkmark$ |
| **Chi phí theo độ dài chuỗi** | Gần tuyến tính theo bước thời gian $\mathcal{O}(T)$ | $\mathcal{O}(T^2)$ |
| **Biểu diễn ngữ cảnh** | Recurrent state ($h_T$) | Weighted combination |

---

## 2. Phân tích nguyên lý và Trả lời câu hỏi chuyên sâu

### A. Attention giải quyết được những vấn đề gì của kiến trúc đệ quy tuần tự?

1. **Khắc phục nút thắt tính toán tuần tự và mở ra khả năng song song hóa:**
   * **Mô hình đệ quy:** Việc tính toán tại bước thời gian $t$ bắt buộc phải chờ kết quả bước $t-1$. Bản chất đệ quy tuần tự làm cho mô hình không thể tính toán song song hóa trên phần xử lý đồ họa, khiến thời gian huấn luyện bị kéo dài.
   * **Cơ chế chú ý:** Tính toán ma trận chú ý giữa toàn bộ các cặp từ cùng một lúc thông qua các phép nhân ma trận song song. Điều này loại bỏ hoàn toàn nút thắt phụ thuộc thời gian, giúp tăng tốc độ huấn luyện lên nhiều lần.

2. **Giải quyết vấn đề phụ thuộc khoảng cách xa và tiêu biến gradient:**
   * **Mô hình đệ quy:** Dù có các cổng điều khiển và trạng thái ô nhớ, tín hiệu ngữ cảnh vẫn phải truyền qua các bước trung gian. Khi độ dài chuỗi lớn, thông tin ở các bước đầu tiên vẫn bị nhạt dần hoặc biến dạng.
   * **Cơ chế chú ý:** Tạo ra kết nối trực tiếp giữa hai từ bất kỳ trong chuỗi với khoảng cách đường truyền cố định. Nhờ đó, thông tin ngữ cảnh giữa các từ xa nhau được trao đổi trực tiếp mà không bị suy hao qua các bước trung gian.

3. **Loại bỏ hiện tượng nút thắt thông tin:**
   * **Mô hình đệ quy:** Bắt buộc phải nén toàn bộ thông tin của một văn bản dài vào một vector trạng thái ẩn cố định, dẫn đến việc thất thoát thông tin quan trọng.
   * **Cơ chế chú ý:** Tạo ra biểu diễn ngữ cảnh linh hoạt bằng cách tính tổng có trọng số của toàn bộ các vector giá trị, giữ lại đầy đủ thông tin chi tiết của từng vị trí trong câu.

---

### B. Attention tạo ra những vấn đề mới nào?

1. **Bùng nổ chi phí tính toán và bộ nhớ theo cấp số nhân bậc hai $\mathcal{O}(T^2)$:**
   * Việc tính toán ma trận tương quan giữa mọi cặp từ đòi hỏi bộ nhớ và số phép tính tăng theo cấp số nhân bậc hai. Khi độ dài chuỗi tăng gấp 10 lần, số phần tử ma trận chú ý cần lưu trữ tăng lên 100 lần, dẫn đến sự cố tràn bộ nhớ rất nhanh khi xử lý các văn bản dài.

2. **Thất thoát thông tin thứ tự tự nhiên nếu không có mã hóa vị trí:**
   * Do phép nhân ma trận không phụ thuộc vào thứ tự xuất hiện của các từ, cơ chế chú ý thuần túy có tính chất bất biến với phép hoán vị. Nếu không chèn thêm mã hóa vị trí, mô hình sẽ xem các câu chứa cùng tập hợp từ nhưng khác thứ tự là hoàn toàn giống nhau.

3. **Hiện tượng hội tụ lệch trọng số chú ý và khó giải thích hoàn toàn:**
   * Trọng số chú ý lớn không đồng nghĩa hoàn toàn với mức độ đóng góp thực sự của từ đó vào quyết định phân loại. Việc phân tích trọng số chú ý chỉ mang tính chất đưa ra giả thuyết chỉ dấu trực quan chứ không phải là lời giải thích nguyên nhân hoàn chỉnh cho mô hình.

---

## 29. Phản tư cá nhân gắn với thực nghiệm thật (`lab06/results.csv`)

- **Tóm tắt số liệu thực nghiệm thật đối chiếu:**
  - **Exp 4 (IMDb 25,000 mẫu test):** `SelfAttentionClassifier` đạt `Test Macro-F1 = 0.8217` (`Test Accuracy = 0.8217`), `Train Time = 3.311 s`, `Peak GPU = 190.07 MB` (`2,609,921` tham số) so với `LSTMClassifier` đạt `Test Macro-F1 = 0.7889` (`Test Accuracy = 0.7917`), `Train Time = 11.065 s`, `Peak GPU = 208.76 MB` (`2,692,225` tham số).
  - **Exp 5 (Chi phí GPU theo $T$, $B=16, d=128$):** `T=32..256` có thời gian Fwd+Bwd gần phẳng (`0.6747–0.7475 ms`, bộ nhớ `107.46–131.58 MB`); từ `T=512` (`1.5507 ms`, `189.58 MB`) lên `T=1024` (`6.4544 ms`, `401.58 MB`), thời gian tăng `4.16×` và bộ nhớ tăng thêm `+212.00 MB`.
  - **Exp 2B (Scaling $d_k$):** Không chia $\sqrt{d_k}$ làm phương sai tăng tới `510.4383`, trọng số cực đại đạt `0.9427` và entropy sụp xuống `0.1375 nats` tại $d_k=512$; ngược lại khi có scaling, phương sai giữ quanh `1.0` (`0.9969–1.0278`) và entropy ổn định ở `2.3470–2.3742 nats`.

### 1. Trải nghiệm thực tế về tốc độ song song hóa (`3.34×`) và chi phí bậc hai $\mathcal{O}(T^2)$ trên RTX 5060 Ti
- Khi tự cài đặt `SelfAttentionClassifier` bằng các phép chiếu tuyến tính `q_proj/k_proj/v_proj` và phép nhân ma trận theo lô `torch.bmm` trên NVIDIA GeForce RTX 5060 Ti, điểm ấn tượng nhất là sự tương phản trực tiếp giữa lý thuyết độ phức tạp và hiệu năng đo thực tế. Ở độ dài `MAX_LEN=128` trong Exp 4, `SelfAttentionClassifier` huấn luyện nhanh hơn `LSTMClassifier` **3.34×** (`3.311 s` so với `11.065 s`), tốn ít Peak GPU Memory hơn (`190.07 MB` so với `208.76 MB`), đồng thời đạt Test Macro-F1 cao hơn `+0.0328` (`0.8217` vs `0.7889`). Kết quả này cho thấy loại bỏ vòng lặp phụ thuộc tuần tự theo thời gian mang lại lợi thế thực sự lớn trên GPU hiện đại, và kết nối trực tiếp giữa các token giúp mô hình trích xuất tín hiệu cảm xúc trên chuỗi 128 từ hiệu quả hơn trạng thái ẩn đệ quy cuối cùng của LSTM.
- Tuy nhiên, Exp 5 cũng giúp tôi nhìn thấy giới hạn rất rõ của Self-Attention mà bảng Exp 4 dễ che khuất. Với $T \le 256$, thời gian Fwd+Bwd gần như không đổi (`~0.67–0.75 ms`) vì độ trễ bị chi phối bởi chi phí khởi chạy CUDA kernel trên RTX 5060 Ti. Nhưng ngay khi bước sang chế độ compute/memory-bound từ `T=512` lên `T=1024`, thời gian thực thi bật tăng `4.16×` (`1.5507 ms → 6.4544 ms`) và mức tăng bộ nhớ nhảy từ `+58.00 MB` (bước `256 → 512`) lên `+212.00 MB` (bước `512 → 1024`). Thực nghiệm này xác nhận quy luật $\mathcal{O}(T^2)$ không chỉ tồn tại trên giấy (Prediction 4) mà trở thành nút thắt phần cứng thực sự khi độ dài tài liệu tăng, giải thích lý do các kiến trúc xử lý văn bản dài phải dùng FlashAttention, cơ chế attention thưa hoặc chiến lược cắt cửa sổ ngữ cảnh.

### 2. Vai trò của Padding Masking và Masked Mean Pooling khi xử lý `<PAD>`
- Một bài học kỹ thuật rất cụ thể khi tự viết Self-Attention từ đầu là tác động của token đệm `<PAD>=0` ở hai tầng khác nhau:
  1. **Tại tầng Attention (`masked_fill` trên padding keys):** Nếu không gán $-\infty$ cho các vị trí `<PAD>` trước hàm Softmax, các vị trí đệm vẫn nhận được trọng số chú ý dương (khác $0$). Với những bình luận ngắn như `test_idx=313` (chỉ có `42` token thật trên `128` vị trí, tức hơn 67% chuỗi là `<PAD>`), trọng số bị rò rỉ vào các vị trí đệm sẽ làm nhiễu trực tiếp vector ngữ cảnh $Z = A V$ và làm sai lệch biểu đồ heatmap.
  2. **Tại tầng tổng hợp câu (Masked Mean Pooling):** Ngay cả khi padding keys đã bị che trong ma trận $A$, các hàng tương ứng với padding queries vẫn tạo ra vector đầu ra khác $0$ sau phép nhân $AV$. Nếu lấy trung bình cộng trên toàn bộ $T=128$ vị trí, biểu diễn câu ngắn sẽ bị pha loãng tỷ lệ nghịch với độ dài thực của văn bản. **Masked mean pooling** chỉ cộng dồn và chia theo số token thực tế $L$, giúp giữ ổn định biên độ biểu diễn giữa câu dài (`128` tokens) và câu ngắn (`42` hoặc `66` tokens), đồng thời ngăn nhiễu từ `<PAD>` lan sang tầng phân loại tuyến tính.

### 3. Vì sao *"Attention is not Explanation"* (Jain & Wallace, 2019)
- Trước khi phân tích lỗi thật trên IMDb, rất dễ rơi vào trực giác sai lầm rằng token nào có trọng số attention cao nhất thì đó chính là "lý do" mô hình ra quyết định. Qua quá trình đối chiếu `attention_heatmap.png` và 8 mẫu lỗi thật trong `error_analysis.md`, tôi nhận thấy lập luận *"Attention is not Explanation"* của Jain & Wallace (2019) có cơ sở rất chặt chẽ cả về toán học lẫn thực nghiệm:
  - **Về mặt kiến trúc:** Ma trận trọng số $A$ chỉ là hệ số trộn cho các vector Value $V$ ($Z = A V$), trước khi đi qua masked mean pooling, dropout và lớp phân loại tuyến tính. Một token có trọng số $\alpha_j$ lớn nhưng vector $V_j$ có chuẩn nhỏ hoặc hướng trực giao với siêu phẳng phân loại có thể đóng góp ít hơn một token có $\alpha_j$ nhỏ nhưng $V_j$ mang tín hiệu mạnh; hơn nữa, nhiều phân bố trọng số khác nhau vẫn có thể tạo ra cùng một đầu ra dự đoán.
  - **Về mặt bằng chứng thực nghiệm trong Lab 06:** Trong `attention_heatmap.png` (câu Negation *"This movie was not good at all and completely boring"*, `P(Pos)=0.011`), query `not` dồn trọng số `0.71` vào `boring` nhưng chỉ `0.02` vào `good`. Ở mẫu lỗi `test_idx=313` (False Positive, `prob_pos=0.9855`), 3 token đứng đầu Top-5 lại là các từ trung tính/hành động (`put: 0.0494`, `rent: 0.0445`, `tonight: 0.0387`). Hay ở `test_idx=23174` (False Negative, `prob_pos=0.0126`), việc Top-5 chỉ gồm `boring`, `lame`, `laughable`, `stupid`, `annoying` là dấu hiệu tương quan gợi mở giả thuyết về thiếu Positional Encoding và sự áp đảo của từ vựng tiêu cực trong không gian biểu diễn, nhưng không đủ để kết luận nhân quả rằng mô hình "chỉ nhìn 5 từ đó" hay "bỏ qua từ `never`".
- Vì vậy, trong thực hành NLP, tôi xem attention weights là một **tín hiệu chẩn đoán thăm dò (diagnostic hypothesis)** hữu ích để gợi ý kiểm tra kiến trúc (như bổ sung Positional Encoding hoặc xử lý cắt cụt `MAX_LEN=128`), chứ không bao giờ coi đó là lời giải thích nhân quả hoàn chỉnh cho quyết định của mạng neural.

---

# 30. AI Policy — Báo cáo minh bạch sử dụng AI (LAB 06)

- **Phạm vi hỗ trợ kỹ thuật của công cụ AI:**
  - Hỗ trợ xây dựng và rà soát các bài kiểm thử đơn vị (unit/smoke tests) cho cài đặt NumPy thuần trong `attention_numpy.py` (kiểm tra chuẩn hóa tổng trọng số, ổn định số học với logits lớn, masking không sinh `NaN`, hiệu ứng Temperature và đối chiếu Bài 21).
  - Hỗ trợ kiểm tra, gỡ lỗi kỹ thuật đường dẫn/chế độ offline cache, đo thời gian và Peak GPU Memory trên PyTorch trong pipeline thực nghiệm `self_attention.ipynb`, cũng như tự động hóa việc trích xuất bảng số liệu thật (`results.csv`, `results_csv/*.csv`) và xuất biểu đồ (`attention_heatmap.png`, `confusion_matrix.png`).
  - Hỗ trợ chuẩn hóa cấu trúc trình bày Markdown/LaTeX để báo cáo mạch lạc, dễ đối chiếu.
- **Phần tự thực hiện và tự kiểm chứng của sinh viên:**
  - Toàn bộ bài giải tính tay (`calculations.md`) và các dự đoán kèm lập luận toán học trước thực nghiệm (`prediction.md`) đều do sinh viên tự tính toán và viết độc lập.
  - Toàn bộ phần diễn giải định lượng Exp 2B/4/5, quan sát `attention_heatmap.png`, phân tích chi tiết 4 mẫu dự đoán sai thật trong `error_analysis.md`, bảng so sánh Lab 05–Lab 06 và bài phản tư cá nhân trong `reflection.md` đều do sinh viên trực tiếp hoàn thiện, kiểm tra và đối chiếu từng con số với `lab06/results.csv`, `lab06/results_csv/` và các hình ảnh kết quả chạy thật.
- **Cam kết liêm chính học thuật:**
  - Không sử dụng các lớp Attention dựng sẵn bị cấm (`torch.nn.MultiheadAttention`, `keras.layers.Attention`); mọi phép toán Scaled Dot-Product Attention và Self-Attention đều được cài đặt thủ công.
  - Không bịa đặt, làm tròn sai lệch hay chỉnh sửa số liệu thực nghiệm; mọi nhận định từ trọng số attention đều được trình bày trung thực ở mức giả thuyết theo đúng tinh thần *"Attention is not Explanation"* (Jain & Wallace, 2019).
