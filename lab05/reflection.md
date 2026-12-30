### 25. So sánh với LAB 04

#### 1. Bảng so sánh đặc tính giữa các phương pháp

| Đặc tính | TF-IDF + LR | Avg Word2Vec + LR | RNN | LSTM | GRU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Biểu diễn dữ liệu** | Sparse | Dense | Dense | Dense | Dense |
| **Thứ tự từ** | Limited | $\times$ | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| **Trạng thái phụ thuộc ngữ cảnh** | $\times$ | $\times$ | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| **Phụ thuộc xa** | $\times$ | $\times$ | Limited | Improved | Improved |
| **Chi phí tính toán** | Low | Low | Higher | Higher | Higher |
| **Biểu diễn từ** | 1 Vector / Word | Vector Embedding | Vector Embedding | Vector Embedding | Vector Embedding |

---

#### 2. Phân tích nguyên lý và hạn chế của mô hình

##### A. RNN / LSTM / GRU giải quyết vấn đề gì mà Average Word2Vec không giải quyết tốt?

1. **Khôi phục và bảo toàn Thứ tự từ:**
   * **Average Word2Vec:** Thực hiện lấy trung bình cộng tất cả các vector từ trong văn bản. Phép cộng có tính chất giao hoán nên làm mất hoàn toàn thứ tự từ. Hai câu có ý nghĩa trái ngược nhau như *"not bad, actually good"* và *"bad, not actually good"* sẽ cho ra biểu diễn vector trùng khớp hoàn toàn.
   * **RNN / LSTM / GRU:** Xử lý dữ liệu tuần tự theo từng bước thời gian. Việc cập nhật trạng thái ẩn đệ quy qua công thức $h_t = f(h_{t-1}, x_t)$ giúp mô hình mã hóa trực tiếp thứ tự xuất hiện của từ vào không gian ngữ cảnh.

2. **Xây dựng Trạng thái phụ thuộc ngữ cảnh:**
   * **Average Word2Vec:** Mỗi từ chỉ có một biểu diễn vector tĩnh cố định, không thay đổi theo các từ xung quanh.
   * **RNN / LSTM / GRU:** Trạng thái ẩn $h_t$ biến đổi liên tục qua từng bước thời gian. Cùng một từ khi đứng ở các ngữ cảnh khác nhau sẽ tạo ra các trạng thái ẩn khác nhau, giúp nhận diện chính xác cấu trúc phủ định hoặc đảo ngữ.

3. **Mã hóa mối quan hệ phụ thuộc theo chuỗi:**
   * Các kiến trúc đệ quy duy trì đường truyền bộ nhớ qua thời gian, cho phép trích xuất các mẫu ngữ pháp và ngữ cảnh kéo dài thay vì nén phẳng toàn bộ văn bản thành một vector tĩnh.

##### B. RNN / LSTM / GRU vẫn còn tồn tại những vấn đề gì?

1. **Chi phí tính toán cao và nút thắt tính toán tuần tự:**
   * Việc tính toán ở bước $t$ bắt buộc phải chờ kết quả từ bước $t-1$. Bản chất phụ thuộc thời gian này làm mô hình không thể tính toán song song hóa hiệu quả trên GPU, dẫn đến thời gian huấn luyện tăng mạnh so với các phương pháp truyền thống.

2. **Hạn chế về khoảng cách phụ thuộc xa và nút thắt thông tin:**
   * **Simple RNN:** Bị ảnh hưởng nghiêm trọng bởi hiện tượng tiêu biến gradient khi lan truyền ngược qua chuỗi dài, làm mất hoàn toàn thông tin ở đầu câu.
   * **LSTM / GRU:** Mặc dù đã khắc phục hiện tượng tiêu biến gradient nhờ cơ chế cổng và trạng thái ô nhớ, mô hình vẫn gặp hiện tượng nút thắt thông tin khi bắt buộc phải nén toàn bộ nội dung của một chuỗi dài vào một vector trạng thái ẩn có kích thước cố định.

3. **Rủi ro mất mát thông tin do cắt ngắn chuỗi và nhiễu từ token độn:**
   * Việc cố định độ dài đầu vào làm mất các thông tin quan trọng nằm ngoài ngưỡng cắt, trong khi việc chèn quá nhiều token độn đối với câu ngắn sẽ làm loãng tín hiệu gradient.

4. **Hạn chế đối với ngữ cảnh mỉa mai và cấu trúc phi tuần tự:**
   * Do cơ chế đọc duyệt theo một chiều, mô hình dễ bị thiên vị bởi các từ xuất hiện gần cuối hoặc các từ có trọng số từ vựng mạnh ở đầu câu, dẫn đến dự đoán sai đối với các câu mang ý nghĩa mỉa mai hoặc câu có cấu trúc phức tạp.

---

### 26. Phản tư cá nhân gắn với thực nghiệm thật (Packed RNN/LSTM/GRU)

- **Số liệu đối chiếu thật (`lab05/results.csv`):** TF-IDF + Logistic Regression đạt Test Macro-F1 `0.8999` (`Val Loss = 0.2696`, `20,001` tham số, `13.55s` trên CPU), Simple RNN đạt `0.7317` (`2,593,153` tham số, `59.07s`), LSTM đạt `0.8441` (`2,692,225` tham số, `40.33s`), GRU đạt `0.8609` (`2,659,201` tham số, `40.54s`); Exp 5 trên GRU với `max_len = 50 / 100 / 200` tăng đều `0.7631 → 0.8169 → 0.8609` (`21.55% → 41.62% → 68.73%` token giữ lại); Application Demo trên Best GRU (Epoch 8) dự đoán đúng `6/6` câu kiểm thử với phổ xác suất phân tách rõ (`0.0010`–`0.9893`, xử lý đúng cả phủ định *"not bad at all"* ở `0.9681` và đảo chiều cảm xúc *"started great ... ruined everything"* ở `0.1698`).

1. **Bài học thực tế từ lỗi post-padding không masking so với `pack_padded_sequence`:**
   - Một bài học kỹ thuật quan trọng nhất trong Lab 05 là sự khác biệt giữa lý thuyết mô hình và cài đặt thực tế trên chuỗi có độ dài biến thiên. Với phân bố độ dài IMDb lệch phải (`median = 173`, `min = 6`), nếu chỉ độn `<PAD>` ở cuối đến `max_len = 200` rồi trích xuất trạng thái ẩn tại bước cuối cố định, các mô hình hồi quy vẫn tiếp tục đẩy trạng thái ẩn qua hàng chục đến hàng trăm bước `<PAD>` (chịu tác động của ma trận $W_{hh}$, độ lệch $b_h$ và các cổng), làm suy biến tín hiệu ngữ nghĩa và làm nhiễu gradient khi lan truyền ngược.
   - Khi áp dụng `torch.nn.utils.rnn.pack_padded_sequence(..., batch_first=True, enforce_sorted=False)` và kiểm chứng đơn vị tính bất biến padding (`max_abs_diff = 0.00e+00` cho cả RNN, LSTM và GRU), trạng thái ẩn `h_n[-1]` luôn được chốt tại đúng token thật cuối cùng. Nhờ đó, kết quả thực nghiệm khớp với kỳ vọng kiến trúc: LSTM đạt `0.8441` và GRU đạt `0.8609`, vượt xa Simple RNN (`0.7317`) từ `+11.24` đến `+12.92` điểm phần trăm.

2. **Vì sao TF-IDF + Logistic Regression (`0.8999`) vẫn vượt GRU (`0.8609`) trên 20,000 mẫu train IMDb:**
   - Kết quả này xác nhận trực tiếp nhận định thận trọng ở *Prediction 5* (`prediction.md`) rằng mô hình chuỗi không tự động thắng mô hình tuyến tính trên mọi bài toán và quy mô dữ liệu. Có 4 nguyên nhân thực chứng giải thích khoảng cách `+3.90` điểm phần trăm giữa TF-IDF + LR và Packed GRU:
     - **Độ phủ toàn bộ văn bản (không bị truncation):** TF-IDF + LR khai thác `100.00%` token của mọi review IMDb, trong khi GRU với `max_len = 200` chỉ giữ lại `68.73%` tổng số token. Thống kê lỗi cho thấy tỷ lệ sai trên mẫu bị cắt (`18.17%`) cao hơn rõ rệt so với mẫu không bị cắt (`11.03%`).
     - **Tỷ lệ tham số trên kích thước dữ liệu & bài toán tối ưu lồi:** Logistic Regression chỉ có `20,001` tham số với hàm mục tiêu lồi, ít rủi ro overfitting trên `20,000` mẫu train (`Val Loss = 0.2696`). Ngược lại, GRU phải học từ đầu `2,659,201` tham số (riêng bảng `Embedding(20000, 128)` đã chiếm `2.56M` tham số) mà không dùng pretrained embedding, dẫn tới khoảng cách `Train Loss = 0.1747` vs `Val Loss = 0.3683` ở epoch 8.
     - **Đặc thù phân loại cảm xúc ở cấp tài liệu dài:** Trên review phim dài, các từ khóa và cụm bigram cảm xúc (như *"not bad"*, *"waste of time"*, *"pure genius"*) xuất hiện rải rác ở nhiều vị trí; TF-IDF (1–2 gram) cộng gộp trực tiếp trọng số toàn cục mà không chịu nút thắt nén vào một vector ẩn 128 chiều duy nhất `h_n[-1]`.
     - **Ưu thế bổ sung của mô hình chuỗi:** Dù tổng điểm Test Macro-F1 thấp hơn TF-IDF trên IMDb 20k, kết quả Application Demo (`6/6` đúng trên câu phủ định và tương phản hai vế) cùng độ nhạy thứ tự từ cho thấy RNN có cổng (LSTM/GRU) giải quyết được các cấu trúc phụ thuộc ngữ cảnh mà Bag-of-Words hoặc Average Word2Vec ở Lab 04 bỏ lỡ.

3. **Đánh đổi thực tế giữa LSTM (`0.8441`), GRU (`0.8609`) và Simple RNN (`0.7317`):**
   - **GRU vs LSTM:** GRU đạt hiệu năng cao hơn LSTM `+1.68` điểm phần trăm (`0.8609` so với `0.8441`, `Val Loss = 0.3683` so với `0.4057`), đồng thời gọn hơn `33,024` tham số (`2,659,201` so với `2,692,225`), tiêu thụ thời gian huấn luyện và VRAM gần tương đương (`40.54s` / `190.32 MB` so với `40.33s` / `190.49 MB`). Với ngân sách `8` epoch và dữ liệu `20,000` mẫu train từ đầu, cấu trúc gộp cổng gọn nhẹ của GRU (2 cổng: reset, update; không có cell state riêng) giúp hội tụ nhanh hơn từ epoch 3 (`Val Macro-F1 = 0.8267` vs `0.7475` của LSTM) và ít bị thiếu hội tụ hơn.
   - **Simple RNN vs nhóm có cổng:** Dù ít tham số nhất (`2,593,153`) và dùng VRAM thấp nhất (`155.75 MB`), Simple RNN lại huấn luyện chậm hơn trên cấu hình thực chạy (`59.07s`) và có chất lượng thấp nhất (`0.7317`), cho thấy không nên chọn Simple RNN cho bài toán văn bản dài.
   - **Liên hệ Exp 5:** Việc tăng `max_len` từ `50 → 100 → 200` trên GRU nâng Macro-F1 gần `10` điểm phần trăm (`0.7631 → 0.8609`) với thời gian tăng tuyến tính (`14.15s → 22.54s → 40.54s`) và VRAM tăng vừa phải (`136.89 → 156.35 → 190.32 MB`), khẳng định việc lựa chọn độ dài chuỗi hợp lý quan trọng không kém việc chọn kiến trúc cell.

### 27. AI Policy — Báo cáo minh bạch sử dụng AI

- **Phạm vi AI hỗ trợ kỹ thuật:** Công cụ AI được sử dụng có kiểm soát ở vai trò hỗ trợ kỹ thuật gồm: rà soát và gỡ lỗi cài đặt trong `rnn_cell.py` (đối chứng sai số forward và backward với `torch.nn.RNNCell`), khắc phục lỗi post-padding bằng `pack_padded_sequence`, loại bỏ data leakage khi xây dựng từ điển và sửa lỗi suy luận checkpoint trong `sequence_classification.ipynb`, hỗ trợ định dạng mã trực quan hóa biểu đồ (`learning_curves.png`, `confusion_matrix.png`, `exp5_plots.png`, `exp6_position_plot.png`) và xuất đồng bộ bảng `results.csv`.
- **Phạm vi sinh viên tự thực hiện và kiểm chứng:** Toàn bộ nội dung học thuật cốt lõi — bao gồm tính toán tay bước truyền xuôi/ngược và các cổng RNN/LSTM trong `calculations.md`, các dự đoán và lập luận trước thực nghiệm trong `prediction.md`, việc đối chiếu số liệu từ `results.csv` và các biểu đồ để diễn giải learning curves, phân tích nguyên nhân lỗi trên các mẫu dự đoán sai thật trong `error_analysis.md`, cùng phần so sánh với Lab 04 và phản tư thực nghiệm trong `reflection.md` — đều được sinh viên trực tiếp kiểm tra số liệu, đối chiếu đầu ra thực chạy và tự biên soạn.
