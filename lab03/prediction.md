## 9. Prediction trước experiment

### Prediction 1: Những từ nào gần nhau nhất?
**Tập từ:** `doctor`, `physician`, `hospital`, `banana`, `car`

*   **Prediction:** `doctor` và `physician` sẽ có khoảng cách gần nhau nhất. Nhóm `doctor/physician` cũng sẽ tương đối gần với `hospital`. Hai từ `banana` và `car` sẽ nằm xa nhất so với nhóm trên và xa nhau.
*   **Reason:** Theo nguyên lý phân bố, các từ xuất hiện trong những ngữ cảnh giống nhau sẽ có vector gần nhau. `doctor` và `physician` là từ đồng nghĩa nên có thể thay thế trực tiếp cho nhau trong câu. `hospital` liên quan chặt chẽ về mặt chủ đề. `banana` và `car` không có liên hệ ngữ nghĩa nào đáng kể với nhóm y tế.
*   **Confidence:** Rất cao (95%)

---

### Prediction 2: Nếu context window tăng từ 2 $\rightarrow$ 5, similarity có thay đổi không?

*   **Prediction:** Có thay đổi rõ rệt.
*   **Reason:** Kích thước cửa sổ quyết định loại quan hệ ngữ nghĩa mà mô hình học được. 
    *   Cửa sổ nhỏ ($k=2$) thường bắt được các mối quan hệ ngữ pháp và sự thay thế trực tiếp. 
    *   Cửa sổ lớn ($k=5$ hoặc lớn hơn) sẽ bắt được các mối quan hệ theo chủ đề. Do đó, khi tăng window lên 5, độ tương đồng giữa các từ liên quan về mặt chủ đề (ví dụ: `doctor` và `hospital`) sẽ tăng lên đáng kể so với lúc $k=2$.
*   **Confidence:** Cao (90%)

---

### Prediction 3: Nếu embedding dimension 50 $\rightarrow$ 100 $\rightarrow$ 300 thì chất lượng có chắc chắn tăng không?

*   **Prediction:** Không chắc chắn. Việc tăng số chiều thường làm tăng chất lượng ở giai đoạn đầu, nhưng không tăng vô hạn và phụ thuộc rất lớn vào kích thước tập dữ liệu.
*   **Reason:** Vector nhiều chiều hơn cho phép mô hình biểu diễn nhiều đặc trưng ngữ nghĩa phức tạp hơn. Tuy nhiên, nếu corpus nhỏ, việc dùng số chiều quá lớn sẽ dẫn đến hiện tượng over-parameterized, gây ra nhiễu và làm giảm khả năng tổng quát. Chất lượng thường có điểm bão hòa.
*   **Confidence:** Cao (90%)

---

### Prediction 4: Từ `doctor` và `physician` có chắc chắn gần nhau không nếu corpus chỉ có 100 câu?

*   **Prediction:** Không chắc chắn.
*   **Reason:** Dữ liệu quá nhỏ sẽ dẫn đến vấn đề thưa thớt dữ liệu. Với chỉ 100 câu, khả năng cao là `doctor` và `physician` không xuất hiện đủ nhiều, hoặc ngữ cảnh xung quanh chúng trong tập 100 câu này bị lệch và không đủ đa dạng để mô hình học được phân bố thống kê chung của hai từ. Thuật toán embedding cần hàng triệu đến hàng tỷ token để hội tụ và nhận diện chính xác các từ đồng nghĩa.
*   **Confidence:** Rất cao (95%)

## CBOW và Skip-gram khác biệt cốt lõi ở việc đảo ngược vai trò của dữ liệu đầu vào và nhãn dự đoán cho nhau.

| Mô hình | Input| Target | Bản chất |
| :--- | :--- | :--- | :--- |
| **CBOW** | Các từ ngữ cảnh | Từ trung tâm | Dùng nhiều từ xung quanh để đoán 1 từ ở giữa. |
| **Skip-gram** | Từ trung tâm | Các từ ngữ cảnh | Dùng 1 từ ở giữa để đoán từng từ xung quanh nó. |

Ví dụ với câu `"the cat eats fish"`, xét cửa sổ ngữ cảnh $k=1$ và từ trung tâm là **"cat"**:

*   **CBOW:**
    *   Input: `["the", "eats"]`
    *   Target: `"cat"`
*   **Skip-gram:** 
    *   Input: `"cat"`
    *   Target: Sinh ra 2 mẫu huấn luyện với 2 target độc lập là `"the"` và `"eats"` (cặp `("cat", "the")` và `("cat", "eats")`).

## Bài tập prediction — CBOW vs Skip-gram

**Câu đầu vào:** "the cat eats fish"
**Tokens:** `["the", "cat", "eats", "fish"]`
**Context window:** $k = 1$

Dưới đây là các training examples được tạo ra cho hai kiến trúc CBOW và Skip-gram:

### 1. CBOW
**Mục tiêu:** Dự đoán từ trung tâm dựa trên các từ ngữ cảnh.
**Cấu trúc:** `([Context words], Target word)`

*   Từ trung tâm: **the** $\rightarrow$ Ngữ cảnh: `["cat"]`
    $\Rightarrow$ Training example 1: `(["cat"], "the")`
*   Từ trung tâm: **cat** $\rightarrow$ Ngữ cảnh: `["the", "eats"]`
    $\Rightarrow$ Training example 2: `(["the", "eats"], "cat")`
*   Từ trung tâm: **eats** $\rightarrow$ Ngữ cảnh: `["cat", "fish"]`
    $\Rightarrow$ Training example 3: `(["cat", "fish"], "eats")`
*   Từ trung tâm: **fish** $\rightarrow$ Ngữ cảnh: `["eats"]`
    $\Rightarrow$ Training example 4: `(["eats"], "fish")`

---

### 2. Skip-gram
**Mục tiêu:** Dự đoán các từ ngữ cảnh xung quanh khi biết từ trung tâm.
**Cấu trúc:** `(Target word, Context word)`

*   Từ trung tâm: **the** $\rightarrow$ Ngữ cảnh: `["cat"]`
    $\Rightarrow$ Training example 1: `("the", "cat")`
*   Từ trung tâm: **cat** $\rightarrow$ Ngữ cảnh: `["the", "eats"]`
    $\Rightarrow$ Training example 2: `("cat", "the")`
    $\Rightarrow$ Training example 3: `("cat", "eats")`
*   Từ trung tâm: **eats** $\rightarrow$ Ngữ cảnh: `["cat", "fish"]`
    $\Rightarrow$ Training example 4: `("eats", "cat")`
    $\Rightarrow$ Training example 5: `("eats", "fish")`
*   Từ trung tâm: **fish** $\rightarrow$ Ngữ cảnh: `["eats"]`
    $\Rightarrow$ Training example 6: `("fish", "eats")`

---

## Đối chiếu sau thực nghiệm (Dữ liệu thật từ `stanfordnlp/imdb` — `lab03/results.csv`)

### Số liệu thực nghiệm chính
- **Exp 1 (Co-occurrence thuần NumPy, `|V|=2000`):** `w=1` sparsity `96.32%` (`cos(film,movie)=0.8442`) → `w=2` `93.07%` (`0.8698`) → `w=5` `85.49%` (`0.8060`, `cos(good,bad)=0.9151`).
- **Exp 2 (CBOW vs Skip-gram, `d=100, w=5, epochs=10`):** CBOW (`0.99s`): `film-movie=0.9151, actor-actress=0.9077, good-bad=0.7508`; Skip-gram (`3.23s`): `film-movie=0.8059, actor-actress=0.7725, good-bad=0.5912`.
- **Exp 3 (Window sweep Skip-gram `w=2 → 5 → 10`):** `film-movie: 0.8678 → 0.8366 → 0.7238`, `actor-actress: 0.8388 → 0.7619 → 0.6199`, `director-film: 0.3263 → 0.3155 → 0.3837`.

## 6. Số liệu Exp 4 (Anti-Leakage) để sinh viên đối chiếu với `prediction.md`

- Tách phân tầng: **1,600 train / 400 test** (`test_size=0.2, stratify=labels, random_state=42`); Word2Vec chỉ huấn luyện trên tập train (`vocab=5,976`).
- `dim = 50`: Train Time = `2.3832s`, Size = `1,167.2 KB`, Train Acc = `0.7856`, **Test Acc = `0.7650`**, **Test Macro-F1 = `0.7649`**.
- `dim = 100`: Train Time = `2.5606s`, Size = `2,334.4 KB`, Train Acc = `0.7881`, **Test Acc = `0.7775`**, **Test Macro-F1 = `0.7775`** *(tốt nhất trên test)*.
- `dim = 300`: Train Time = `3.8273s`, Size = `7,003.1 KB`, Train Acc = `0.7831`, **Test Acc = `0.7625`**, **Test Macro-F1 = `0.7624`** *(giảm nhẹ do over-parameterized trên 1,600 review trong khi tốn bộ nhớ gấp 3 lần `d=100` và gấp 6 lần `d=50`)*.

### Tự đối chiếu 4 Prediction ban đầu
- **Prediction 1 (Nhóm từ đồng nghĩa – chủ đề – không liên quan):** **Khớp dự đoán ở 3 nhóm mục tiêu chính, nhưng bộc lộ ngoại lệ quan trọng ở nhóm từ trái nghĩa.** Do thực nghiệm chạy trên miền review điện ảnh `stanfordnlp/imdb` (thay vì miền y tế `doctor/physician/hospital`), đối chiếu trên 12 cặp từ của `lab03/results.csv` cho thấy nhóm đồng nghĩa/vai trò có độ tương đồng cao nhất (Skip-gram `d=100, w=5`: `film-movie = 0.8059`, `actor-actress = 0.7725`, `bad-terrible = 0.6842`; trung bình `Synonym/Role = 0.7725`, `Synonym = 0.6389`; ở CBOW còn cao hơn với `film-movie = 0.9151`, `actor-actress = 0.9077`), tiếp theo là nhóm liên quan chủ đề (`Topical` trung bình `0.4306`: `funny-comedy = 0.4590`, `horror-scary = 0.4484`, `director-film = 0.3845`), và thấp nhất là nhóm không liên quan (`Unrelated` trung bình `0.2605` ở Skip-gram; `film-car = -0.0408` và `movie-table = 0.0119` ở CBOW). Điểm ngoài dự đoán ban đầu là nhóm trái nghĩa (`Antonym` trung bình `0.5216` ở Skip-gram) lại cao hơn cả nhóm chủ đề: `good-bad` đạt `0.5912` (Skip-gram), `0.7508` (CBOW) và `0.9151` (Co-occurrence `w=5`), do các từ trái nghĩa chia sẻ cùng khung cú pháp đánh giá phim.
- **Prediction 2 (Window `2 → 5 → 10`):** **Khớp với xu hướng cốt lõi đã dự đoán.** Trong Exp 3 (Word2Vec Skip-gram `d=100`), khi mở rộng cửa sổ từ `w=2 → 5 → 10`, độ tương đồng của các cặp đồng nghĩa/thay thế trực tiếp (paradigmatic) giảm đều: `film-movie` giảm `0.8678 → 0.8366 → 0.7238`, `actor-actress` giảm `0.8388 → 0.7619 → 0.6199`, `good-great` giảm `0.6007 → 0.5422 → 0.4877`, và `bad-terrible` giảm `0.6871 → 0.6753 → 0.6293`. Ngược lại, quan hệ chủ đề rộng hơn tăng lên khi mở rộng cửa sổ: `director-film` tăng từ `0.3263` (`w=2`) lên `0.3837` (`w=10`), trong khi `funny-comedy` (`0.4595 → 0.5065`) và `music-song` (`0.5427 → 0.5471`) đạt đỉnh tại `w=5`. Xu hướng này cũng rất rõ ở Exp 1 (Co-occurrence `w=1 → 2 → 5`), khi độ thưa giảm từ `96.32%` xuống `85.49%` còn các cặp chủ đề tăng mạnh (`director-film: 0.3955 → 0.6485 → 0.8615`, `funny-comedy: 0.3163 → 0.5334 → 0.7565`). Tuy vậy, thực nghiệm cũng cho thấy không phải mọi cặp chủ đề đều tăng đơn điệu đến `w=10` (chẳng hạn `horror-scary` giảm nhẹ `0.4628 → 0.4419 → 0.4096` do hai từ thường đứng sát nhau trong cụm ngắn) và chi phí huấn luyện tăng hơn 3 lần (`1.8551s → 5.8547s`).
- **Prediction 3 (Dim `50 → 100 → 300`):** **Khớp hoàn toàn với dự đoán về điểm bão hòa và hiện tượng over-parameterized.** Trong Exp 4 (anti-leakage trên 1,600 train / 400 test, `vocab = 5,976`), tăng từ `d=50` lên `d=100` cải thiện rõ rệt hiệu năng phân loại cảm xúc từ `Test Acc = 0.7650` (`Test Macro-F1 = 0.7649`) lên mức cao nhất **`Test Acc = 0.7775` (`Test Macro-F1 = 0.7775`)**, với thời gian huấn luyện chỉ tăng nhẹ (`2.3832s → 2.5606s`) và dung lượng `2,334.4 KB`. Tuy nhiên, khi đẩy lên `d=300`, hiệu năng giảm xuống `Test Acc = 0.7625` (`Test Macro-F1 = 0.7624`, ngay cả `Train Acc` cũng giảm nhẹ từ `0.7881` xuống `0.7831`), đồng thời cosine của các cặp đồng nghĩa giảm dần (`film-movie: 0.9153 → 0.7972 → 0.7435`; `actor-actress: 0.8333 → 0.7762 → 0.7534`) dù chi phí tăng mạnh (`3.8273s`, `7,003.1 KB` — gấp 3 lần `d=100` và gấp 6 lần `d=50`). Điều này xác nhận trên corpus 1,600 văn bản, 300 chiều là dư tham số so với lượng mẫu ngữ cảnh quan sát được.
- **Prediction 4 (Kích thước corpus):** **Khớp hoàn toàn với dự đoán, thậm chí được minh chứng ngay trên 2,000 review IMDb (`471,093` tokens, `|V| = 6,884` với `min_count = 5`).** Với các từ xuất hiện dày đặc và đa dạng ngữ cảnh trong miền phim như `film` (`3,343` lần), `movie` (`3,382` lần), `actor` (`188` lần), `actress` (`88` lần), 2,000 review đủ để phân bố đồng xuất hiện hội tụ ổn định (`film-movie = 0.8059–0.9151`, 5/6 phép analogy đạt `Hit@1`). Ngược lại, ngay ở quy mô gấp hàng chục lần 100 câu, các từ tần suất thấp hoặc lệch ngữ cảnh miền vẫn bị méo mạnh: `king` (`94` lần) và `queen` (`37` lần) không đủ ngữ cảnh hoàng gia và bị áp đảo bởi *Stephen King* / *The Lion King* khiến `king - man + woman` ra `stephen (0.5703)` (`Hit@1 = 0, Hit@5 = 0`); các từ hiếm như `table` (`21` lần) cũng còn nhiễu nền (`movie-table = 0.2943` ở Skip-gram). Vì vậy, với corpus chỉ 100 câu, dữ liệu quá thưa sẽ khiến hai từ đồng nghĩa như `doctor` và `physician` không thể đảm bảo có vector gần nhau.
