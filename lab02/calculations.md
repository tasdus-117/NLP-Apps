# LAB 02 — Theory & Manual Calculations

Tài liệu này chuyển thể đầy đủ phần tính tay từ bản nộp gốc `23001947_NguyenChiHoangTu_lab02.pdf` (trang 1–2), đồng thời bổ sung lập luận chi tiết cho Bài 4, sửa công thức chuỗi Bigram ở Mục 9 và trình bày đầy đủ bước tính số thập phân ở Mục 18.

---

## Mục 7 — Unigram, Bigram & Sentence Probability

### Bài 1: Corpus statistics (`|V| = 7`, `N = 12`) & Unigram probabilities

Từ bản tính tay trong PDF (trang 1):
- Kích thước từ vựng: $|V| = 7$
- Tổng số token trong corpus: $N = 12$
- Công thức ước lượng hợp lý cực đại (MLE) cho mô hình Unigram:

$$P(w) = \frac{\text{Count}(w)}{N}$$

Bảng tần suất và xác suất Unigram được tính trong PDF:

| Từ ($w$) | $\text{Count}(w)$ | Phân số $\frac{\text{Count}(w)}{N}$ | Rút gọn | Giá trị thập phân |
| --- | :---: | :---: | :---: | :---: |
| `the` | 3 | $\frac{3}{12}$ | $\frac{1}{4}$ | $0.2500$ |
| `cat` | 2 | $\frac{2}{12}$ | $\frac{1}{6}$ | $\approx 0.1667$ |
| `fish` | 2 | $\frac{2}{12}$ | $\frac{1}{6}$ | $\approx 0.1667$ |
| `dog` | 1 | $\frac{1}{12}$ | $\frac{1}{12}$ | $\approx 0.0833$ |
| 3 từ còn lại trong $V$ *(gồm `eats`, `likes` ở Bài 2–3 và từ còn lại)* | tổng $4$ | $\frac{4}{12}$ | $\frac{1}{3}$ | $\approx 0.3333$ |
| **Tổng ($|V| = 7$)** | **$12$** | **$\frac{12}{12}$** | **$1$** | **$1.0000$** |

Kiểm tra điều kiện chuẩn hóa phân bố xác suất:

$$\sum_{w \in V} P(w) = \frac{1}{4} + \frac{1}{6} + \frac{1}{6} + \frac{1}{12} + \frac{4}{12} = \frac{3 + 2 + 2 + 1 + 4}{12} = 1$$

---

### Bài 2: Bigram probabilities & Chứng minh tổng xác suất = 1

Công thức Bigram MLE:

$$P(w_i \mid w_{i-1}) = \frac{\text{Count}(w_{i-1}, w_i)}{\text{Count}(w_{i-1})}$$

Các xác suất điều kiện Bigram trích từ PDF (trang 1):

| Bigram $(w_{i-1}, w_i)$ | $\text{Count}(w_{i-1}, w_i)$ | $\text{Count}(w_{i-1})$ | $P(w_i \mid w_{i-1})$ | Giá trị thập phân |
| --- | :---: | :---: | :---: | :---: |
| `("the", "cat")` | 2 | 3 | $\frac{2}{3}$ | $\approx 0.6667$ |
| `("the", "dog")` | 1 | 3 | $\frac{1}{3}$ | $\approx 0.3333$ |
| `("cat", "eats")` | 1 | 2 | $\frac{1}{2}$ | $0.5000$ |
| `("cat", "likes")` | 1 | 2 | $\frac{1}{2}$ | $0.5000$ |

**Chứng minh $\sum_{w \in V} P(w \mid h) = 1$:**

Với ngữ cảnh $h = \text{"the"}$ (và tổng quát với mọi ngữ cảnh $h$ có $\text{Count}(h) > 0$ khi xét đầy đủ ký hiệu kết thúc câu `</s>`), mỗi lần xuất hiện của từ `"the"` đều kéo theo đúng một từ $w \in V$ đứng ngay sau nó, nên tổng số lần xuất hiện của tất cả các cặp `("the", w)` đúng bằng số lần xuất hiện của từ `"the"`:

$$\sum_{w \in V} P(w \mid \text{"the"}) = \frac{\sum_{w \in V} \text{Count}(\text{"the"}, w)}{\text{Count}(\text{"the"})} = \frac{\text{Count}(\text{"the"})}{\text{Count}(\text{"the"})} = 1$$

Kiểm chứng trực tiếp trên các giá trị vừa tính:
- Với $h = \text{"the"}$: $P(\text{cat} \mid \text{the}) + P(\text{dog} \mid \text{the}) = \frac{2}{3} + \frac{1}{3} = 1$.
- Với $h = \text{"cat"}$: $P(\text{eats} \mid \text{cat}) + P(\text{likes} \mid \text{cat}) = \frac{1}{2} + \frac{1}{2} = 1$.

Tổng quát với mọi lịch sử $h$ xuất hiện trong tập huấn luyện:

$$\sum_{w \in V} P(w \mid h) = \frac{\sum_{w \in V} \text{Count}(h, w)}{\text{Count}(h)} = 1$$

---

### Bài 3: Sentence probability (`1/24`)

Áp dụng quy tắc chuỗi Bigram cho câu `"the cat eats fish"` (PDF trang 1):

$$P(\text{the cat eats fish}) = P(\text{the}) \cdot P(\text{cat} \mid \text{the}) \cdot P(\text{eats} \mid \text{cat}) \cdot P(\text{fish} \mid \text{eats})$$

Thay các xác suất thành phần:

$$P(\text{the cat eats fish}) = \frac{1}{4} \cdot \frac{2}{3} \cdot \frac{1}{2} \cdot \frac{1}{2} = \frac{2}{48} = \frac{1}{24} \approx 0.0417$$

**Nhận xét ảnh hưởng của độ dài câu:**
- Nếu thêm từ vào câu thì xác suất câu **giảm đi**.
- Nguyên nhân: Mỗi xác suất điều kiện $P(w_t \mid w_{t-1})$ đều nằm trong đoạn $[0, 1]$ (và đa phần nhỏ hơn hẳn $1$). Khi câu dài hơn, ta phải nhân thêm các thừa số $\le 1$, làm cho tích xác suất giảm đơn điệu theo độ dài câu.

---

### Bài 4: Nhận xét so sánh xác suất dự đoán

Trong PDF trang 1 ghi nhận ngắn gọn: *"Dự đoán có xác suất bằng nhau."* Phân tích chi tiết dựa trên tần suất (`count`) ở Bài 2:

- **Trường hợp xác suất bằng nhau (ngữ cảnh `h = "cat"`):** Trong tập dữ liệu, $\text{Count}(\text{"cat"}) = 2$, trong đó $\text{Count}(\text{"cat"}, \text{"eats"}) = 1$ và $\text{Count}(\text{"cat"}, \text{"likes"}) = 1$. Do hai cặp có số lần đồng xuất hiện bằng nhau nên:
  $$P(\text{eats} \mid \text{cat}) = \frac{1}{2} = P(\text{likes} \mid \text{cat})$$
  Khi dự đoán từ tiếp theo sau `"cat"`, mô hình Bigram MLE không có đủ bằng chứng thống kê để ưu tiên `"eats"` hay `"likes"` — hai ứng viên hòa nhau ở vị trí cao nhất (tie).
- **Trường hợp xác suất khác nhau (ngữ cảnh `h = "the"`):** Do $\text{Count}(\text{"the"}, \text{"cat"}) = 2$ lớn gấp đôi $\text{Count}(\text{"the"}, \text{"dog"}) = 1$ trên tổng $\text{Count}(\text{"the"}) = 3$, ta có:
  $$P(\text{cat} \mid \text{the}) = \frac{2}{3} > P(\text{dog} \mid \text{the}) = \frac{1}{3}$$
  Lúc này mô hình dự đoán rõ ràng từ `"cat"` có khả năng xuất hiện cao gấp đôi `"dog"`.
- **Kết luận:** Trong mô hình N-gram MLE, thứ hạng dự đoán hoàn toàn do tần suất đếm (`count`) trên corpus huấn luyện quyết định. Khi corpus nhỏ, nhiều n-gram có cùng count nhỏ (thường bằng $1$) nên rất dễ xảy ra hiện tượng nhiều từ có xác suất bằng nhau.

---

## Mục 9 — Xác suất câu `I study AI`

> **Hiệu đính công thức so với bản PDF:** Trong PDF trang 1 viết nhầm thừa số đầu là `P(study | AI) * P(AI | study)`. Công thức đúng theo quy tắc chuỗi Bigram (có đầy đủ token bắt đầu `<s>` và kết thúc `</s>`) là:

$$P(\text{<s> I study AI </s>}) = P(\text{I} \mid \text{<s>}) \cdot P(\text{study} \mid \text{I}) \cdot P(\text{AI} \mid \text{study}) \cdot P(\text{</s>} \mid \text{AI})$$

**Thay số theo dữ liệu ghi nhận ở PDF (trang 1):**
- Trong tập huấn luyện, cặp từ `("study", "AI")` chưa từng xuất hiện:
  $$\text{Count}(\text{study}, \text{AI}) = 0 \implies P_{\text{MLE}}(\text{AI} \mid \text{study}) = \frac{\text{Count}(\text{study}, \text{AI})}{\text{Count}(\text{study})} = 0$$
- Thay $P_{\text{MLE}}(\text{AI} \mid \text{study}) = 0$ vào chuỗi Bigram đầy đủ (bản PDF không ghi lại số đếm riêng lẻ của 3 cặp `(<s>, I)`, `(I, study)`, `(AI, </s>)`, nhưng mọi xác suất đều nằm trong $[0, 1]$ nên tích luôn bị triệt tiêu):

$$P_{\text{MLE}}(\text{<s> I study AI </s>}) = P(\text{I} \mid \text{<s>}) \cdot P(\text{study} \mid \text{I}) \cdot 0 \cdot P(\text{</s>} \mid \text{AI}) = 0$$

**Kết luận (suy luận trước khi smoothing):**
- Chỉ cần **một** bigram duy nhất trong câu chưa xuất hiện trong tập huấn luyện (`Count(study, AI) = 0`), toàn bộ tích xác suất của cả câu theo MLE lập tức sụp đổ về $0$ (dẫn tới $\log P = -\infty$ và $\text{Perplexity} = \infty$).
- Tuy nhiên, **không quan sát thấy trong tập huấn luyện hoàn toàn khác với xác suất thực sự bằng $0$**: cụm `"I study AI"` hoàn toàn hợp ngữ pháp và có nghĩa, chỉ là chưa xuất hiện trong corpus huấn luyện hữu hạn. Đây là lý do bắt buộc phải áp dụng các kỹ thuật **Smoothing** (như Laplace / Add-$k$).

---

## Mục 11 — Laplace Smoothing (`k = 1`)

Công thức Laplace Smoothing (Add-1) cho mô hình Bigram:

$$P_{\text{Laplace}}(w_i \mid w_{i-1}) = \frac{\text{Count}(w_{i-1}, w_i) + 1}{\text{Count}(w_{i-1}) + |V|}$$

Áp dụng với dữ liệu từ PDF (trang 2): $\text{Count}(\text{cat}) = 10$ và $|V| = 5$.

1. **Trường hợp bigram chưa từng xuất hiện** — $\text{Count}(\text{cat}, \text{eats}) = 0$:

$$P_{\text{Laplace}}(\text{eats} \mid \text{cat}) = \frac{0 + 1}{10 + 5} = \frac{1}{15} \approx 0.0667$$

*(So với $P_{\text{MLE}} = \frac{0}{10} = 0$, xác suất đã tăng từ $0$ lên $\frac{1}{15} > 0$, loại bỏ lỗi zero-probability.)*

2. **Trường hợp bigram đã quan sát được** — $\text{Count}(\text{cat}, \text{eats}) = 3$:

$$P_{\text{Laplace}}(\text{eats} \mid \text{cat}) = \frac{3 + 1}{10 + 5} = \frac{4}{15} \approx 0.2667$$

*(So với $P_{\text{MLE}} = \frac{3}{10} = 0.3000$, xác suất giảm nhẹ từ $0.3000$ xuống $0.2667$.)*

**Tác dụng của Laplace Smoothing:**
- Laplace smoothing **lấy đi một phần khối lượng xác suất (probability mass) của các bigram đã quan sát được** (như trường hợp `count = 3` giảm từ $0.3000$ xuống $0.2667$) để **phân bổ lại cho các bigram chưa từng xuất hiện** (tăng từ $0$ lên $0.0667$).
- Nhờ cộng $+1$ ở tử số và $+|V|$ ở mẫu số, mọi bigram đều có xác suất dương trong khi tổng xác suất điều kiện $\sum_{w \in V} P_{\text{Laplace}}(w \mid h)$ vẫn đảm bảo bằng đúng $1$.

---

## Mục 15 — Log Probability

Với chuỗi $S = (w_1, w_2, \dots, w_N)$, thay vì tính trực tiếp tích xác suất $P(S) = \prod_{t=1}^{N} P(w_t \mid \text{context}_t)$, ta tính log-probability:

$$\log P(S) = \sum_{t=1}^{N} \log P(w_t \mid \text{context}_t)$$

**Vì sao cần dùng Log Probability cho câu dài:**
- **Tránh lỗi tràn dưới số học (numerical underflow):** Mỗi xác suất $P(w_t \mid \text{context}_t)$ nằm trong $(0, 1]$ và thường rất nhỏ khi từ vựng lớn. Nếu nhân liên tiếp hàng chục, hàng trăm hoặc hàng trăm nghìn xác suất cực nhỏ, kết quả nhanh chóng giảm xuống dưới ngưỡng biểu diễn dấu phẩy động (ví dụ `float64` $\approx 10^{-308}$) và bị làm tròn về `0.0`.
- **Chuyển phép nhân số cực nhỏ thành phép cộng các số âm:** Trong không gian logarit, các giá trị $\log P(w_t \mid \text{context}_t) \le 0$ được cộng lại với nhau nên ổn định về mặt số học, đồng thời vẫn bảo toàn hoàn toàn thứ tự so sánh vì hàm $\log(\cdot)$ đồng biến nghiêm ngặt trên $(0, +\infty)$.

---

## Mục 18 — Perplexity

Công thức Perplexity cho chuỗi $W = (w_1, w_2, \dots, w_N)$ độ dài $N$:

$$PP(W) = \sqrt[N]{\frac{1}{P(W)}} = P(W)^{-1/N} = \exp\left(-\frac{1}{N} \ln P(W)\right)$$

Với chuỗi độ dài $N = 3$ từ dữ liệu PDF (trang 2):

### 1. Trường hợp ban đầu: $P(W) = 0.0625$

- Xác suất chuỗi:
  $$P(W) = P(w_1) \cdot P(w_2 \mid w_1) \cdot P(w_3 \mid w_2) = 0.0625$$
- **Bước 1 (lấy nghịch đảo):**
  $$\frac{1}{P(W)} = \frac{1}{0.0625} = 16$$
- **Bước 2 (khai căn bậc $N = 3$):**
  $$PP(W) = \sqrt[3]{16} = 16^{1/3} \approx 2.519842 \approx \mathbf{2.5198}$$
- **Kiểm chứng bằng dạng logarit tự nhiên:**
  $$\ln P(W) = \ln(0.0625) \approx -2.772589 \implies -\frac{1}{3}\ln P(W) \approx 0.924196 \implies PP(W) = e^{0.924196} \approx \mathbf{2.5198}$$

### 2. Trường hợp giảm xác suất 1 từ ($P(w_2 \mid w_1) = 0.1 \implies P(W') = 0.025$)

- Xác suất chuỗi mới:
  $$P(W') = 0.025$$
  *(giảm $2.5$ lần, hay giảm $60\%$, so với $P(W) = 0.0625$)*
- **Bước 1 (lấy nghịch đảo):**
  $$\frac{1}{P(W')} = \frac{1}{0.025} = 40$$
- **Bước 2 (khai căn bậc $N = 3$):**
  $$PP(W') = \sqrt[3]{40} = 40^{1/3} \approx 3.419952 \approx \mathbf{3.4200}$$
- **Kiểm chứng bằng dạng logarit tự nhiên:**
  $$\ln P(W') = \ln(0.025) \approx -3.688879 \implies -\frac{1}{3}\ln P(W') \approx 1.229626 \implies PP(W') = e^{1.229626} \approx \mathbf{3.4200}$$

### 3. So sánh & Kết luận

| Trường hợp | $P(W)$ | $1 / P(W)$ | $-\frac{1}{3}\ln P(W)$ | $PP(W) = \sqrt[3]{1/P(W)}$ |
| --- | :---: | :---: | :---: | :---: |
| Chuỗi $W$ (ban đầu) | $0.0625$ | $16$ | $0.924196$ | **$2.5198$** |
| Chuỗi $W'$ ($P(w_2 \mid w_1) = 0.1$) | $0.0250$ | $40$ | $1.229626$ | **$3.4200$** |

- Khi chỉ một xác suất điều kiện $P(w_2 \mid w_1)$ giảm xuống $0.1$ làm xác suất toàn câu giảm $2.5$ lần (từ $0.0625$ xuống $0.025$), Perplexity lập tức **tăng thêm $+0.9001$** (từ **$2.5198$** lên **$3.4200$**, tức tăng **$35.72\%$**, tương ứng hệ số nhân $\sqrt[3]{2.5} \approx 1.3572$).
- **Ý nghĩa:** Do xác suất chuỗi là một **tích liên tiếp** (chain product) và Perplexity là **hàm nghịch đảo** theo $P(W)$, nên bất kỳ vị trí nào mà mô hình gán xác suất rất nhỏ sẽ kéo mạnh tích $P(W)$ đi xuống và đẩy Perplexity tăng cao — phản ánh mô hình đang "bất ngờ" (kém tự tin) hơn trước dữ liệu quan sát.
