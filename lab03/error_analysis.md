# LAB 03 — Evaluation & Error Analysis (Dữ liệu thật từ `stanfordnlp/imdb`)

## 1. Bảng Word Similarity thật (12 cặp từ trong từ vựng IMDb)

Mô hình chính: `Co-occurrence (window=5, |V|=2000, pure NumPy)`, `Word2Vec CBOW (sg=0, d=100, w=5, epochs=10, |V|=6884)`, `Word2Vec Skip-gram (sg=1, d=100, w=5, epochs=10, |V|=6884)`.

| Word Pair | Nhóm quan hệ | Freq(`w1`) | Freq(`w2`) | Co-occurrence (`w=5`) | Word2Vec CBOW (`sg=0`) | Word2Vec Skip-gram (`sg=1`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `film - movie` | Synonym | 3,343 | 3,382 | 0.8060 | 0.9151 | 0.8059 |
| `good - great` | Synonym | 1,206 | 682 | 0.8985 | 0.7557 | 0.5132 |
| `bad - terrible` | Synonym | 742 | 121 | 0.8373 | 0.7185 | 0.6842 |
| `actor - actress` | Synonym/Role | 188 | 88 | 0.7098 | 0.9077 | 0.7725 |
| `boring - awful` | Synonym | 145 | 154 | 0.7363 | 0.8289 | 0.5524 |
| `funny - comedy` | Topical | 341 | 272 | 0.7565 | 0.4743 | 0.4590 |
| `director - film` | Topical | 359 | 3,343 | 0.8615 | 0.3642 | 0.3845 |
| `horror - scary` | Topical | 284 | 80 | 0.6957 | 0.3998 | 0.4484 |
| `good - bad` | **Antonym** | 1,206 | 742 | **0.9151** | **0.7508** | **0.5912** |
| `great - terrible` | **Antonym** | 682 | 121 | **0.7511** | **0.7197** | **0.4520** |
| `film - car` | Unrelated | 3,343 | 95 | 0.4866 | -0.0408 | 0.2267 |
| `movie - table` | Unrelated | 3,382 | 21 | 0.3129 | 0.0119 | 0.2943 |

**Trung bình Cosine (Skip-gram `d=100, w=5`) theo nhóm**:
- `Synonym/Role`: `0.7725`
- `Synonym`: `0.6389`
- `Antonym`: `0.5216` *(cao hơn cả nhóm Topical `0.4306`!)*
- `Topical`: `0.4306`
- `Unrelated`: `0.2605`

---

## 2. Kết quả Word Analogy thật (6 phép toán trên Skip-gram `d=100, w=5`)

| Phép toán Analogy | Kỳ vọng | Top-1 Dự đoán | Top-1 Score | Hit@1 | Hit@5 | Top-3 ứng viên |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `actor - man + woman` | `actress` | `actress` | 0.6926 | 1 | 1 | `actress (0.693)`, `task (0.569)`, `singer (0.565)` |
| `good - bad + worse` | `better` | `better` | 0.6243 | 1 | 1 | `better (0.624)`, `more (0.600)`, `greater (0.556)` |
| `bad - good + better` | `worse` | `worse` | 0.6770 | 1 | 1 | `worse (0.677)`, `harder (0.577)`, `dubbed (0.544)` |
| `he - his + her` | `she` | `she` | 0.7639 | 1 | 1 | `she (0.764)`, `herself (0.605)`, `somebody (0.529)` |
| `man - boy + girl` | `woman` | `woman` | 0.5018 | 1 | 1 | `woman (0.502)`, `vampire (0.491)`, `virgin (0.479)` |
| `king - man + woman` | `queen` | **`stephen`** | 0.5703 | **0** | **0** | `stephen (0.570)`, `shirley (0.548)`, `lion (0.548)` |

- **Tổng hợp**: `Hit@1 = 83.33% (5/6)`, `Hit@5 = 83.33% (5/6)`.

---

## 3. Kết quả Application — Semantic Search vs Exact Keyword Search (300 Unseen IMDb Reviews)

### Bảng so sánh định lượng

| Truy vấn (`Query`) | Exact-All Docs | Exact-Any Docs | Semantic Top-3 Mean Cosine | Keyword Top-3 Mean Cosine | Semantic Top-10 có 0 từ khớp trực tiếp |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `scary horror monster killer` | 0 | 37 | 0.8039 | 0.7650 | 4 |
| `funny romantic comedy humor` | 0 | 86 | 0.7930 | 0.7038 | 1 |
| `terrible acting boring plot waste` | 0 | 124 | 0.8371 | 0.7793 | 0 |
| `beautiful music song soundtrack` | 1 | 54 | 0.7529 | 0.6991 | 2 |

### Ví dụ Top-3 Semantic Search thật

1. **Query: `scary horror monster killer`** (`Exact-All=0`, `Exact-Any=37`)
   - **Top-1** `[Doc #232 | NEG | cos=0.8114 | exact=['killer', 'monster']]`: *"OMG, another bad film by Larry Buchanan. That guy did not learn to stop, did he? First, he gives us zero budget sci-fi movies and lies about famous dead people, and now he is..."*
   - **Top-2** `[Doc #265 | NEG | cos=0.8008 | exact=[]]`: *"Hulk Hogan stars as a champion wrestler (A real acting stretch...) named Rip, who is forced to defend his honor, his title and his girlfriend from a greedy corporation..."* *(Ví dụ nhiễu/false positive do trung bình hóa embedding trong không gian dị hướng!)*
   - **Top-3** `[Doc #169 | POS | cos=0.7994 | exact=['horror', 'killer', 'scary']]`: *"Despite all it's trappings of style and cinematic invention, this is basically another serial killer thriller, following the same sort of plotline favoured by such old favouri..."*

2. **Query: `funny romantic comedy humor`** (`Exact-All=0`, `Exact-Any=86`)
   - **Top-1** `[Doc #113 | POS | cos=0.8216 | exact=['comedy', 'funny']]`: *"This movie is an amazing comedy.. the script is too funny.. if u watch it more than once you will enjoy it more. Though the comedy at times is silly but it really makes u laug..."*
   - **Top-2** `[Doc #222 | NEG | cos=0.7846 | exact=['comedy']]`: *"This is really bad, the characters were bland, the story was boring, and there is no sex scene. Furthermore, it lacks drama, the conflict is minimal causing it to be extremely..."* *(Ví dụ review tiêu cực vẫn lọt top do từ `comedy` xuất hiện trong câu chê)*
   - **Top-3** `[Doc #007 | POS | cos=0.7727 | exact=['comedy']]`: *"It's exactly what I expected from it. Relaxing, humorous and entertaining. The acting couple was awesome, as well as the scene selection. I personally recommend this..."* *(Bắt được `humorous` gần nghĩa với `humor` dù không khớp chuỗi chính xác!)*

3. **Query: `terrible acting boring plot waste`** (`Exact-All=0`, `Exact-Any=124`)
   - **Top-1** `[Doc #105 | NEG | cos=0.8446 | exact=['acting', 'boring', 'plot', 'waste']]`: *"As you can tell from the other comments, this movie is just about the WORST film ever made. Let me see how many different words I can use to describe it: Boring, Unbearable..."*
   - **Top-2** `[Doc #289 | NEG | cos=0.8416 | exact=['acting', 'plot', 'terrible']]`: *"Stay away from this movie! It is terrible in every way. Bad acting, a thin recycled plot and the worst ending in film history..."*
   - **Top-3** `[Doc #131 | NEG | cos=0.8252 | exact=['waste']]`: *"Could someone please explain to me the reason for making this movie? Sad is about all I can say; this movie took absolutely no direction and wound up with me shaking my head..."*

4. **Query: `beautiful music song soundtrack`** (`Exact-All=1`, `Exact-Any=54`)
   - **Top-1** `[Doc #083 | POS | cos=0.7590 | exact=['music']]`: *"This is, without a doubt, one of my favorite Columbo episodes ever. The acting is very well done, the music is very catchy, the script is ingenious, and the direction is fabul..."*
   - **Top-2** `[Doc #119 | POS | cos=0.7506 | exact=['music']]`: *"Edith Nesbitt's best book has been adapted into a truly magnificent film, I love it. The film itself has gorgeous cinematography, and fine realisation of the subject matter..."*
   - **Top-3** `[Doc #034 | POS | cos=0.7490 | exact=['music']]`: *"Although I am not a Michael Jackson fan, I like some of his early songs and some from Jackson 5 too. 'Thriller' is one of his great songs and it comes from the best-selling al..."*

---

## 4. Các cặp Similarity HỢP LÝ kèm trích dẫn ngữ cảnh thật từ IMDb (>= 3 cặp)

1. **`film - movie`** (`Cooc_w5 = 0.8060`, `CBOW = 0.9151`, `Skip-gram = 0.8059`, `Freq = 3,343 / 3,382`)
   - Hai từ đồng nghĩa thay thế trực tiếp cho nhau trong mọi vị trí ngữ pháp của review điện ảnh.
   - Trích dẫn nguyên văn từ corpus:
     - `[IMDb train#17004, label=1]`: *"This took away from the **film** as did the fairly lame musical score, which really irked me throughout the entire **movie**."*
     - `[IMDb train#24276, label=1]`: *"I was lucky enough to catch this **movie** while volunteering at the Maryland **Film** Festival."*

2. **`actor - actress`** (`Cooc_w5 = 0.7098`, `CBOW = 0.9077`, `Skip-gram = 0.7725`, `Freq = 188 / 88`)
   - Cùng vai trò cú pháp/ngữ nghĩa (diễn viên), thường xuất hiện trong cùng cấu trúc khen/chê diễn xuất; cũng kéo theo thành công ở analogy `actor - man + woman -> actress (0.6926)`.
   - Trích dẫn nguyên văn từ corpus:
     - `[IMDb train#18383, label=1]`: *"And I must add that the only really decent **actor/actress** in the film is Kasey Rousch, though I may be biased, as I attended school with her."*
     - `[IMDb train#457, label=0]`: *"Ingrid Pitt plays an **actress** and Jon Pertwee plays an **actor** who accidentally buys a vampire cape that turns him into a real vampire."*

3. **`bad - terrible`** (`Cooc_w5 = 0.8373`, `CBOW = 0.7185`, `Skip-gram = 0.6842`, `Freq = 742 / 121`)
   - Cặp tính từ đánh giá tiêu cực đồng hướng, chia sẻ ngữ cảnh `acting`, `dialog`, `plot`, `movie`.
   - Trích dẫn nguyên văn từ corpus:
     - `[IMDb train#23236, label=1]`: *"The **bad** guys are **terrible**, but the lead bad guy has a kind of enjoyable cheesiness because Alex Karsis plays it so over the top..."*
     - `[IMDb train#533, label=0]`: *"Next: **BAD** DIALOG: The Scarecrow was full of horrid one-liners that would make you laugh, only because it was so **terrible**."*

4. **`story - plot`** (Top-1 neighbor của `story` trong Co-occurrence `0.888`, CBOW `0.817`, và Top-2 trong Skip-gram `0.644`)
   - Đồng nghĩa chặt chẽ về nội dung cốt truyện trong đánh giá phim.
   - Trích dẫn nguyên văn từ corpus:
     - `[IMDb train#15222, label=1]`: *"The **story** is light (this is no Gone With the Wind) but sometimes, one needs this kind of **plot**."*
     - `[IMDb train#218, label=0]`: *"The **plot** of the episode itself was more a \"generic\" Trek **story** with the themes of \"exploration\" and \"first step towards space\" merely subplot and subtext."*

---

## 5. Các cặp Similarity / Analogy BẤT THƯỜNG / LỖI THẬT kèm trích dẫn ngữ cảnh từ IMDb (>= 3 trường hợp)

1. **Lỗi trái nghĩa có cosine rất cao (Antonym Problem): `good - bad`** (`Cooc_w5 = 0.9151`, `CBOW = 0.7508`, `Skip-gram = 0.5912`) — và tương tự **`great - terrible`** (`Cooc_w5 = 0.7511`, `CBOW = 0.7197`, `Skip-gram = 0.4520`)
   - Trong cả 3 mô hình, cặp trái nghĩa `good - bad` có cosine rất cao (ở Skip-gram `0.5912` còn **cao hơn** cặp đồng nghĩa `good - great = 0.5132`; ở Co-occurrence `0.9151` là hàng xóm gần thứ 2 của `good`!).
   - Nguyên nhân phân bố (Distributional Hypothesis blind spot): cả `good` lẫn `bad` đều đứng trong cùng khung cú pháp (`"good/bad movie"`, `"good/bad acting"`, `"not good/bad"`) và thậm chí đứng cạnh nhau trong câu so sánh tương phản.
   - Trích dẫn nguyên văn từ corpus:
     - `[IMDb train#6719, label=0]`: *"A lesson there in when **bad** films turn **good** by lightening up."*
     - `[IMDb train#1053, label=0]`: *"It's sort of a **bad** mix between \"Fresh\" and \"Animal House\", except that both of those movies were **good**."*
     - `[IMDb train#24502, label=1]`: *"Danny Glover plays George Knox who manages the **terrible** baseball team 'The Angels' and is **great** throughout the film."*

2. **Lỗi Domain Shift & Đa nghĩa (Polysemy) phá vỡ Analogy: `king - man + woman -> stephen (0.5703), shirley (0.548), lion (0.548)` (kỳ vọng `queen`, Hit@1 = 0, Hit@5 = 0)**
   - Dù `king` (freq=94) và `queen` (freq=37) đều có mặt trong từ vựng IMDb, phép toán hoàng gia thất bại hoàn toàn và trả về **`stephen`** và **`lion`**.
   - Nguyên nhân từ dữ liệu miền điện ảnh: trong review IMDb, `king` phần lớn xuất hiện trong tên riêng **Stephen King** hoặc tên phim **The Lion King**, còn `queen` hay xuất hiện trong cụm `drag queen` / `sex queen` thay vì bối cảnh hoàng gia.
   - Trích dẫn nguyên văn từ corpus:
     - `[IMDb train#18478, label=1]`: *"On the whole an above average **Stephen King** effort - 7/10."*
     - `[IMDb train#811, label=0]`: *"Oh ,and the people who are saying that Kubrick had every right to destroy the **King** story cause **King** is...not a good writer..."*
     - `[IMDb train#9896, label=0]`: *"From a cinematographer's standpoint, this movie's a drag **queen**!"*
     - `[IMDb train#10731, label=0]`: *"...it looks like fans of Alanis Morrisette or teen sex **queen**, Nicole Eggert, are the only ones who'd want to watch this."*

3. **Nhiễu từ hiếm / ngữ cảnh miền review: `film -> tripe (0.682)` (Skip-gram Top-2 neighbor của `film`) & `good -> seagal (0.582)` (Skip-gram Top-5 neighbor của `good`)**
   - `tripe` (rác rưởi/phim dở) xuất hiện hiếm nhưng chỉ đứng ngay vị trí danh từ thay thế cho `movie/film` trong các câu chê, nên Skip-gram kéo `tripe` đứng ngay sau `movie` về độ gần với `film`. Tương tự, tên riêng `seagal` (Steven Seagal) hay xuất hiện gần cụm `"good action/bad Seagal movie"`.
   - Trích dẫn nguyên văn từ corpus:
     - `[IMDb train#6595, label=0]`: *"As I see it, there are only two kinds of people who would be into this **movie**: a) People who can sit through 90 minutes of **tripe** simply because the lead is attractive."*
     - `[IMDb train#1608, label=0]`: *"After watching many of the \"Next Action Star\" reality TV eps TiVo taped this gawd-awful **tripe** for me."*

4. **Nhiễu nền / cặp không liên quan vẫn có cosine dương đáng kể: `movie - table` (`Cooc_w5 = 0.3129`, `Skip-gram = 0.2943`, `Freq(table) = 21`) & `film - car` (`Cooc_w5 = 0.4866`, `Skip-gram = 0.2267`, `Freq(car) = 95`)**
   - Trong Co-occurrence thuần chưa dùng PPMI, các từ tần suất cực cao (`movie`, `film`) đồng xuất hiện ngẫu nhiên trong cửa sổ `w=5` với hầu hết các danh từ cảnh quay (`car`, `table`), đẩy cosine lên tới `0.31–0.49`. Trong Skip-gram, hiện tượng dị hướng không gian vector (anisotropy) khiến các cặp không liên quan vẫn mang cosine dương `~0.23–0.29` (trong khi CBOW cho gần `0`: `-0.0408` và `0.0119`).
   - Trích dẫn nguyên văn từ corpus:
     - `[IMDb train#14103, label=1]`: *"From the music to the scenes at the opera to the kitchen **table** arguments- this is a very entertaining **movie**."*

---

## Tự phân tích lỗi của sinh viên
### A. Giải thích các trường hợp Similarity / Analogy HỢP LÝ
1. **`film` – `movie` (`Cooc_w5 = 0.8060`, `CBOW = 0.9151`, `Skip-gram = 0.8059`, `Freq = 3,343 / 3,382`):**
   - Đây là hai danh từ trung tâm có tần suất cao nhất và gần như cân bằng tuyệt đối trong mẫu 2,000 review IMDb. Trong văn phong phê bình điện ảnh, người viết liên tục dùng xen kẽ `film` và `movie` ngay trong cùng một câu hoặc đoạn để tránh lặp từ (như trích dẫn `[IMDb train#17004]`: *"took away from the **film** ... throughout the entire **movie**"* và `[IMDb train#24276]`: *"catch this **movie** ... Maryland **Film** Festival"*).
   - Vì cả hai từ cùng đứng sau các mạo từ/tính từ đánh giá (`the`, `this`, `great`, `bad`, `boring`) và cùng làm tân ngữ của các động từ (`watch`, `see`, `enjoy`), phân bố ngữ cảnh đồng xuất hiện của chúng gần như trùng khít. Đặc biệt, CBOW đạt mức cao nhất (`0.9151`) vì cơ chế trung bình hóa ngữ cảnh xung quanh làm mượt các biến động nhỏ và kéo sát hai từ tần suất cao có cùng khe cú pháp.

2. **`actor` – `actress` (`Cooc_w5 = 0.7098`, `CBOW = 0.9077`, `Skip-gram = 0.7725`, `Freq = 188 / 88`) và Analogy `actor - man + woman -> actress (0.6926, Hit@1 = 1)`:**
   - Dù tần suất thấp hơn nhiều so với `film/movie` (`188` và `88` lần), hai từ này xuất hiện dày đặc trong các cấu trúc mô tả diễn viên và chất lượng diễn xuất của review phim, thậm chí xuất hiện song song hoặc thay thế trực tiếp cho nhau (trích dẫn `[IMDb train#18383]`: *"only really decent **actor/actress** in the film"* và `[IMDb train#457]`: *"plays an **actress** and Jon Pertwee plays an **actor**"*).
   - Nhờ xuất hiện trong cùng bối cảnh nghề nghiệp nhưng đồng xuất hiện có hệ thống với hai nhóm đại từ/từ chỉ giới tính tương ứng (`man/he/his` so với `woman/she/her`), khoảng cách hình học giữa $\vec{v}_{\text{actor}}$ và $\vec{v}_{\text{actress}}$ song song với hướng dịch chuyển $\vec{v}_{\text{man}} \to \vec{v}_{\text{woman}}$, giúp phép toán tuyến tính `actor - man + woman` truy hồi chính xác `actress` ở vị trí Top-1 (`0.6926`, bỏ xa ứng viên Top-2 `task` ở `0.569`).

3. **`bad` – `terrible` (`Cooc_w5 = 0.8373`, `CBOW = 0.7185`, `Skip-gram = 0.6842`, `Freq = 742 / 121`) và các phép Analogy so sánh hơn (`good - bad + worse -> better = 0.6243`, `bad - good + better -> worse = 0.6770`):**
   - Trong tập dữ liệu cân bằng 50% review tiêu cực, `bad` và `terrible` thường xuyên bổ nghĩa cho cùng nhóm danh từ chuyên biệt của miền điện ảnh (`acting`, `dialog`, `plot`, `script`, `ending`) và không hiếm khi cùng xuất hiện trong một câu nhấn mạnh lời chê (trích dẫn `[IMDb train#23236]`: *"The **bad** guys are **terrible**"* và `[IMDb train#533]`: *"**BAD** DIALOG ... so **terrible**"*).
   - Điểm đáng chú ý là dù `terrible` có tần suất thấp hơn `bad` hơn 6 lần (`121` so với `742`), Skip-gram vẫn giữ độ tương đồng cao (`0.6842`, cao hơn hẳn `good - great = 0.5132`) vì `terrible` tập trung hầu hết lượt xuất hiện vào ngữ cảnh chê bai thuần nhất. Tương tự, tính nhất quán trong cách người review so sánh chất lượng phim tạo ra cấu trúc tuyến tính ổn định cho các cặp cấp so sánh `good/better` và `bad/worse` (đều đạt `Hit@1 = 1`).

4. **`story` – `plot` (Top-1 neighbor của `story` trong Co-occurrence `0.888`, CBOW `0.817`, Top-2 trong Skip-gram `0.644`):**
   - Trong nhận xét phim ảnh, `story` và `plot` hầu như luôn đứng ở cùng vị trí chủ ngữ/tân ngữ đi kèm các tính từ mô tả cốt truyện (`light`, `generic`, `predictable`, `weak`, `interesting`) và thường được thay phiên nhau trong cùng một câu (trích dẫn `[IMDb train#15222]`: *"The **story** is light ... this kind of **plot**"* và `[IMDb train#218]`: *"The **plot** of the episode ... generic Trek **story**"*). Sự chồng lấp ngữ cảnh mạnh này giải thích vì sao cả ba mô hình đều xếp chúng nằm sát nhau.

### B. Giải thích các trường hợp Similarity / Analogy BẤT THƯỜNG / LỖI THẬT
1. **Lỗi cặp trái nghĩa có độ tương đồng rất cao: `good` – `bad` (`Cooc_w5 = 0.9151`, `CBOW = 0.7508`, `Skip-gram = 0.5912` > `good` – `great` `0.5132`; `Freq = 1,206 / 742`) và `great` – `terrible` (`Cooc_w5 = 0.7511`, `CBOW = 0.7197`, `Skip-gram = 0.4520`):**
   - Đây là điểm mù kinh điển của giả thuyết phân bố (Distributional Hypothesis): các mô hình thống kê dựa trên ngữ cảnh cục bộ không tách được cực tính đánh giá khi hai từ trái nghĩa chia sẻ hầu như toàn bộ khung cú pháp xung quanh (`"a good/bad film"`, `"good/bad acting"`, `"not good/bad"`).
   - Ngoài việc thay thế nhau trong cùng khe cú pháp (paradigmatic), trên dữ liệu IMDb hai từ trái nghĩa này còn **trực tiếp đồng xuất hiện** gần nhau trong các câu tương phản (syntagmatic), như `[IMDb train#6719]` (*"when **bad** films turn **good**"*), `[IMDb train#1053]` (*"a **bad** mix ... both of those movies were **good**"*), và `[IMDb train#24502]` (*"**terrible** baseball team ... is **great** throughout the film"*).
   - Do đó, ở ma trận Co-occurrence thuần `w=5` (chưa có chuẩn hóa PPMI), `good - bad` bị đẩy lên tới `0.9151`; ở CBOW là `0.7508`; và ngay cả với Skip-gram (`0.5912`), `good` vẫn gần `bad` hơn `great` (`0.5132`) vì `good` (`1,206`) và `bad` (`742`) là hai tính từ đánh giá phổ biến nhất gắn với cùng tập danh từ phim ảnh, khiến trung bình nhóm `Antonym (0.5216)` vượt qua cả nhóm `Topical (0.4306)`.

2. **Lỗi Domain Shift & Đa nghĩa phá vỡ Analogy: `king - man + woman -> stephen (0.5703), shirley (0.548), lion (0.548)` (kỳ vọng `queen`, `Hit@1 = 0`, `Hit@5 = 0`):**
   - Dù cả `king` (`freq = 94`) và `queen` (`freq = 37`) đều vượt ngưỡng `min_count = 5`, phân bố ngữ cảnh thực tế của chúng trong 2,000 review IMDb hoàn toàn lệch khỏi nghĩa hoàng gia trong sách giáo khoa.
   - Các câu trích dẫn thật cho thấy `king` bị chi phối mạnh bởi tên riêng tác giả **Stephen King** (`[IMDb train#18478]`: *"above average **Stephen King** effort"*; `[IMDb train#811]`: *"the **King** story cause **King** is...not a good writer"*) và tên phim **The Lion King**, trong khi `queen` thường nằm trong cụm `drag queen` hoặc `teen sex queen` (`[IMDb train#9896]`, `[IMDb train#10731]`).
   - Vì Word2Vec là static embedding (mỗi từ chỉ có một vector duy nhất) và corpus mang độ lệch miền điện ảnh (domain bias) rất mạnh, vector $\vec{v}_{\text{king}}$ nằm gần cụm tên tác giả/tên phim thay vì khái niệm quân chủ. Do đó phép toán $\vec{v}_{\text{king}} - \vec{v}_{\text{man}} + \vec{v}_{\text{woman}}$ không tạo ra hướng dịch chuyển hoàng gia tới `queen` mà rơi vào vùng lân cận tên riêng và nhan đề phim (`stephen`, `shirley`, `lion`).

3. **Nhiễu từ hiếm và đặc thù ngôn ngữ phê bình: `film -> tripe (0.682)` (Skip-gram Top-2 neighbor của `film`) và `good -> seagal (0.582)` (Skip-gram Top-5 neighbor của `good`):**
   - Các từ ít xuất hiện nhưng chỉ xuất hiện trong một khuôn mẫu cú pháp rất hẹp dễ tạo ra độ gần hình học bất thường. Như trích dẫn `[IMDb train#6595]` (*"into this **movie** ... 90 minutes of **tripe**"*), `tripe` xuất hiện hiếm nhưng gần như luôn đóng vai danh từ thay thế trực tiếp cho `movie/film` trong các review chê gay gắt. Skip-gram vốn tối ưu từng cặp `(target, context)` nên rất nhạy với những từ hiếm có ngữ cảnh cô đặc, từ đó kéo `tripe` lên ngay sát `film` dù hai từ khác biệt về sắc thái đánh giá. Tương tự, tên riêng diễn viên `seagal` xuất hiện lặp lại trong các câu nhận xét rập khuôn quanh `"good/bad Seagal movie"`, làm vector của nó nằm gần `good`.

4. **Nhiễu nền ở cặp không liên quan (`film - car`, `movie - table`) và tác động dây chuyền sang Semantic Search (`Doc #265`, `Doc #222`):**
   - Cặp hoàn toàn không liên quan như `film - car` (`Freq = 3,343 / 95`) và `movie - table` (`Freq = 3,382 / 21`) vẫn có cosine rất cao ở Co-occurrence `w=5` (`0.4866` và `0.3129`) và dương đáng kể ở Skip-gram (`0.2267` và `0.2943`, trái ngược với CBOW gần `0`: `-0.0408` và `0.0119`). Nguyên nhân là hai từ tần suất quá lớn `film`/`movie` xuất hiện trong hầu hết mọi bài review nên thường xuyên đồng xuất hiện ngẫu nhiên với danh từ mô tả bối cảnh cảnh quay như `table` (`[IMDb train#14103]`: *"kitchen **table** arguments - this is a very entertaining **movie**"*) hoặc `car` trong cửa sổ `w=5` chưa hiệu chỉnh PPMI; đồng thời không gian Skip-gram bị dị hướng (anisotropy) khiến các vector có xu hướng lệch về cùng một vùng nón dương.
   - Chính hiện tượng dị hướng cùng việc trung bình hóa vector toàn bài trong Semantic Search đã gây ra các kết quả nhiễu trên tập 300 review chưa thấy: `[Doc #265 | NEG | cos=0.8008 | exact=[]]` (phim đô vật Hulk Hogan) lọt Top-2 truy vấn `scary horror monster killer`, còn `[Doc #222 | NEG | cos=0.7846 | exact=['comedy']]` (review chê phim nhạt nhẽo) lọt Top-2 truy vấn `funny romantic comedy humor` vì trung bình vector từ không tách được sắc thái phủ định hay ngữ cảnh chê bai.
