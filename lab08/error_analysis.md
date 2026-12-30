# LAB 08 — Error & Confidence Analysis (Dữ liệu thật từ `fine_tuning.ipynb`, RTX 5060 Ti BF16)

Toàn bộ bảng Exp 1–5, Confusion Matrix (`25,000` test), bảng High / Medium / Low Confidence trên đủ 25,000 mẫu IMDb, 4 mẫu đúng nguyên văn, 8 mẫu lỗi IMDb nguyên văn đầy đủ và 5 mẫu lỗi Amazon bên dưới được trích trực tiếp từ checkpoint chạy thật.

## 1. Bảng Kết quả Đầy đủ (`lab08/results.csv` — RTX 5060 Ti, BF16, SEED=42, batch_size=32, 3 epochs)

### 1.1. Exp 1–5 Summary

| Experiment | Mode | Eval Dataset | Train Size | Max Len | Best Ep | Val Macro-F1 | Test Acc | Macro-Prec | Macro-Rec | Macro-F1 | Train Time (s) | Peak Mem (MiB) | Trainable Params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exp1 | `scratch` | IMDb test (25k) | 20,000 | 128 | 3 | 0.826279 | 0.803040 | 0.805260 | 0.803040 | 0.802681 | 221.50 | 3131.27 | 109,483,778 |
| Exp1 | `pretrained` | IMDb test (25k) | 20,000 | 128 | 2 | 0.882188 | 0.878080 | 0.880860 | 0.878080 | 0.877857 | 204.36 | 3131.27 | 109,483,778 |
| Exp2 | `frozen` | IMDb test (25k) | 20,000 | 128 | 3 | 0.739710 | 0.753040 | 0.753787 | 0.753040 | 0.752858 | 60.50 | 845.19 | 1,538 |
| Exp2 | `pretrained` | IMDb test (25k) | 20,000 | 128 | 2 | 0.882188 | 0.878080 | 0.880860 | 0.878080 | 0.877857 | 204.36 | 3131.27 | 109,483,778 |
| Exp3 (10%) | `pretrained` | IMDb test (25k) | 2,000 | 128 | 3 | 0.843924 | 0.847680 | 0.853383 | 0.847680 | 0.847063 | 31.75 | 3131.27 | 109,483,778 |
| Exp3 (10%) | `scratch` | IMDb test (25k) | 2,000 | 128 | 1 | 0.333333 | 0.500000 | 0.250000 | 0.500000 | 0.333333 | 31.39 | 3131.27 | 109,483,778 |
| Exp3 (25%) | `pretrained` | IMDb test (25k) | 5,000 | 128 | 2 | 0.867878 | 0.865520 | 0.867242 | 0.865520 | 0.865362 | 60.58 | 3131.27 | 109,483,778 |
| Exp3 (25%) | `scratch` | IMDb test (25k) | 5,000 | 128 | 3 | 0.664629 | 0.684840 | 0.747008 | 0.684840 | 0.663678 | 61.31 | 3131.27 | 109,483,778 |
| Exp3 (50%) | `pretrained` | IMDb test (25k) | 10,000 | 128 | 2 | 0.869990 | 0.872080 | 0.874624 | 0.872080 | 0.871862 | 109.47 | 3131.27 | 109,483,778 |
| Exp3 (50%) | `scratch` | IMDb test (25k) | 10,000 | 128 | 3 | 0.798690 | 0.788560 | 0.795773 | 0.788560 | 0.787263 | 109.86 | 3131.27 | 109,483,778 |
| Exp3 (100%) | `pretrained` | IMDb test (25k) | 20,000 | 128 | 2 | 0.882188 | 0.878080 | 0.880860 | 0.878080 | 0.877857 | 204.36 | 3131.27 | 109,483,778 |
| Exp3 (100%) | `scratch` | IMDb test (25k) | 20,000 | 128 | 3 | 0.826279 | 0.803040 | 0.805260 | 0.803040 | 0.802681 | 221.50 | 3131.27 | 109,483,778 |
| Exp4 (L=64) | `pretrained` | IMDb test (25k) | 20,000 | 64 | 3 | 0.842599 | 0.832120 | 0.832123 | 0.832120 | 0.832120 | 129.74 | 2332.48 | 109,483,778 |
| Exp4 (L=128) | `pretrained` | IMDb test (25k) | 20,000 | 128 | 2 | 0.885547 | 0.881120 | 0.882153 | 0.881120 | 0.881040 | 208.98 | 3131.27 | 109,483,778 |
| Exp4 (L=256) | `pretrained` | IMDb test (25k) | 20,000 | 256 | 1 | 0.910197 | 0.917160 | 0.917620 | 0.917160 | 0.917137 | 401.19 | 4737.54 | 109,483,778 |
| Exp5 (In-Domain) | `pretrained` | IMDb test (25k) | 20,000 | 128 | 2 | 0.882188 | 0.878080 | 0.880860 | 0.878080 | 0.877857 | — | — | 109,483,778 |
| Exp5 (Domain Shift) | `pretrained` | Amazon test (400k) | 20,000 | 128 | 2 | 0.882188 | 0.895258 | 0.902408 | 0.895258 | 0.894790 | 365.28 (eval) | — | 109,483,778 |

### 1.2. Confusion Matrix & Per-Class Metrics (25,000 IMDb Test)

| True \ Pred | negative | positive | Support | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|---:|
| **negative** | 10,442 | 2,058 | 12,500 | 0.913401 | 0.835360 | 0.872639 |
| **positive** | 990 | 11,510 | 12,500 | 0.848320 | 0.920800 | 0.883075 |

- Tổng đúng: **21,952** (`87.808%`); Tổng sai: **3,048** (`FP = 2,058`, `FN = 990`).

### 1.3. Bảng High / Medium / Low Confidence THẬT (25,000 IMDb Test)

| Group | Count | % of Test | Correct | Errors | Accuracy | Mean Confidence | Mean Conf − Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| **High (`≥ 0.90`)** | 19,637 | 78.55% | 18,469 | 1,168 | **0.940520** (94.05%) | 0.981644 | +0.041124 |
| **Medium (`[0.70, 0.90)`)** | 3,300 | 13.20% | 2,295 | 1,005 | **0.695455** (69.55%) | 0.815190 | +0.119735 |
| **Low (`< 0.70`)** | 2,063 | 8.25% | 1,188 | 875 | **0.575860** (57.59%) | 0.602949 | +0.027088 |
| **Total** | **25,000** | **100.00%** | **21,952** | **3,048** | **0.878080** (87.81%) | — | — |

- Quan sát chính: Nhóm **High (`≥ 0.90`)** vẫn chứa tới **1,168 lỗi** (chiếm `38.32%` tổng số lỗi toàn tập), và ở cả 3 nhóm `Mean Confidence > Accuracy` (mô hình có xu hướng overconfident có hệ thống, rõ nhất ở nhóm Medium với độ lệch `+11.97 pp`).

---

## 2. Toàn văn Mẫu Dự đoán Đúng Thật trên IMDb (4 mẫu, KHÔNG cắt cụt)

### Correct #1 — `IMDb test_idx = 2`
- **True**: `negative` | **Pred**: `negative` | **Confidence**: `0.975390` (`High ≥ 0.90`) | **Token length**: `152` (`truncated_at_128 = True`)
- **Full Text**:
> its a totally average film with a few semi-alright action sequences that make the plot seem a little better and remind the viewer of the classic van dam films. parts of the plot don't make sense and seem to be added in to use up time. the end plot is that of a very basic type that doesn't leave the viewer guessing and any twists are obvious from the beginning. the end scene with the flask backs don't make sense as they are added in and seem to have little relevance to the history of van dam's character. not really worth watching again, bit disappointed in the end production, even though it is apparent it was shot on a low budget certain shots and sections in the film are of poor directed quality

### Correct #2 — `IMDb test_idx = 12500`
- **True**: `positive` | **Pred**: `positive` | **Confidence**: `0.993307` (`High ≥ 0.90`) | **Token length**: `196` (`truncated_at_128 = True`)
- **Full Text**:
> Previous reviewer Claudio Carvalho gave a much better recap of the film's plot details than I could. What I recall mostly is that it was just so beautiful, in every sense - emotionally, visually, editorially - just gorgeous.<br /><br />If you like movies that are wonderful to look at, and also have emotional content to which that beauty is relevant, I think you will be glad to have seen this extraordinary and unusual work of art.<br /><br />On a scale of 1 to 10, I'd give it about an 8.75. The only reason I shy away from 9 is that it is a mood piece. If you are in the mood for a really artistic, very romantic film, then it's a 10. I definitely think it's a must-see, but none of us can be in that mood all the time, so, overall, 8.75.

### Correct #3 — `IMDb test_idx = 80`
- **True**: `negative` | **Pred**: `negative` | **Confidence**: `0.717606` (`Medium [0.70, 0.90)`) | **Token length**: `193` (`truncated_at_128 = True`)
- **Full Text**:
> I caught this on IFC last week and I thought it was typical of the indie short subject film: heavy on style, little on substance and originality. Does it comes as any surprise that a coming out film stars an unusually attractive (and blond to boot) boy with 70s shag hair and too-cool-for-school clothes? Plus, this film wallows in late 1970s chic, which works for some (Sofia Coppola's "The Virgin Suicides" comes to mind) but not for this director.<br /><br />Another reviewer compared this to Harmony Korine's work and I agree. Yet I don't view this as a positive thing (what has HE done lately, anyway?). "Bobbycrush" is really just a waste of time and energy for all involved. If you happen to see it late night on cable, turn the channel and watch something else instead.

### Correct #4 — `IMDb test_idx = 51`
- **True**: `negative` | **Pred**: `negative` | **Confidence**: `0.552540` (`Low < 0.70`) | **Token length**: `75` (`truncated_at_128 = False`)
- **Full Text**:
> An obscure horror show filmed in the Everglades. Two couples stay overnight in a cabin after being made a little uneasy by the unfriendliness of the locals. Who, or what, are the Blood Stalkers? After awhile they find out. Watch for the character of the village idiot who clucks like a chicken, he certainly is weird.

---

## 3. Toàn văn Mẫu Dự đoán Sai Thật trên IMDb (8 mẫu, KHÔNG cắt cụt)

### IMDb Error #1 — `IMDb test_idx = 12194` (High-Confidence FP)
- **True**: `negative` | **Pred**: `positive` | **Confidence**: `0.996462` (`High ≥ 0.90`) | **Token length**: `65` (`truncated_at_128 = False`)
- **Full Text**:
> Well, I must say, I initially found this short to be quite average, but having watched it nearly 5 times since (its constantly shown on IFC), I've developed an enjoyment of the simple plot elements and reality of the situations presented. Sofia Coppola contributes a solid addition to the category.

### IMDb Error #2 — `IMDb test_idx = 12168` (High-Confidence FP + Truncation!)
- **True**: `negative` | **Pred**: `positive` | **Confidence**: `0.996293` (`High ≥ 0.90`) | **Token length**: `158` (`truncated_at_128 = True`)
- **Full Text**:
> This movie is very violent, yet exciting with original dialog and cool characters. It has one of the most moving stories and is very true to life. The movie start off with action star Leo Fong as a down and out cop who is approaching the end of his career, when he stumbles on to a big case that involves corruption, black mail and murder. This is where the killings start. From start finish Fong delivers in this must see action caper. This movie also co-stars Richard Roundtree.<br /><br />I really enjoyed this film as a child but as I got older I realized that this film is pretty cheesy and not very good. I would not recommend this film and the action is very, very bad.

### IMDb Error #3 — `IMDb test_idx = 16774` (High-Confidence FN)
- **True**: `positive` | **Pred**: `negative` | **Confidence**: `0.997242` (`High ≥ 0.90`) | **Token length**: `172` (`truncated_at_128 = True`)
- **Full Text**:
> This was one of the worst Columbo episodes that I have seen, However, I am only in the second season.<br /><br />The typical Columbo activities are both amusing and irritating. His cigar ashes causing him trouble have been seen before, And the bit where he always identifies in some way with the murderer--in this case cooking ,Tho the scene on the TV cooking show distracted from the main theme.<br /><br />Also not explained was why the brother at the beginning of the show was cutting part of the wires of the mixer. The reason was never explained ,nor did it serve any purpose. But the part I disliked the most was the death of the bride to be . This was never explained and it is the main reason why I give this episode such a low grade.

### IMDb Error #4 — `IMDb test_idx = 18992` (High-Confidence FN)
- **True**: `positive` | **Pred**: `negative` | **Confidence**: `0.997155` (`High ≥ 0.90`) | **Token length**: `187` (`truncated_at_128 = True`)
- **Full Text**:
> OK. Who ever invented this film hates humanity and wants to see them all slit their throats. This "film" was absolute and utter filth. What the heck was up with the weird old bags eyes? Seriously, was she on some sort of horrible drug and then she like just thought she could control people? She was running around with her freaking evil eye and it was like what? Do I have a booger hanging out of my nose? What are you staring at? Are you like the sea witch or something? All and all though I thought the graphics were top notch old chap. For that alone I would give it a ten. But just cover your ears when you are watching it. The pure and complete evil that comes from that film will make your ears bleed and your eyelids fall off. Who knows? You might even get a knot in your small intestine. You better watch out fools.

### IMDb Error #5 — `IMDb test_idx = 2846` (Medium-Confidence FP)
- **True**: `negative` | **Pred**: `positive` | **Confidence**: `0.898411` (`Medium [0.70, 0.90)`) | **Token length**: `204` (`truncated_at_128 = True`)
- **Full Text**:
> Documentary content: Amazing man, amazing movement he started, amazing stories- most of them yet to be really told.<br /><br />Celluloid treatment: Nike Ad. Sorry, ain't got nothing else to say about this but that you can say all you want about the dire circumstances in the favelas, but... if you attempt to support that claim with flashy and romanticized images and camera-work of that life, the humbleness necessary to show this life as an outsider filmmaker goes out the window. And with that goes the legitimacy of the narrative. Besides that, the time-space continuum in the film is all off, and I'm not necessarily against that in films as a tool, but here it serves only to confuse the viewer into wondering what was said when; thus leading me to the question: is this a documentary or a docudrama?<br /><br />cococravescinema.blogspot.com

### IMDb Error #6 — `IMDb test_idx = 17116` (Medium-Confidence FN)
- **True**: `positive` | **Pred**: `negative` | **Confidence**: `0.899475` (`Medium [0.70, 0.90)`) | **Token length**: `133` (`truncated_at_128 = True`)
- **Full Text**:
> Chris Noth plays a maniac who wrote a children's book as a young lad, posing as a doctor who menaces a community in order to push his sister's son into the position as his school's genius. The only man that can stop him is a cop who plays by his own rules, and is forced to go undercover with the help of his mute father who communicates via oujii board. Will Rick Springfield find out whats up? Or will somebody sabotage his recording studio! Does the mentally retarded boy who operates the book mobile have clues? Watch to find out! I'm not making this up!

### IMDb Error #7 — `IMDb test_idx = 6260` (Low-Confidence FP)
- **True**: `negative` | **Pred**: `positive` | **Confidence**: `0.699870` (`Low < 0.70`) | **Token length**: `251` (`truncated_at_128 = True`)
- **Full Text**:
> Combine good casting, bad writing, good orchestral scoring, bad dialogue, and good story idea with lots of potential but is never realized then you have Slipstream. <br /><br />Just bought the movie for a buck, it is worth it, but not much more. <br /><br />Good to see Mark Hamill act again. <br /><br />There should be a decent sequel made to remedy the damage from the original. Or at least give it the proper attention it should have received in the first place. <br /><br />Berstein's score gave demanded your attention from the opening credits, however, the long shots of slipstream planes and the even longer revealing of interesting plot points mutes his attention getting score. <br /><br />It is really easy to dog a movie like this, after all it is by the producer of STARWARS and the director of TRON and a tremendous cast but it is what it is. And that ain't much.<br /><br />Favorite Line- "We're going to make it, ha-ha!...(BOOM!)"

### IMDb Error #8 — `IMDb test_idx = 22923` (Low-Confidence FN)
- **True**: `positive` | **Pred**: `negative` | **Confidence**: `0.699870` (`Low < 0.70`) | **Token length**: `216` (`truncated_at_128 = True`)
- **Full Text**:
> Reality before reality TV? Copy of "Fast Times at Ridgemont High"? A precursor to "Say Anything" that's grittier? I can't decide, but the soundtrack *is* the 80's--Blondie, Journey, REO Speedwagon, Devo, Lionel Richie, AND U2--I can't believe this, they would never throw all those genres together in a teen movie of today.<br /><br />I remembered this like a teenager--mainly the sex parts and not a hint of the altruism. Why? I was a horny teenager in the 80's. Watching it again, I just can't describe how much I love that Rose, play by Kimberly Richardson, turns out to be the voice of "Pepper Ann" in the 90's, and she was almost 30 when she was in Last American Virgin, playing alongside 16 year-olds--fantastic! Complete cheese, reality, fantasy, and comedy--with a sincere cherry on top.

---

## 4. Toàn văn 5 Mẫu Lỗi Thật trên Amazon Polarity (`fancyzhx/amazon_polarity` test)

### Amazon Error #1 — `Amazon sample_id = 6`
- **True**: `negative` | **Pred**: `positive` | **Confidence**: `0.929951` (`High ≥ 0.90`) | **Token length**: `104` (`truncated_at_128 = False`)
- **Full Text**:
> Incorrect Disc
> I love the style of this, but after a couple years, the DVD is giving me problems. It doesn't even work anymore and I use my broken PS2 Now. I wouldn't recommend this, I'm just going to upgrade to a recorder now. I wish it would work but I guess i'm giving up on JVC. I really did like this one... before it stopped working. The dvd player gave me problems probably after a year of having it.

### Amazon Error #2 — `Amazon sample_id = 11`
- **True**: `negative` | **Pred**: `positive` | **Confidence**: `0.951863` (`High ≥ 0.90`) | **Token length**: `41` (`truncated_at_128 = False`)
- **Full Text**:
> Not!
> If you want to listen to El Duke , then it is better if you have access to his shower,this is not him, it is a gimmick,very well orchestrated.

### Amazon Error #3 — `Amazon sample_id = 68`
- **True**: `negative` | **Pred**: `positive` | **Confidence**: `0.735262` (`Medium [0.70, 0.90)`) | **Token length**: `163` (`truncated_at_128 = True`)
- **Full Text**:
> Broke the 2nd time I wore it, great until then
> I think this product provided a great fit. I was able to hook on the first row by myself within about 5 mins max. It wasn't quite as difficult to get on as I thought it might be, although it isn't particularly easy either. I tried it on and wore for about 2 hours, and then the 2nd time I wore it had it on for about the same period of time. I took it off and one of the metal boning pieces had popped through and was hanging out at the bottom. This product is far too expensive to have something like that happen. The fit on me was snug, but I am sure I had the correct size. Now I have to figure out how to get this resolved.

### Amazon Error #4 — `Amazon sample_id = 75`
- **True**: `negative` | **Pred**: `positive` | **Confidence**: `0.865679` (`Medium [0.70, 0.90)`) | **Token length**: `99` (`truncated_at_128 = False`)
- **Full Text**:
> nice product
> My wife loves it but we unfortunately perchaced the wrong size. She made a coment about the sizing chart being in dress sizes and she picked the size she is and we received it and the apparel was way too small. We have been meaning to exchange it but its tough to get time being as we have new born twins. That's why she wanted the apparel. She was really excited to receive the part and was disappointed when it didn't fit.

### Amazon Error #5 — `Amazon sample_id = 2`
- **True**: `negative` | **Pred**: `positive` | **Confidence**: `0.550849` (`Low < 0.70`) | **Token length**: `78` (`truncated_at_128 = False`)
- **Full Text**:
> Batteries died within a year ...
> I bought this charger in Jul 2003 and it worked OK for a while. The design is nice and convenient. However, after about a year, the batteries would not hold a charge. Might as well just get alkaline disposables, or look elsewhere for a charger that comes with batteries that have better staying power.

---

## 5. Phân tích Lỗi, Độ tự tin & Trả lời Q1–Q6 (Mục 20, 21 & 28)

### 5.1. Phân tích Bảng High / Medium / Low Confidence (25,000 mẫu IMDb)
- **Tương quan thuận giữa độ tự tin và độ chính xác:** Từ bảng Mục 1.3 và biểu đồ `confidence_analysis.png`, độ chính xác thực nghiệm (Empirical Accuracy) giảm đơn điệu rất rõ khi độ tự tin hạ xuống: nhóm **High (`≥ 0.90`)** đạt **94.05%** (`18,469/19,637`, chiếm `78.55%` tập test), giảm mạnh xuống **69.55%** (`2,295/3,300`, chiếm `13.20%`) ở nhóm **Medium (`[0.70, 0.90)`)** và chỉ còn **57.59%** (`1,188/2,063`, chiếm `8.25%`) ở nhóm **Low (`< 0.70`)** — gần ngưỡng đoán ngẫu nhiên `50%`. Điều này cho thấy xác suất softmax của BERT fine-tuned vẫn cung cấp tín hiệu xếp hạng bất định hữu ích để lọc các mẫu khó (nhóm Medium và Low chiếm `21.45%` dữ liệu nhưng chứa tới `1,880/3,048 = 61.68%` tổng số lỗi).
- **Hiện tượng overconfident có hệ thống (miscalibration):** Trên biểu đồ đối chiếu *Accuracy vs. Mean Confidence* (`confidence_analysis.png`), ở cả ba nhóm thì `Mean Confidence` đều cao hơn `Empirical Accuracy`: nhóm Low lệch `+2.71 pp` (`60.29%` vs `57.59%`), nhóm High lệch `+4.11 pp` (`98.16%` vs `94.05%`), và đặc biệt nhóm Medium có mức lệch hiệu chuẩn lớn nhất là **`+11.97 pp`** (`81.52%` vs `69.55%`). Nguyên nhân phổ biến là tối ưu Cross-Entropy với nhãn cứng (one-hot) khiến mô hình đẩy độ lớn logits lên cao ngay cả trên các mẫu biên gây tranh cãi.
- **Ý nghĩa của `1,168` lỗi ở nhóm High (`≥ 0.90`):** Dù tỷ lệ sai nội nhóm chỉ là `5.95%`, do mật độ dự đoán dồn rất mạnh về sát `1.0` (như thấy trên histogram trái của `confidence_analysis.png`), nhóm High vẫn đóng góp **`1,168/3,048` = `38.32%` tổng số lỗi toàn tập** — lớn hơn từng nhóm Medium (`1,005` lỗi, `32.97%`) và Low (`875` lỗi, `28.71%`). Điều này khẳng định độ tự tin cao không đảm bảo dự đoán đúng; các lỗi "tự tin sai" thường đến từ việc mô hình hoàn toàn không thấy phần đảo chiều bị cắt bỏ sau 128 token, hiểu sai mỉa mai, hoặc vướng nhiễu nhãn gốc. Trong ứng dụng thực tế cần cân nhắc hiệu chuẩn hậu kỳ (như temperature scaling) thay vì tin tuyệt đối vào ngưỡng softmax thô.
- **Liên hệ với Confusion Matrix (`confusion_matrix.png`):** Lỗi phân bố bất đối xứng rõ rệt giữa hai lớp: **False Positive (`2,058`, chiếm `16.46%` lớp `negative`)** gấp hơn `2.08` lần **False Negative (`990`, chiếm `7.92%` lớp `positive`)**, khiến lớp `negative` có Recall thấp hơn (`83.54%` vs `92.08%`) dù Precision cao hơn (`91.34%` vs `84.83%`). Điều này nhất quán với đặc trưng bài phê bình phim tiêu cực trên IMDb: nhiều bài mở đầu bằng tóm tắt cốt truyện hấp dẫn hoặc lời khen nhượng bộ rồi mới chê ở cuối bài — phần rất dễ bị cắt mất tại `max_length = 128`.

### 5.2. Phân loại & Giải thích Nguyên nhân Gốc cho 8 Mẫu Lỗi IMDb Nguyên văn (từ Mục 3)
1. **`IMDb test_idx = 12194` (High-Conf FP, `conf = 0.996462`, `65` tokens, không bị cắt):**
   - **Loại lỗi:** Nhiễu nhãn / ranh giới chấm điểm IMDb (*Label noise / ambiguous ground truth*).
   - **Nguyên nhân:** Toàn văn chỉ có nhượng bộ nhẹ ở mệnh đề đầu (*"initially found this short to be quite average"*), sau đó hoàn toàn mang sắc thái khen ngợi (*"developed an enjoyment of the simple plot elements"*, *"Sofia Coppola contributes a solid addition"*). Không có yếu tố cắt chuỗi; nhãn `negative` nhiều khả năng xuất phát từ điểm sao thấp/khắt khe của người viết dù lời văn tích cực, khiến mô hình dự đoán `positive` với độ tự tin rất cao.
2. **`IMDb test_idx = 12168` (High-Conf FP + Truncation, `conf = 0.996293`, `158` tokens, bị cắt @128):**
   - **Loại lỗi:** Mất thông tin đảo chiều do cắt chuỗi (*Truncation loss*).
   - **Nguyên nhân:** Với `max_length = 128`, 30 token cuối của bài review bị loại bỏ hoàn toàn. Toàn bộ đoạn đầu chứa hàng loạt từ khen mạnh (*"exciting"*, *"original dialog and cool characters"*, *"most moving stories"*, *"must see action caper"*), trong khi đoạn xoay chiều phủ định quyết định nhãn thật (*"as I got older I realized that this film is pretty cheesy and not very good. I would not recommend this film and the action is very, very bad"*) nằm trọn ở cuối bài ngoài cửa sổ đầu vào. Do chỉ quan sát phần khen, mô hình sai với độ tự tin gần tuyệt đối (`0.996293`).
3. **`IMDb test_idx = 16774` (High-Conf FN, `conf = 0.997242`, `172` tokens, bị cắt @128):**
   - **Loại lỗi:** Nhiễu nhãn gốc trên tập dữ liệu (*Label noise / rating mismatch*).
   - **Nguyên nhân:** Xuyên suốt toàn văn — cả trước lẫn sau ngưỡng 128 token — người viết phê bình gay gắt tập phim (*"one of the worst Columbo episodes"*, *"irritating"*, *"distracted"*, *"disliked the most"*) và tự chốt *"why I give this episode such a low grade"*. Nhãn gốc `positive` mâu thuẫn trực tiếp với nội dung văn bản (khả năng cao do lỗi gán nhãn hoặc người đánh giá chấm điểm cho cả series). Dự đoán `negative` (`0.997242`) của mô hình thực chất hợp lý về mặt ngữ nghĩa.
4. **`IMDb test_idx = 18992` (High-Conf FN, `conf = 0.997155`, `187` tokens, bị cắt @128):**
   - **Loại lỗi:** Mỉa mai, cường điệu hài hước kết hợp cắt chuỗi (*Sarcastic/hyperbolic humor + truncation*).
   - **Nguyên nhân:** Nửa đầu văn bản dày đặc từ ngữ tiêu cực cực đoan theo giọng đùa cợt cường điệu (*"hates humanity"*, *"slit their throats"*, *"absolute and utter filth"*, *"horrible drug"*, *"freaking evil eye"*). Câu khen hiếm hoi cho điểm cao (*"the graphics were top notch old chap. For that alone I would give it a ten"*) xuất hiện muộn ở phần sau (sát/sau giới hạn 128 token) nên bị cắt hoặc bị lấn át hoàn toàn bởi tín hiệu tiêu cực bề mặt, đẩy xác suất về `negative` (`0.997155`).
5. **`IMDb test_idx = 2846` (Medium-Conf FP, `conf = 0.898411`, `204` tokens, bị cắt @128):**
   - **Loại lỗi:** Cảm xúc tương phản theo khía cạnh kết hợp cắt chuỗi (*Aspect-based contrast + truncation*).
   - **Nguyên nhân:** Câu mở đầu lặp ba lần từ khen rất mạnh (*"Amazing man, amazing movement..., amazing stories"*) cho nhân vật trong phim tài liệu, trong khi phần chê cách dàn dựng (*"Nike Ad"*, *"flashy and romanticized"*, *"goes out the window"*) diễn đạt gián tiếp và lập luận phê bình rõ nhất ở cuối (*"serves only to confuse"*, *"docudrama"*) bị cắt bỏ do chuỗi dài 204 token. Xung đột giữa lời khen nhân vật ở đầu và phê bình hình thức ở giữa khiến mô hình đoán nhầm `positive` ở mức Medium (`0.898411`).
6. **`IMDb test_idx = 17116` (Medium-Conf FN, `conf = 0.899475`, `133` tokens, bị cắt @128):**
   - **Loại lỗi:** Tóm tắt cốt truyện chứa từ vựng u ám/bạo lực (*Plot-summary negative lexical bias*).
   - **Nguyên nhân:** Bài viết hầu như chỉ tường thuật kịch bản phim theo giọng hào hứng (*"Watch to find out! I'm not making this up!"* ở sát ngưỡng cắt 128/133 token) mà không dùng tính từ khen trực diện. Ngược lại, các từ mô tả nội dung phim (*"maniac"*, *"menaces"*, *"forced"*, *"sabotage"*, *"retarded"*) mang phân cực tiêu cực mạnh trong không gian biểu diễn của BERT, kéo dự đoán sang `negative` (`0.899475`).
7. **`IMDb test_idx = 6260` (Low-Conf FP, `conf = 0.699870`, `251` tokens, bị cắt @128):**
   - **Loại lỗi:** Cảm xúc pha trộn khen–chê đan xen và mất câu chốt (*Mixed sentiment + truncation*).
   - **Nguyên nhân:** Trong 128 token đầu tiên, các cụm khen (*"good casting"*, *"good orchestral scoring"*, *"good story idea"*, *"worth it"*, *"Good to see Mark Hamill"*) và chê (*"bad writing"*, *"bad dialogue"*, *"never realized"*, *"damage"*) cân bằng gần ngang nhau, còn câu kết tiêu cực dứt khoát (*"It is really easy to dog a movie like this... And that ain't much"*) nằm sâu về cuối chuỗi 251 token nên bị cắt mất. Sự giằng co này phản ánh trực tiếp qua độ tự tin thấp (`0.699870`).
8. **`IMDb test_idx = 22923` (Low-Conf FN, `conf = 0.699870`, `216` tokens, bị cắt @128):**
   - **Loại lỗi:** Phủ định khẩu ngữ ở phần đầu và mất đoạn khen ở cuối (*Colloquial negation + truncation*).
   - **Nguyên nhân:** Phần đầu review dùng nhiều câu hỏi tu từ và cấu trúc phủ định khẩu ngữ (*"Copy of..."*, *"I can't decide"*, *"I can't believe"*, *"would never"*, *"not a hint"*), còn toàn bộ đoạn bộc lộ sự yêu thích rõ rệt (*"how much I love that Rose"*, *"fantastic!"*, *"sincere cherry on top"*) nằm sau mốc 128 token trong tổng 216 token. Khi mất nửa sau, mô hình lưỡng lự và nghiêng sai về `negative` (`0.699870`).

*Tổng kết 8 mẫu lỗi IMDb:* Có tới **7/8 mẫu bị cắt chuỗi tại `max_length = 128`**, cho thấy truncation là nguyên nhân kỹ thuật lớn nhất (đặc biệt ở các review "khen trước, chê sau" như `12168`, `2846`, `6260` hoặc "kết khen ở cuối" như `22923`). Bên cạnh đó, nhiễu nhãn (`12194`, `16774`) lý giải một phần đáng kể các lỗi overconfident `> 0.99`, còn mỉa mai (`18992`) và từ vựng cốt truyện tiêu cực (`17116`) là giới hạn ngữ dụng quen thuộc của phân loại văn bản.

### 5.3. Phân tích Domain Shift & 5 Lỗi Amazon Polarity (từ Mục 4)
- **Vì sao zero-shot trên `amazon_polarity` (400,000 mẫu) đạt `89.53%` Accuracy (`0.894790` Macro-F1), cao hơn IMDb `87.81%` (`+1.72 pp`):**
  1. **Giảm mạnh hiệu ứng cắt chuỗi ở `max_length = 128`:** Tập IMDb test có độ dài trung bình `306.8` token (median `230`, `88.69%` bị cắt tại 128) và thường kể cốt truyện dài trước khi đưa ra đánh giá cuối; ngược lại, review Amazon Polarity ngắn hơn đáng kể và có phần tiêu đề (title) tóm gọn ngay quan điểm ở đầu chuỗi (4/5 mẫu lỗi Amazon ở Mục 4 đều ngắn hơn 128 token), nên ít bị mất câu kết cảm xúc.
  2. **Khả năng chuyển giao ngôn ngữ và đặc trưng độ khó hai tập dữ liệu:** Các tín hiệu cảm xúc tiếng Anh tổng quát (*"great"*, *"love"*, *"disappointed"*, *"horrible"*) mà BERT học từ pretraining và IMDb fine-tuning chuyển giao tốt sang đánh giá sản phẩm. Ngoài ra, Amazon Polarity gán nhãn nhị phân rõ rệt (1–2 sao vs 4–5 sao, bỏ nhóm 3 sao trung tính) và ít hiện tượng mô tả tình tiết bạo lực/u ám trong review tích cực như phim ảnh. Do đó, kết quả `89.53%` phản ánh đồng thời lợi thế chiều dài/độ rõ của Amazon và khả năng tổng quát hóa của BERT, chứ **không có nghĩa mô hình miễn nhiễm với domain shift**.
- **Phân tích 5 lỗi đặc thù review sản phẩm trên Amazon (cả 5 mẫu đều là False Positive — `True = negative`, `Pred = positive`):**
  1. **`Amazon sample_id = 6` (High-Conf FP, `conf = 0.929951`, `104` tokens, không cắt):** *Lỗi hỏng hóc theo thời gian sau trải nghiệm ban đầu tốt (temporal durability failure).* Người mua lặp lại lời khen thiết kế (*"I love the style"*, *"I really did like this one"*) trước khi nêu lỗi kỹ thuật (*"Incorrect Disc"*, *"doesn't even work anymore"*, *"before it stopped working"*). Trên miền phim ảnh IMDb không có kịch bản "yêu thích nhưng sau một năm bị hỏng", nên mô hình bám vào từ cảm xúc tích cực và tự tin đoán sai `positive`.
  2. **`Amazon sample_id = 11` (High-Conf FP, `conf = 0.951863`, `41` tokens, không cắt):** *Khiếu nại hàng giả/lừa đảo bằng giọng mỉa mai (authenticity complaint + sarcasm).* Review rất ngắn bác bỏ tính xác thực (*"Not!"*, *"this is not him"*, *"gimmick"*), nhưng dùng các cụm *"better"* và *"very well orchestrated"* — vốn là cụm khen ngợi điển hình trong đánh giá phim/nhạc IMDb — khiến mô hình đánh giá nhầm `positive` với độ tự tin rất cao.
  3. **`Amazon sample_id = 68` (Medium-Conf FP, `conf = 0.735262`, `163` tokens, bị cắt @128):** *Lỗi độ bền ("great until it broke") kết hợp cắt chuỗi.* Tiêu đề chứa cụm khen *"great until then"* và phần lớn 128 token đầu mô tả tích cực độ vừa vặn (*"provided a great fit"*, *"within about 5 mins max"*), trong khi chi tiết gọng kim loại bung ra và phàn nàn giá đắt (*"far too expensive"*) nằm gần/sau điểm cắt 128 token. Mâu thuẫn giữa *"Broke"* ở tiêu đề và lời khen ở thân bài kéo độ tự tin về nhóm Medium.
  4. **`Amazon sample_id = 75` (Medium-Conf FP, `conf = 0.865679`, `99` tokens, không cắt):** *Sản phẩm tốt nhưng trải nghiệm mua hàng/kích cỡ kém (product vs. sizing/fulfillment mismatch) + lỗi chính tả.* Văn bản mở đầu bằng *"nice product"*, *"My wife loves it"*, *"really excited"*, còn nguyên nhân đánh giá tiêu cực là bảng size nhỏ và khó đổi trả — đặc thù thương mại điện tử không tồn tại ở IMDb (các lỗi chính tả *"perchaced"*, *"coment"* cũng làm tăng phân mảnh subword). Mô hình IMDb ưu tiên khen chất lượng chung nên đoán nhầm `positive`.
  5. **`Amazon sample_id = 2` (Low-Conf FP, `conf = 0.550849`, `78` tokens, không cắt):** *Suy giảm hiệu năng kỹ thuật diễn đạt trung tính (neutral functional defect).* Bài viết khen thiết kế (*"worked OK"*, *"The design is nice and convenient"*) và nêu nhược điểm pin chai (*"Batteries died within a year"*, *"would not hold a charge"*) bằng ngôn ngữ mô tả khách quan thay vì tính từ cảm thán tiêu cực mạnh kiểu review phim. Sự cân bằng tín hiệu khiến mô hình rất phân vân (`0.550849`) và nghiêng nhẹ về `positive`.

### 5.4. Trả lời Q1–Q6
- **Q1 (Tokenization & Attention Mask):**
  Tokenizer WordPiece của `google-bert/bert-base-uncased` (`vocab_size = 30,522`) giữ nguyên từ phổ biến và tách từ hiếm/ghép/hình thái thành các subword nối bằng tiền tố `##`, giúp tránh hiện tượng OOV (`[UNK] = 100`) mà vẫn kiểm soát kích thước từ vựng. Mọi chuỗi được bao bởi `[CLS]` (`101`) ở vị trí `0` để tổng hợp biểu diễn câu và `[SEP]` (`102`) để kết thúc phân đoạn; khi gom batch độ dài khác nhau, câu ngắn được đệm `[PAD]` (`0`) kèm `attention_mask = 0` để cơ chế self-attention gán trọng số chú ý bằng `0` cho các vị trí đệm. Kết quả kiểm định trong `tokenization.ipynb` chứng minh tính **padding invariance** cực kỳ chặt chẽ: chênh lệch logits tối đa khi thêm 16 token `[PAD]` có `attention_mask = 0` chỉ là **`2.68e-07`** (sai số dấu phẩy động), nhưng nếu gán nhầm `attention_mask = 1` thì logits bị lệch tới **`4.24e-01`**. Song song đó, thống kê độ dài thực tế cho thấy **`88.69%`** tập test IMDb (và `89.30%` tập train; độ dài trung bình `306.8` token trên test) bị cắt bỏ khi đặt `max_length = 128`, trực tiếp giải thích vì sao nhiều lỗi phân loại đến từ mất câu kết luận cuối bài.
- **Q2 (From-Scratch vs. Pretrained — Exp 1):**
  Trên cùng kiến trúc BERT (`109,483,778` tham số), cùng `20,000` mẫu train IMDb, `max_length = 128` và ngân sách `3` epoch (`SEED = 42`), mô hình **Pretrained** đạt **87.81%** Test Accuracy (`0.877857` Macro-F1, Best Epoch 2, `204.36s`), vượt **`+7.50 pp` Accuracy (`+7.52 pp` Macro-F1)** so với mô hình **From-Scratch** (`80.30%` Accuracy, `0.802681` Macro-F1, Best Epoch 3, `221.50s`). Nguyên nhân là mô hình 109.48 triệu tham số khởi tạo ngẫu nhiên phải học đồng thời cả cấu trúc ngữ pháp, nghĩa ngữ cảnh và ranh giới phân loại chỉ từ `20,000` bài review trong 3 epoch nên hội tụ chậm hơn và khái quát kém hơn. Ngược lại, Pretrained BERT kế thừa không gian biểu diễn ngôn ngữ đã học qua MLM trên kho văn bản khổng lồ, nên nhanh chóng thích nghi với tác vụ cảm xúc chỉ sau 2 epoch.
- **Q3 & Q4 (Frozen Encoder vs. Full Fine-Tuning — Exp 2):**
  Khi đóng băng toàn bộ encoder (`encoder.eval()` + `torch.no_grad()`), mô hình chỉ huấn luyện `1,538` tham số của lớp `Linear(768, 2)` (`0.0014%` tổng tham số), nhờ đó chạy nhanh gấp **`3.38×`** (`60.50s` vs `204.36s`) và tiết kiệm **`73.0%` Peak VRAM** (`845.19 MiB` vs `3131.27 MiB`). Tuy nhiên, hiệu năng của **Frozen** chỉ đạt **75.30%** Accuracy (`0.752858` Macro-F1), thấp hơn **Full Fine-Tuning** (`87.81%` Accuracy, `0.877857` Macro-F1) tới **`12.50 pp` Accuracy (`12.50 pp` Macro-F1)**. Lý do cốt lõi là vector `[CLS]` của BERT nguyên bản được tối ưu cho các mục tiêu tiền huấn luyện (MLM/NSP), chưa tách biệt tuyến tính các tín hiệu cảm xúc tinh tế như phủ định hay tương phản. Full Fine-Tuning cho phép gradient truyền ngược qua cả 12 tầng Transformer để tái cấu trúc biểu diễn theo tác vụ IMDb. Vì vậy, Frozen chỉ phù hợp làm baseline nhanh hoặc khi tài nguyên VRAM/thời gian cực kỳ hạn chế, còn Full Fine-Tuning là lựa chọn bắt buộc khi ưu tiên độ chính xác.
- **Q5 (Data Efficiency `10% → 100%` — Exp 3 & `data_efficiency.png`):**
  Trên các tập con phân tầng lồng nhau (`2,000 / 5,000 / 10,000 / 20,000` mẫu, `max_length = 128`), khoảng cách hiệu quả dữ liệu giữa hai chế độ thể hiện rất rõ trên biểu đồ `data_efficiency.png`:
  - **Pretrained BERT:** `84.77%` (`10%`) → `86.55%` (`25%`) → `87.21%` (`50%`) → `87.81%` (`100%`). Khi giảm 90% dữ liệu gán nhãn, Accuracy chỉ giảm **`3.04 pp`** (Macro-F1 giảm từ `0.8779` xuống `0.8471`). Đáng chú ý, Pretrained với chỉ **`10%` dữ liệu (`2,000` mẫu, `31.75s`) đạt `84.77%`**, vượt **`+4.46 pp`** so với From-Scratch dùng **`100%` dữ liệu (`20,000` mẫu, `221.50s`, `80.30%`)**.
  - **From-Scratch BERT:** `50.00%` (`10%`) → `68.48%` (`25%`) → `78.86%` (`50%`) → `80.30%` (`100%`). Khi giảm về 10% dữ liệu, Accuracy tụt mạnh **`30.30 pp`** và `Macro-F1 = 0.333333` (`Macro-Precision = 0.25`, `Macro-Recall = 0.50`) — dấu hiệu suy biến dự đoán duy nhất một lớp do quá ít mẫu để tối ưu 109.48 triệu tham số khởi tạo ngẫu nhiên.
  - Khoảng lợi thế pretraining đạt đỉnh ở chế độ khan hiếm nhãn (`+34.77 pp` Acc / `+51.37 pp` F1 ở 10%) và thu hẹp dần khi dữ liệu tăng (`+18.07 pp` ở 25%, `+8.35 pp` ở 50%, `+7.50 pp` ở 100%), khẳng định transfer learning đặc biệt giá trị khi chi phí gán nhãn cao.
- **Q6 (Sequence Length `64 / 128 / 256` & Trade-off — Exp 4):**
  Tăng `max_length` trên Pretrained BERT (`20,000` mẫu train) mang lại cải thiện chất lượng rất lớn nhưng đi kèm chi phí tính toán tăng nhanh:
  - `L = 64`: Test Accuracy **83.21%** (`0.832120` Macro-F1, Best Epoch 3), `129.74s`, `2332.48 MiB` VRAM (`97.79%` IMDb test bị cắt).
  - `L = 128`: Test Accuracy **88.11%** (`0.881040` Macro-F1, Best Epoch 2), `208.98s`, `3131.27 MiB` VRAM (`88.69%` IMDb test bị cắt).
  - `L = 256`: Test Accuracy **91.72%** (`0.917137` Macro-F1, Best Epoch 1), `401.19s`, `4737.54 MiB` VRAM (`43.36%` IMDb test bị cắt).
  - Tổng thể từ `64 → 256`, Accuracy tăng **`+8.50 pp`** (đồng thời mô hình hội tụ sớm hơn ngay epoch 1 nhờ tiếp cận đầy đủ hơn phần kết luận cuối review), nhưng thời gian huấn luyện tăng **`3.09×`** (`+271.45s`) và Peak VRAM tăng **`2.03×`** (`+2405.06 MiB`). Nguyên nhân toán học nằm ở ma trận chú ý $Q K^\top$ của self-attention có độ phức tạp thời gian và bộ nhớ $O(T^2)$ theo độ dài chuỗi $T$, cùng với kích thước tensor activation của toàn bộ 12 tầng tăng mạnh khi lưu cho lan truyền ngược. Xét theo hiệu suất biên, bước `64 → 128` tăng `+4.90 pp` chỉ với `+79.24s` và `+798.79 MiB`, còn bước `128 → 256` tăng thêm `+3.60 pp` nhưng tốn thêm `+192.21s` và `+1606.27 MiB`. Vì vậy, `max_length = 128` là điểm cân bằng tốt cho thử nghiệm nhanh, trong khi `max_length = 256` xứng đáng đánh đổi tài nguyên khi cần chất lượng cao trên các văn bản dài như IMDb.
