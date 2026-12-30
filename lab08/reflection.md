## 24. AI Usage

**AI-assisted code:** Em dùng AI để soạn prompt triển khai `pretrained_classification.py` và các thí nghiệm 14–19 trong `tokenization.ipynb`.

**What was generated:** Toàn bộ phần code và  triển khai các ý chính của em.

**What was modified:** Bổ sung các ý kiến còn thiếu và check lại số liệu, ở các phần training model

**What was verified:** Em fine-tune lại model từ model của AI

## 27. Individual Learning Check

1. **Pretraining khác fine-tuning ở đâu?**  
   Pretraining giúp mô hình học các đặc trưng ngôn ngữ từ một lượng lớn văn bản. Fine-tuning tiếp tục huấn luyện mô hình trên dữ liệu của một nhiệm vụ cụ thể, chẳng hạn phân loại cảm xúc.

2. **MLM là gì?**  
   MLM (Masked Language Modeling) là bài toán che một số token trong câu và yêu cầu mô hình dự đoán các token gốc dựa vào ngữ cảnh xung quanh.

3. **Tại sao cần tokenizer?**  
   Tokenizer chia văn bản thành các token và chuyển chúng thành ID để mô hình có thể xử lý.

4. **Subword token giải quyết vấn đề gì?**  
   Subword giúp biểu diễn từ hiếm hoặc từ chưa gặp bằng cách tách chúng thành các phần nhỏ hơn có trong từ vựng.

5. **`[CLS]` thường được sử dụng như thế nào?**  
   Với BERT, biểu diễn của `[CLS]` ở lớp cuối thường được đưa vào classification head để dự đoán nhãn cho cả văn bản.

6. **Attention mask dùng để làm gì?**  
   Attention mask đánh dấu token hợp lệ bằng `1` và vị trí padding bằng `0`, giúp mô hình bỏ qua padding khi tính attention.

7. **Frozen encoder nghĩa là gì?**  
   Encoder vẫn tạo biểu diễn cho đầu vào, nhưng trọng số của nó được giữ cố định trong lúc huấn luyện classification head.

8. **Fine-tuning thay đổi những tham số nào?**  
   Fine-tuning toàn bộ cập nhật tham số của cả encoder và classification head. Nếu chỉ fine-tune một phần, quá trình huấn luyện cập nhật các tham số được phép huấn luyện.

9. **Vì sao pretrained model có thể hữu ích khi downstream dataset nhỏ?**  
   Mô hình có thể tận dụng các biểu diễn ngôn ngữ đã học trong pretraining, nên có thể học nhiệm vụ mới với ít dữ liệu gán nhãn hơn.

10. **Pretrained model có đảm bảo không bị domain shift không?**  
    Không. Mô hình fine-tune trên review phim có thể giảm hiệu năng khi gặp review sản phẩm vì từ vựng và cách thể hiện cảm xúc khác nhau.

11. **Vì sao tăng sequence length làm chi phí attention tăng?**  
    Trong self-attention thông thường, mỗi token tính điểm với mọi token trong chuỗi. Với $T$ token, số điểm là $T^2$, nên khi độ dài tăng gấp đôi, số điểm tăng gấp bốn.

12. **Confidence cao có đảm bảo prediction đúng không?**  
    Không. Confidence cao cho thấy mô hình gán xác suất cao cho nhãn nó chọn. Mô hình vẫn có thể rất tự tin khi dự đoán sai.

## 29. Reflection

Sau LAB 07 về kiến trúc Transformer, LAB 08 giúp em nhận ra rằng kiến trúc tốt chỉ phát huy tối đa khi đi kèm dữ liệu, biểu diễn đã tiền huấn luyện và chiến lược fine-tuning phù hợp. Với bài toán downstream phân loại cảm xúc nhị phân trên tập IMDb, em sử dụng checkpoint `google-bert/bert-base-uncased` lấy vector ngữ cảnh của token `[CLS]` đưa qua classification head `Linear(768, 2)`. Nhờ pretraining bằng Masked Language Modeling cùng bộ tách từ WordPiece trên kho văn bản lớn, pretrained representation đã nắm sẵn cấu trúc cú pháp, ngữ nghĩa theo ngữ cảnh và khả năng xử lý từ hiếm, tạo nền tảng vững chắc thay vì buộc mô hình vừa học ngôn ngữ vừa học phân loại từ đầu.

Vai trò của fine-tuning và dữ liệu thể hiện rõ qua các thí nghiệm định lượng ở `max_length = 128`. Trên 20,000 mẫu huấn luyện (Exp 1–2), full fine-tuning đạt 87.81% Accuracy (Macro-F1 0.8779, tốt nhất ở epoch 2), cao hơn 7.50 điểm % so với BERT huấn luyện từ đầu (80.30%) và vượt 12.50 điểm % so với frozen encoder (75.30%). Điều này chứng tỏ giữ cố định encoder khiến đặc trưng chưa đủ thích nghi với tín hiệu cảm xúc như phủ định hay tương phản, còn cập nhật toàn bộ 109.48 triệu tham số giúp biểu diễn bám sát tác vụ hơn. Ở Exp 3 về hiệu quả dữ liệu, khi giảm tập huấn luyện từ 100% xuống 10% (2,000 mẫu), pretrained BERT chỉ giảm 3.04 điểm % (87.81% xuống 84.77%) — vẫn cao hơn mô hình scratch dùng 100% dữ liệu — trong khi scratch sụt 30.30 điểm % xuống 50.00% (Macro-F1 0.3333, suy biến dự đoán một lớp).

Tuy nhiên, hiệu năng cao đi kèm đánh đổi rõ rệt về chi phí tính toán. Frozen encoder chỉ huấn luyện 1,538 tham số nên tốn 60.50 giây và 845.19 MiB VRAM, thấp hơn nhiều so với 204.36 giây và 3131.27 MiB của full fine-tuning. Ở Exp 4, tăng độ dài chuỗi từ 64 lên 128 và 256 giúp giữ lại nhiều ngữ cảnh cuối bài và nâng Accuracy từ 83.21% lên 88.11% và 91.72%, nhưng thời gian huấn luyện tăng gấp 3.09 lần (129.74 giây lên 401.19 giây) còn peak VRAM tăng gấp 2.03 lần (2332.48 lên 4737.54 MiB) do chi phí self-attention tăng bậc hai theo độ dài chuỗi.

Cuối cùng, phân tích lỗi và domain shift cho thấy những giới hạn quan trọng. Trên 25,000 mẫu test IMDb, mô hình vẫn có 1,168 lỗi ở nhóm tự tin cao (>= 0.90), chủ yếu do cắt chuỗi tại 128 token, mỉa mai hoặc nhiễu nhãn. Khi chuyển zero-shot sang 400,000 mẫu Amazon Polarity (Exp 5), Accuracy đạt 89.53% — cao hơn IMDb 1.72 điểm % nhờ review sản phẩm ngắn và trực diện hơn — nhưng mô hình vẫn sai trước các phàn nàn đặc thù như sản phẩm hỏng sau thời gian sử dụng hay lệch kích cỡ. Vì vậy, bên cạnh điểm số tổng thể, việc hiệu chuẩn độ tự tin và đánh giá lỗi theo miền luôn là bước không thể thiếu.
