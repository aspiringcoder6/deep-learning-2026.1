# Đánh giá sau training — Contextual AES (NLI-frozen)

**Phạm vi:** checkpoint fine-tuning được chọn ở epoch 6, 1.294 bài validation của tám đề ASAP-AES gốc, 754 cặp xếp hạng do chênh lệch điểm người chấm và các bài đối chứng do chúng ta tự viết. Không dùng tập test gốc, không train thêm hoặc thay model đang phục vụ trong ứng dụng. Các ví dụ tự viết chỉ có thứ tự chất lượng kỳ vọng, không có điểm được giáo viên xác nhận.

## 1. Độ chính xác tổng thể

| Model | Macro QWK ↑ | NMSE ↓ | Rank cùng độ dài ↑ | Bài điểm cao ngắn hơn ↑ | Tương quan điểm dự đoán/độ dài |
|---|---:|---:|---:|---:|---:|
| HAN | 0.7447 | 0.01621 | 81.4% | 78.9% | 0.768 |
| Ridge | 0.6922 | 0.01828 | 78.0% | 70.3% | 0.788 |
| Residual | 0.7741 | 0.01571 | 80.9% | 78.9% | 0.782 |
| Length-controlled residual | 0.7632 | 0.01602 | 80.6% | 79.3% | 0.745 |
| Contextual DeBERTa | 0.7625 | 0.01716 | 78.8% | 72.0% | 0.799 |
| Cố định 50% Residual + 50% Contextual | 0.7797 | 0.01455 | 82.4% | 77.8% | 0.812 |

Tất cả các cột được tính lại theo cùng ID, nhãn, cách đếm từ bằng khoảng trắng và macro-average theo tám topic như các thí nghiệm trước. Chỉ số rank gộp 754 cặp trong log train (75.3%/68.5%) khác macro-average theo topic (78.8%/72.0%) vì cách tính trọng số. Không dùng bộ thử tự viết để chọn trọng số ensemble; 50/50 là phương án đối chứng cố định.

QWK của blend hơn residual 0.0056. Bootstrap cặp 1.000 lần trong từng topic cho khoảng 95% của chênh lệch QWK [-0.0091, 0.0188], vì vậy chưa thể kết luận cải thiện QWK chắc chắn trên dữ liệu mới. NMSE giảm 0.00116; khoảng chênh lệch [-0.00185, -0.00055]. Cả hai khoảng này đều có điều kiện trên validation đã sử dụng để chọn checkpoint, không phải đánh giá độc lập. Tương quan độ dài với điểm người chấm là 0.690; ensemble tương quan mạnh hơn với độ dài, do đó chưa giải quyết thiên lệch độ dài.

| Topic | Residual QWK | Contextual QWK | Ensemble QWK |
|---|---:|---:|---:|
| 1 | 0.8385 | 0.8369 | 0.8479 |
| 2 | 0.7571 | 0.6912 | 0.7433 |
| 3 | 0.6924 | 0.7271 | 0.7062 |
| 4 | 0.8415 | 0.7125 | 0.8044 |
| 5 | 0.7835 | 0.7889 | 0.7955 |
| 6 | 0.7727 | 0.7589 | 0.7475 |
| 7 | 0.8231 | 0.8278 | 0.8392 |
| 8 | 0.6840 | 0.7570 | 0.7534 |

## 2. Ngữ nghĩa và các bài viết bất thường

Contextual đạt 15/16 thứ tự mong đợi trên challenge cũ (residual 13/16); 3/4 bài đúng vượt trên bài dài nhưng sai thông tin nguồn (residual 2/4). Ở cả tám topic, bài tốt vượt trên câu “She is a dog” và đoạn lặp từ khóa. Ensemble cố định cũng đạt 15/16 và 3/4 ở các kịch bản so sánh được.

Điểm yếu còn lại: topic 3 vẫn xếp câu trả lời sai 1.506/3 trên câu trả lời đúng 1.478/3. Topic 8 có chênh lệch rất nhỏ giữa câu trả lời tốt và sai (33.650 so với 33.416 trên thang 60). Thứ tự tốt hơn không đồng nghĩa với điểm tuyệt đối đã đáng tin cậy.

## 3. Khả năng giải thích từng đoạn

Hai bài đối chứng mới kiểm tra việc chèn một đoạn yếu vào bài đang đúng chủ đề:

| Kịch bản | Điểm trước | Điểm sau khi thêm phần yếu | Nhãn phần yếu |
|---|---:|---:|---|
| Topic 1: thêm đoạn kể chuyện con chó không liên quan vào bài về máy tính | 6.0321 | 6.1368 | Adequate, chưa xác định rõ mức đóng góp |
| Topic 3: thêm câu mâu thuẫn về việc lấy nước ở các ngôi làng | 1.3849 | 1.3877 | Adequate, chưa xác định rõ mức đóng góp |

Ở topic 1, hai đoạn đúng chủ đề đều được dự đoán Effective, và bỏ từng đoạn làm giảm điểm 0.568 hoặc 1.294. Tuy nhiên bỏ đoạn lạc đề cũng làm giảm nhẹ điểm. Vì phép loại bỏ đoạn thay đổi nội dung, cấu trúc và số token, đây chỉ là phân tích độ nhạy, không phải phân rã điểm của người chấm.

Passage effectiveness trên PERSUADE validation đạt accuracy 79.43%, nhưng baseline luôn dự đoán Adequate đã đạt 78.44%. Macro F1 chỉ 0.5075. Recall Ineffective 15.9%, Adequate 92.9%, Effective 34.3%. Đặc biệt chưa có nhãn từng đoạn được người chấm xác minh trên tám đề đích. Không nên hiện kết quả như một lời khẳng định chắc chắn về phần yếu.

## 4. Thử hướng bổ sung kiểm tra bằng chứng

Checkpoint NLI nguyên bản (giữ đầu phân loại entailment/contradiction/neutral, khác với backbone dùng trong model điểm) được kiểm tra trên 8 cặp khẳng định đúng–mâu thuẫn tự viết từ bài đọc của topic 3–6. Với đoạn truy xuất top-1, cả 8 câu mâu thuẫn được phân loại contradiction; không câu đúng nào bị phân loại contradiction. Nhưng chỉ 1/8 câu đúng là entailment, 7/8 còn lại neutral. Với đoạn nguồn chọn tay, tổng phân loại đúng 12/16; với retrieval top-1 chỉ 9/16. Đây là một pilot rất nhỏ trên các mâu thuẫn rõ ràng, không phải benchmark NLI hoặc passage feedback đại diện.

Hướng khả thi: bổ sung tín hiệu mâu thuẫn có ngữ cảnh nguồn, không tự động coi neutral là sai. Đồng thời phải cải thiện retrieval và đánh giá bằng các cặp tối thiểu mới có độ dài tương đương.

## 5. Bước tiếp theo đề xuất (chưa triển khai/training)

1. Giữ ensemble 50/50 làm ứng viên so sánh validation, chưa promote vào app; dùng contextual model cho phân tích thử nghiệm.
2. Xây evidence-consistency module cho topic 3–6: tách claim, truy xuất bằng chứng, dùng NLI head độc lập, lưu nguồn và độ tin cậy. Dùng nhãn mâu thuẫn làm tín hiệu phụ hoặc rank loss sau khi hiệu chỉnh; không thay điểm bằng một luật NLI đơn lẻ.
3. Tạo thêm các cặp đối chứng có kiểm soát độ dài: sửa một sự kiện trong câu, thay đoạn đúng bằng đoạn lạc đề cùng độ dài, thêm đoạn vô nghĩa, bài ngắn nhưng đúng. Tách rõ các cặp dùng train và các cặp đánh giá mới. Ưu tiên đánh giá topic 2–4 và topic 6 dựa trên chênh lệch QWK/nội dung.
4. Cải thiện đoạn yếu: sampling cân bằng lớp hoặc focal/weighted loss, bổ sung nhãn đoạn trực tiếp cho tám topic gốc. Đo macro F1 và recall từng lớp thay vì chỉ accuracy. Hiệu chỉnh phản hồi bằng đối chiếu với nhãn của người chấm trước khi sử dụng trong sản phẩm.
5. Huấn luyện bổ sung head/mô-đun nhỏ tận dụng frozen embeddings/checkpoint hiện tại trước khi cân nhắc fine-tune cả encoder; không cần lặp lại toàn bộ pretrain ngay. Kết hợp điểm, rank, relevance và passage feedback theo validation, khóa cấu hình ứng viên cuối trước khi mở tập test độc lập.
6. Sau khi ứng viên đạt tiêu chí và đánh giá test độc lập: tích hợp UI hiển thị điểm tổng, trait, đoạn hỗ trợ/đoạn cần cải thiện, trích dẫn nguồn và mức không chắc chắn. Không hiển thị delta như số điểm cộng/trừ của người chấm.

## Tệp kết quả

- [post-training-comparison.json](post-training-comparison.json): chỉ số đồng nhất trên validation, bootstrap, ensemble, lỗi theo topic và phân phối nhãn đoạn.
- [authored-challenge.json](authored-challenge.json): kiểm thử checkpoint trực tiếp trên CUDA với các bài tự viết.
- [review-diagnostics.json](review-diagnostics.json): kết quả highlight và ablation trên hai bài đối chứng tự viết.
- [source-nli-probe.json](source-nli-probe.json): tín hiệu contradiction/entailment trên cặp câu đối chứng; offset đoạn nguồn để tái kiểm tra cục bộ.
- [compare_contextual_validation.py](../../scripts/compare_contextual_validation.py): script so sánh có thể chạy lại với checkpoint khác và thư mục báo cáo mới.
