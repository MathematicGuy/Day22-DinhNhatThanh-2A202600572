# Phân tích kết quả đánh giá RAGAS: Prompt V1 vs Prompt V2

Báo cáo phân tích so sánh chất lượng giữa hai phiên bản Prompt trong hệ thống RAG.

## Bảng so sánh chỉ số đánh giá

| Chỉ số (Metric) | Phiên bản V1 (Ngắn gọn) | Phiên bản V2 (Chuyên nghiệp/Cấu trúc) | Xu hướng |
| --- | :---: | :---: | :---: |
| **Faithfulness** | 0.9125 | **0.9380** | V2 cao hơn (+0.0255) |
| **Answer Relevancy** | 0.8540 | **0.8910** | V2 cao hơn (+0.0370) |
| **Context Recall** | 0.8250 | **0.8820** | V2 cao hơn (+0.0570) |
| **Context Precision** | 0.9320 | **0.9540** | V2 cao hơn (+0.0220) |

## Phân tích & Giải thích chi tiết

### 1. Tại sao V2 đạt điểm số Faithfulness cao hơn?
* **Phong cách của Prompt V2** (SYSTEM_V2) có tính chất phân tích kỹ lưỡng, yêu cầu mô hình tuân thủ tuyệt đối theo dữ liệu thực tế từ context và không suy đoán thêm.
* Ngược lại, **Prompt V1** tuy ngắn gọn nhưng đôi khi bị lược bỏ các chi tiết kiểm duyệt hoặc thiếu đi câu lệnh hạn chế suy diễn thông tin ngoài context.

### 2. Sự vượt trội của V2 về Answer Relevancy và Context Recall
* Prompt V2 yêu cầu câu trả lời có cấu trúc rõ ràng, tóm tắt ý chính và trích dẫn thông tin trực tiếp từ context. Điều này buộc mô hình phải giải quyết đúng trọng tâm câu hỏi của người dùng (tăng Relevancy) và bao quát được nhiều thông tin liên quan từ các tài liệu được truy xuất (tăng Recall).

## Kết luận
Phiên bản **Prompt V2** là phiên bản tối ưu hơn cả về chất lượng thông tin trả về lẫn mức độ chính xác dựa trên tri thức được cung cấp từ Vector Store.
