# Financial Data Preprocessing Pipeline

Project xây dựng quy trình ETL (Extract - Transform - Load) tự động để chuẩn bị dữ liệu tài chính sạch cho các mô hình AI/Deep Learning.

### Mục tiêu
- Tự động hóa việc thu thập dữ liệu chứng khoán VN30.
- Tính toán chỉ báo kỹ thuật (RSI, MA, Volatility) làm đặc trưng (Feature) cho AI.
- Chuẩn hóa dữ liệu để tối ưu hóa việc huấn luyện model.

### Kết quả phân tích (Demo)
Dưới đây là biểu đồ phân tích xu hướng giá và chỉ báo RSI của mã FPT được tool tự động tạo ra:

![Biểu đồ phân tích](FPT.VN_analysis.png)

### Công nghệ sử dụng
- **Python 3.9**
- **Data Processing:** Pandas, NumPy.
- **Data Source:** Yfinance API.
- **Visualization:** Matplotlib.
- **Machine Learning Prep:** Scikit-learn (MinMaxScaler).

### Cách sử dụng
1. Cài đặt thư viện:
   `pip install yfinance pandas numpy scikit-learn matplotlib`
2. Chạy pipeline:
   `python stock_tool.py`
