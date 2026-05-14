# src/constant.py

# --- 1. Cấu hình Dữ liệu (Data Configuration) ---

# Tên cột chứa giá trị cần dự đoán (Nhãn/Target Variable)
TARGET_COLUMN = 'active_power'

# Tên cột chứa thông tin ngày tháng/thời gian
# Đây là cột sẽ được dùng để trích xuất các đặc trưng thời gian
DATE_COLUMN = 'date' 

# Danh sách các thành phần thời gian cần được tạo ra trong Feature Engineering
TIME_FEATURES = ['year', 'month', 'day', 'hour', 'day_of_week']

# --- 2. Cấu hình Huấn luyện Mô hình (Model Training Configuration) ---

# Tỷ lệ dữ liệu dành cho tập kiểm thử (Test set size), 0.2 tương ứng với 20%
TEST_SIZE = 0.2

# Giá trị cố định cho Random State (giúp kết quả huấn luyện có thể tái lập)
RANDOM_STATE = 42

# --- 3. Cấu hình Dự đoán (Prediction Configuration) ---

# Đường dẫn mặc định để lưu mô hình đã huấn luyện
MODEL_PATH = 'model/trained_model.pkl' 

# Ghi chú: Có thể thêm các hằng số khác như ngưỡng R2 tối thiểu, 
# hoặc các tham số cụ thể cho mô hình (ví dụ: N_ESTIMATORS_RF = 100)
