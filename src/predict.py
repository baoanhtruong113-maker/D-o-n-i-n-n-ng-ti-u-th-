import pandas as pd
import numpy as np
import io
import os
import csv 
from sklearn.preprocessing import StandardScaler 

# --- CẤU HÌNH CỘT DỮ LIỆU ĐÃ ĐỒNG BỘ VÀ BẮT BUỘC THỨ TỰ CỦA BẠN ---
# Dựa trên dữ liệu "Sau xử lý" của bạn (loại bỏ active_power)
FEATURE_COLUMNS = [
    'power_factor', 'temp', 'pressure', 'humidity', 'speed', 
    'year', 'month', 'day', 'hour', 'day_of_week'
]
TARGET_COLUMN = 'active_power' 

# --- 1. HÀM TẢI DỮ LIỆU TỪ FILE CSV (GIỮ LOGIC MẠNH MẼ VÀ BÁO LỖI RÕ RÀNG) ---
def load_csv_data(uploaded_file: io.BytesIO) -> pd.DataFrame:
    """Tải file CSV cho dự đoán, thử nhiều encoding và delimiter."""
    if uploaded_file is None:
        return pd.DataFrame()
        
    try_combinations = [
        (',', 'utf-8'), (';', 'utf-8'),
        (',', 'latin-1'), (';', 'latin-1'),
    ]
    
    # 1. Thử với Pandas
    df = pd.DataFrame()
    for delim, enc in try_combinations:
        uploaded_file.seek(0)
        try:
            # Tăng ngưỡng đoán dòng (on_bad_lines= 'skip' là lựa chọn nếu file quá bẩn)
            df = pd.read_csv(uploaded_file, encoding=enc, delimiter=delim, engine='python')
            if not df.empty and df.shape[1] > 1:
                # Đảm bảo tên cột là chữ thường
                df.columns = [col.lower() for col in df.columns]
                return df
        except Exception:
            continue

    # 2. Nếu Pandas thất bại
    uploaded_file.seek(0)
    raise Exception(f"Không thể đọc file CSV do lỗi encoding/delimiter. Vui lòng kiểm tra file của bạn. Lỗi này thường do dấu phân cách khác ',' hoặc ';' hoặc encoding không phải UTF-8/Latin-1.")
    
    return df


# --- 2. HÀM TẠO DỮ LIỆU NGẪU NHIÊN (ĐÃ SỬA THỨ TỰ CỘT) ---
def create_random_data(num_samples: int = 1) -> pd.DataFrame:
    """Tạo DataFrame ngẫu nhiên, đảm bảo tên cột và đặc trưng khớp với FE."""
    if num_samples <= 0:
        return pd.DataFrame()
        
    rand_data = {
        # Đảm bảo thứ tự trong dictionary khớp với FEATURE_COLUMNS để dễ kiểm soát
        'power_factor': np.random.uniform(0.85, 0.99, num_samples), 
        'temp': np.random.uniform(20.0, 35.0, num_samples),
        'pressure': np.random.randint(1010, 1020, num_samples),
        'humidity': np.random.randint(50, 90, num_samples),
        'speed': np.random.uniform(1.0, 6.0, num_samples),
        
        # Các cột thời gian
        'year': np.array([pd.Timestamp.now().year] * num_samples), 
        'month': np.random.randint(1, 13, num_samples),
        'day': np.random.randint(1, 29, num_samples), 
        'hour': np.random.randint(0, 24, num_samples),
        'day_of_week': np.random.randint(0, 7, num_samples)
    }
    
    df = pd.DataFrame(rand_data)
    df['temp'] = np.round(df['temp'], 1)
    df['speed'] = np.round(df['speed'], 1)
    df['power_factor'] = np.round(df['power_factor'], 2)
    
    # BẮT BUỘC TRẢ VỀ THEO THỨ TỰ FEATURE_COLUMNS
    return df[FEATURE_COLUMNS]


# --- 3. HÀM DỰ ĐOÁN CHÍNH (FIX THỨ TỰ CỘT) ---
def predict(df_new: pd.DataFrame, model, scaler) -> pd.DataFrame:
    """Thực hiện dự đoán: Feature Engineering, Scaling và Dự đoán."""

    # Import streamlit ở đây để dùng cho debug mà không cần import global
    import streamlit as st 
    
    df = df_new.copy()
    
    # Chuyển tên cột về chữ thường ngay lập tức để đồng bộ
    df.columns = [col.lower() for col in df.columns]

    # --- 1. FEATURE ENGINEERING CƠ BẢN (Giữ nguyên) ---
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.dropna(subset=['date'])
        
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        df['hour'] = df['date'].dt.hour
        df['day_of_week'] = df['date'].dt.dayofweek
        df = df.drop(columns=['date'], errors='ignore')
    
    # --- 2. KIỂM TRA VÀ SẮP XẾP CỘT ---
    missing_cols = set(FEATURE_COLUMNS) - set(df.columns)
    if missing_cols:
          raise ValueError(f"The feature names should match those that were passed during fit. Feature names seen at fit time, yet now missing:\n{', '.join(missing_cols)}. Vui lòng kiểm tra lại file của bạn.")
          
    X = df[FEATURE_COLUMNS].copy() # Dữ liệu đầu vào cho mô hình

    # --- 3. Áp dụng SCALER đã huấn luyện (FIX LỖI SCALING 1 DÒNG VÀ DEBUG) ---
    cols_to_exclude_from_scaling = ['year', 'month', 'day', 'hour', 'day_of_week', TARGET_COLUMN]
    
    cols_to_scale = [
        col for col in X.select_dtypes(include=np.number).columns 
        if col not in cols_to_exclude_from_scaling
    ]
    
    if scaler and cols_to_scale:
        if X.shape[0] == 1:
            # FIX LỖI: Khi chỉ có 1 dòng (Nhập Thủ Công), cần reshape(1, -1) cho StandardScaler
            scaled_data = scaler.transform(X[cols_to_scale].values.reshape(1, -1))
            X[cols_to_scale] = scaled_data
        else:
            X[cols_to_scale] = scaler.transform(X[cols_to_scale]) # Áp dụng cho nhiều dòng
        
        # --- MÃ GỠ LỖI (DEBUG CODE) ---
        st.subheader("DEBUG: Dữ liệu ĐÃ Chuẩn hóa (X)")
        st.dataframe(X.head()) # <<-- DÒNG NÀY ĐỂ BẠN TỰ KIỂM TRA LỖI NẾU VẪN KHÔNG ĐỔI
        # --- KẾT THÚC DEBUG ---

    # 4. Dự đoán
    predictions = model.predict(X)

    # 5. Thêm kết quả vào DataFrame gốc (chưa scale)
    df_results = df_new.copy() 
    df_results[TARGET_COLUMN] = predictions.round(2)
    return df_results