# src/utils.py

import pandas as pd
import numpy as np
import pickle
import os
import streamlit as st

# ----------------------------------------------------
# 1. QUẢN LÝ DỮ LIỆU
# ----------------------------------------------------

def check_numeric_columns(df: pd.DataFrame) -> list:
    """
    Trả về danh sách tên các cột có kiểu dữ liệu là số (numeric).
    """
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    return numeric_cols

def drop_non_numeric_rows(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """
    Loại bỏ các hàng có giá trị NaN hoặc Non-numeric trong cột mục tiêu 
    và các cột đặc trưng số để đảm bảo tính toàn vẹn cho quá trình huấn luyện.
    """
    # 1. Chỉ giữ lại các cột số (bao gồm cả cột mục tiêu nếu nó là số)
    numeric_df = df.select_dtypes(include=np.number)
    
    # 2. Đảm bảo cột mục tiêu có mặt và là số
    if target_col in df.columns and target_col not in numeric_df.columns:
        st.warning(f"Cột mục tiêu '{target_col}' không phải là kiểu số và đã bị loại bỏ.")
        return pd.DataFrame()

    # 3. Loại bỏ các hàng có giá trị NaN
    # Trong một dự án thực tế, nên dùng Imputation (điền giá trị thiếu), 
    # nhưng ở đây ta dùng dropna() để đơn giản hóa.
    df_cleaned = numeric_df.dropna()
    
    return df_cleaned

# ----------------------------------------------------
# 2. QUẢN LÝ MÔ HÌNH VÀ FILE
# ----------------------------------------------------

def save_model(model, file_path: str):
    """
    Lưu mô hình đã huấn luyện vào file .pkl, tạo thư mục nếu chưa tồn tại.
    :param model: Đối tượng mô hình đã huấn luyện (scikit-learn object)
    :param file_path: Đường dẫn đầy đủ để lưu file (ví dụ: 'models/trained_model.pkl')
    """
    model_dir = os.path.dirname(file_path)
    
    # Tạo thư mục nếu chưa tồn tại
    if model_dir and not os.path.exists(model_dir):
        os.makedirs(model_dir)
        st.info(f"Đã tạo thư mục: {model_dir}")
        
    try:
        with open(file_path, 'wb') as file:
            pickle.dump(model, file)
        st.success(f"Mô hình đã được lưu thành công tại: {file_path}")
    except Exception as e:
        st.error(f"Lỗi khi lưu mô hình: {e}")

def load_model(file_path: str):
    """
    Tải mô hình đã được lưu từ file .pkl.
    """
    if not os.path.exists(file_path):
        st.error(f"Không tìm thấy file mô hình tại đường dẫn: {file_path}")
        return None
    
    try:
        with open(file_path, 'rb') as file:
            model = pickle.load(file)
        st.info(f"Mô hình đã được tải thành công từ: {file_path}")
        return model
    except Exception as e:
        st.error(f"Lỗi khi tải mô hình: {e}")
        return None
