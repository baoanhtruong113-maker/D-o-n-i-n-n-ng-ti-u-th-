# ============================================
# 📦 FILE: src/feature_engineering.py (UPDATED)
# ============================================

import pandas as pd
import numpy as np
import streamlit as st
from sklearn.preprocessing import StandardScaler
import os

# --- HẰNG SỐ ĐỒNG BỘ ---
TARGET_COLUMN = 'active_power'

def process_data(df):
    """
    Thực hiện: Giảm chiều, Làm sạch, Loại bỏ ngoại lai, Tạo Đặc trưng và Chuẩn hóa.
    Sau khi xử lý -> tự động lưu vào data/processed.csv
    """
    df = df.copy()

    # --- Bước 0: Chuẩn hóa tên cột ---
    df.columns = [col.lower() for col in df.columns]

    # **********************************************
    # BƯỚC 1: GIẢM CHIỀU DỮ LIỆU (Feature Selection)
    # **********************************************
    cols_to_drop = [
        'main', 'description',
        'current', 'voltage', 'reactive_power', 'apparent_power',
        'feels_like', 'temp_min', 'temp_max',
        'deg',
        'temp_t+1', 'feels_like_t+1'
    ]
    cols_to_drop = [col for col in cols_to_drop if col in df.columns]
    df = df.drop(columns=cols_to_drop, errors='ignore')

    # **********************************************
    # BƯỚC 2: LÀM SẠCH VÀ TIỀN XỬ LÝ
    # **********************************************
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.dropna(subset=['date']).drop_duplicates()

    numeric_cols = df.select_dtypes(include=np.number).columns
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col].fillna(df[col].mean(), inplace=True)

    if TARGET_COLUMN in df.columns:
        df = df[df[TARGET_COLUMN] >= 0]


    # **********************************************
    # BƯỚC 3: FEATURE ENGINEERING (Thời gian)
    # **********************************************
    if 'date' in df.columns:
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        df['hour'] = df['date'].dt.hour
        df['day_of_week'] = df['date'].dt.dayofweek
        df = df.drop(columns=['date'], errors='ignore')

    # **********************************************
    # BƯỚC 4: SCALING (CHUẨN HÓA)
    # **********************************************
    cols_to_exclude_from_scaling = [
        'year', 'month', 'day', 'hour', 'day_of_week', TARGET_COLUMN
    ]

    feature_cols_for_scaling = [
        col for col in df.select_dtypes(include=np.number).columns
        if col not in cols_to_exclude_from_scaling
    ]

    scaler = StandardScaler()
    if feature_cols_for_scaling:
        df[feature_cols_for_scaling] = scaler.fit_transform(df[feature_cols_for_scaling])

    df = df.reset_index(drop=True)

    # ======================================================
    # 🔥 BƯỚC 5: LƯU DỮ LIỆU SAU XỬ LÝ — NEW 🔥
    # ======================================================
    processed_path = os.path.join("data", "processed.csv")

    # Tạo folder nếu chưa có
    os.makedirs("data", exist_ok=True)

    try:
        df.to_csv(processed_path, index=False)
        st.success(f"📁 Dữ liệu sau xử lý đã được lưu vào: `{processed_path}`")
    except Exception as e:
        st.error(f"❌ Không thể lưu processed.csv: {e}")

    # ======================================================
    # RETURN GIỮ NGUYÊN
    # ======================================================
    return df, scaler
