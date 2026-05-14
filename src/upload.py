import pandas as pd
import streamlit as st
import io
import seaborn as sns
import matplotlib.pyplot as plt

def load_csv(file_path="data/energy_electric.csv"):
    """
    Tải file CSV, kiểm tra lỗi, hiển thị thông tin tổng quan về dữ liệu thô,
    và vẽ boxplot để phát hiện ngoại lai.
    """
    st.markdown("---")
    st.header("1. Tải và Khám Phá Dữ Liệu Gốc")
    
    try:
        df = pd.read_csv(file_path)
        st.success(f"✅ Đọc dữ liệu thành công từ: {file_path}. Tổng cộng có **{len(df):,} dòng** dữ liệu.")
        
        # --- 1. HIỂN THỊ DỮ LIỆU GỐC ---
        st.subheader("1.1. Xem Trước Dữ Liệu Thô (5 Dòng Đầu)")
        st.dataframe(df.head())

        # --- 2. THÔNG TIN DỮ LIỆU (df.info()) ---
        st.subheader("1.2. Cấu Trúc và Kiểu Dữ Liệu")
        col1, col2 = st.columns(2)
        with col1:
            st.metric(label="Tổng Số Dòng", value=f"{df.shape[0]:,}")
        with col2:
            st.metric(label="Tổng Số Cột", value=df.shape[1])
            
        buffer = io.StringIO()
        df.info(buf=buffer)
        info = buffer.getvalue()
        with st.expander("Bấm để xem chi tiết Kiểu Dữ Liệu (df.info())"):
            st.code(info)

        # --- 3. THỐNG KÊ MÔ TẢ (df.describe()) ---
        st.subheader("1.3. Thống Kê Mô Tả (Chỉ cột Số)")
        st.dataframe(df.describe().T)

        # --- 4. VẼ BOXPLOT CHO CÁC CỘT SỐ ---
        st.subheader("1.4. Boxplot Kiểm Tra Ngoại Lai")
        numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
        if len(numeric_cols) == 0:
            st.warning("Không có cột số để vẽ boxplot.")
        else:
            fig, ax = plt.subplots(figsize=(12, 6))
            sns.boxplot(data=df[numeric_cols], orient='h', ax=ax)
            ax.set_title("Boxplot Các Cột Số - Nhận Diện Ngoại Lai")
            st.pyplot(fig)

        return df
        
    except FileNotFoundError:
        st.error(f"❌ Lỗi: Không tìm thấy file tại đường dẫn: `{file_path}`. Vui lòng kiểm tra lại cấu trúc thư mục.")
        return pd.DataFrame()
        
    except Exception as e:
        st.error(f"❌ Không thể đọc được file CSV. Lỗi chi tiết: {e}")
        return pd.DataFrame()
