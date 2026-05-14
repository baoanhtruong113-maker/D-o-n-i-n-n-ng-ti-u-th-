# app_electricity.py (NỘI DUNG ĐÃ ĐIỀU CHỈNH THEO THỨ TỰ CỘT MỚI)

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io
from sklearn.preprocessing import StandardScaler 

# --- 1. IMPORT CÁC MODULE CHỨC NĂNG CỐT LÕI ---
try:
    from src.feature_engineering import process_data
    from src.model_training import train_and_evaluate
    # Import FEATURE_COLUMNS đã được sửa thứ tự
    from src.predict import load_csv_data, create_random_data, predict, FEATURE_COLUMNS, TARGET_COLUMN 
except ImportError as e:
    st.error(f"❌ Lỗi Import Module: {e}. Vui lòng đảm bảo các file 'src/feature_engineering.py', 'src/model_training.py' và 'src/predict.py' đã tồn tại và đúng tên.")
    st.stop()


# --- 2. HÀM TẢI DỮ LIỆU GỐC (TAB 1) (GIỮ NGUYÊN) ---
def load_csv():
    """Tải file CSV và hiển thị thông tin tổng quan."""
    df = pd.DataFrame()

    st.subheader("1.1. Tải Lên File Dữ Liệu")
    uploaded_file = st.file_uploader("Chọn file CSV của bạn", type=["csv"], key="raw_upload")

    if uploaded_file is not None:
        try:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ Đọc dữ liệu thành công ({len(df):,} dòng).")

            st.subheader("1.2. Xem Trước Dữ Liệu Thô (5 dòng đầu)")
            st.dataframe(df.head())
            
            st.subheader("1.3. Cấu Trúc và Kiểu Dữ Liệu")
            col1, col2 = st.columns(2)
            with col1:
                st.metric(label="Tổng Số Dòng", value=f"{df.shape[0]:,}")
            with col2:
                st.metric(label="Tổng Số Cột", value=df.shape[1])
            
            buffer = io.StringIO()
            df.info(buf=buffer)
            info = buffer.getvalue()
            with st.expander("Bấm để xem chi tiết df.info()"):
                st.code(info)

            st.subheader("1.4. Thống Kê Mô Tả")
            st.dataframe(df.describe().T)

            return df

        except Exception as e:
            st.error(f"❌ Không thể đọc file CSV. Lỗi: {e}. Vui lòng kiểm tra encoding (Thử dùng Latin-1).")
            return pd.DataFrame()
    else:
        st.info("📂 Vui lòng tải lên file CSV để bắt đầu.")
        return pd.DataFrame()


# --- 3. HÀM VẼ BIỂU ĐỒ TƯƠNG QUAN (GIỮ NGUYÊN) ---
def plot_correlation_heatmap(df, title="Ma Trận Tương Quan Đặc Trưng"):
    """Vẽ biểu đồ tương quan giữa các biến số."""
    numeric_df = df.select_dtypes(include=np.number)
    if numeric_df.empty:
        st.warning("Không có cột số nào để tính tương quan.")
        return

    corr_matrix = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        linewidths=.5,
        annot_kws={"size": 10}
    )
    ax.set_title(title, fontsize=16)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    st.pyplot(fig)


# --- 4. GIAO DIỆN CHÍNH (ĐIỀU CHỈNH NHẬP LIỆU THỦ CÔNG) ---
def main_interface():
    st.title("⚡Dự Đoán Công Suất Điện Dựa Vào Thời Gian & Nhiệt Độ")
    st.markdown("---")

    tab_data, tab_preprocessing, tab_modeling, tab_predict = st.tabs([
        "1. Dữ liệu Gốc", "2. Tiền Xử Lý Dữ Liệu", "3. Huấn Luyện & Đánh Giá Mô Hình", "4. Dự Đoán Điện Năng"
    ])

    if 'df_raw' not in st.session_state: st.session_state['df_raw'] = pd.DataFrame()
    if 'df_processed' not in st.session_state: st.session_state['df_processed'] = pd.DataFrame()
    if 'data_scaler' not in st.session_state: st.session_state['data_scaler'] = None
    if 'trained_model' not in st.session_state: st.session_state['trained_model'] = None


    # ... (TAB 1, 2, 3 giữ nguyên logic) ...

    # --- TAB 1: DỮ LIỆU GỐC ---
# --- TAB 1: DỮ LIỆU GỐC & TRỰC QUAN HOÁ ---
    with tab_data:
        st.header("1. Khám Phá & Trực Quan Hóa Dữ Liệu Thô (EDA)")
        df_raw = load_csv()

        if not df_raw.empty:
            st.session_state['df_raw'] = df_raw
            
            st.markdown("---")
            st.subheader("📊 1.5. Trực Quan Hóa Dữ Liệu")

            numeric_cols = df_raw.select_dtypes(include=['int64', 'float64']).columns.tolist()
            if not numeric_cols:
                st.warning("Không có cột số nào để vẽ biểu đồ.")
            else:
                # --- 1. Phân bố các cột số ---
                st.write("### 1️⃣ Phân bố dữ liệu (Histogram)")
                selected_col = st.selectbox("Chọn một cột để xem phân bố:", numeric_cols)
                fig, ax = plt.subplots(figsize=(8, 4))
                sns.histplot(df_raw[selected_col], kde=True, ax=ax, color='steelblue')
                ax.set_title(f"Phân bố giá trị của '{selected_col}'")
                st.pyplot(fig)

                # --- 2. Boxplot cho cột 'active_power' ---
                st.write("### 2️⃣ Boxplot - Kiểm tra giá trị ngoại lai của 'active_power'")
                if 'active_power' in df_raw.columns:
                    fig, ax = plt.subplots(figsize=(8, 4))
                    sns.boxplot(x=df_raw['active_power'], ax=ax, color='lightcoral')
                    ax.set_title("Boxplot của cột 'active_power' - Nhận diện ngoại lai")
                    st.pyplot(fig)
                else:
                    st.warning("⚠️ Không tìm thấy cột 'active_power' để vẽ Boxplot.")


                # --- 3. Ma trận tương quan ---
                st.write("### 3️⃣ Ma trận tương quan giữa các biến số")
                fig, ax = plt.subplots(figsize=(12, 8))
                corr = df_raw[numeric_cols].corr()
                sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax, fmt=".2f")
                ax.set_title("Ma Trận Tương Quan Giữa Các Biến")
                st.pyplot(fig)

                # --- 4. Xem dữ liệu thiếu ---
                st.write("### 4️⃣ Tình trạng dữ liệu thiếu (Missing values)")
                missing = df_raw.isnull().sum()
                missing = missing[missing > 0]
                if missing.empty:
                    st.success("✅ Không có giá trị thiếu trong dữ liệu.")
                else:
                    st.warning(f"⚠️ Có {len(missing)} cột chứa giá trị thiếu.")
                    st.dataframe(missing.to_frame("Số lượng thiếu"))
                    fig, ax = plt.subplots(figsize=(10, 4))
                    missing.plot(kind='bar', ax=ax, color='tomato')
                    ax.set_title("Số lượng giá trị thiếu theo cột")
                    st.pyplot(fig)

            # --- 5. Cho phép chọn cột Target nếu có ---
            st.markdown("---")
            st.write("### 🎯 1.6. Cột Mục Tiêu (Target)")
            possible_targets = [c for c in df_raw.columns if 'power' in c.lower() or 'target' in c.lower()]
            if possible_targets:
                target_col = st.selectbox("Chọn cột mục tiêu:", possible_targets)
                st.session_state['target_col'] = target_col
                st.success(f"Đã chọn cột mục tiêu: `{target_col}`")

                if target_col in numeric_cols:
                    fig, ax = plt.subplots(figsize=(8, 4))
                    sns.histplot(df_raw[target_col], kde=True, ax=ax, color='green')
                    ax.set_title(f"Phân bố của biến mục tiêu '{target_col}'")
                    st.pyplot(fig)
            else:
                st.info("⚙️ Không phát hiện được cột mục tiêu tự động (ví dụ: 'power' hoặc 'target').")

    # --- TAB 2: TIỀN XỬ LÝ ---
    with tab_preprocessing:
        st.header("2. Giảm Chiều và Làm Sạch Dữ Liệu")

        if st.session_state['df_raw'].empty:
            st.warning("⚠️ Vui lòng tải dữ liệu gốc ở Tab 1 trước.")
        else:
            df_raw = st.session_state['df_raw']
            st.info(f"Dữ liệu gốc sẵn sàng ({len(df_raw)} dòng).")

            if st.button("🚀 Bắt Đầu Tiền Xử Lý Dữ Liệu"):
                st.session_state['df_processed'] = pd.DataFrame() 
                st.session_state['data_scaler'] = None
                
                with st.spinner("Đang thực hiện giảm chiều, làm sạch và chuẩn hóa..."):
                    try:
                        df_processed, data_scaler = process_data(df_raw)
                        
                        if not df_processed.empty:
                            st.session_state['df_processed'] = df_processed
                            st.session_state['data_scaler'] = data_scaler
                            
                            st.success(f"✅ Tiền xử lý hoàn tất! Kích thước: {df_processed.shape[0]} dòng, {df_processed.shape[1]} cột.")
                            st.dataframe(df_processed.head())

                            st.markdown("---")
                            st.subheader("2.4. Trực Quan Hóa Dữ Liệu Sau Khi Xử Lý")

                            # --- 1️⃣ Heatmap Tương Quan ---
                            plot_correlation_heatmap(df_processed, "🔍 Ma Trận Tương Quan Sau Khi Xử Lý")

                            # --- 2️⃣ Histogram Phân Bố ---
                            st.subheader("📊 Phân Bố Các Đặc Trưng (Histogram)")
                            numeric_cols = df_processed.select_dtypes(include='number').columns
                            selected_cols = st.multiselect(
                                "Chọn các cột muốn xem phân bố:", 
                                numeric_cols.tolist(),
                                default=numeric_cols[:min(4, len(numeric_cols))].tolist()
                            )

                            for col in selected_cols:
                                fig, ax = plt.subplots()
                                sns.histplot(df_processed[col], kde=True, bins=30, ax=ax)
                                ax.set_title(f"Phân bố giá trị của '{col}'")
                                st.pyplot(fig)

                            
                            st.info(f"💡 Đối tượng Scaler ({type(data_scaler).__name__}) đã được lưu để sử dụng trong Dự đoán.")

                        else:
                            st.error("❌ Dữ liệu sau tiền xử lý bị rỗng. Vui lòng kiểm tra file gốc.")
                            
                    except Exception as e:
                        st.error(f"❌ Lỗi trong quá trình Tiền Xử Lý: {e}")

            elif st.session_state['df_processed'].empty:
                st.info("Bấm nút để bắt đầu Tiền Xử Lý.")

            elif 'df_processed' in st.session_state and not st.session_state['df_processed'].empty:
                st.success("✅ Dữ liệu đã được xử lý và sẵn sàng. Chuyển sang Tab 3 để Huấn luyện.")


            
    # --- TAB 3: HUẤN LUYỆN MÔ HÌNH ---
    with tab_modeling:
        st.header("3. Huấn Luyện và Đánh Giá Mô Hình")

        if st.session_state['df_processed'].empty:
            st.warning("⚠️ Vui lòng hoàn thành bước Tiền Xử Lý ở Tab 2.")
        else:
            # Cho người dùng chọn mô hình
            model_option = st.selectbox("Chọn mô hình để huấn luyện:", ["Random Forest", "Gradient Boosting"])

            # Nút train
            if st.button("🤖 Bắt Đầu Huấn Luyện Mô Hình"):
                df_final = st.session_state['df_processed']
                st.session_state['trained_model'] = None 

                with st.spinner(f"Đang huấn luyện và đánh giá mô hình {model_option}..."):
                    # Gọi train_and_evaluate với model_option
                    model, metrics = train_and_evaluate(df_final, model_option=model_option)

                    if model:
                        st.session_state['trained_model'] = model
                        st.success(f"✅ Mô hình {model_option} đã được huấn luyện thành công.")
                        
                        st.markdown("### Kết quả Đánh Giá Mô Hình")
                        st.json(metrics)
                    else:
                        st.error("❌ Không thể huấn luyện mô hình. Vui lòng kiểm tra lại dữ liệu.")

            # Nếu đã train rồi
            elif st.session_state['trained_model']:
                st.success("Mô hình đã được huấn luyện. Chuyển sang Tab 4 để Dự đoán.")


    # --- TAB 4: DỰ ĐOÁN ---
    with tab_predict:
        st.header("⚡ 4. Dự Đoán Điện Năng Tiêu Thụ")
        st.markdown("---")

        # Bắt buộc đã huấn luyện
        if st.session_state.get('trained_model') is None or st.session_state.get('data_scaler') is None:
            st.warning("⚠️ Vui lòng hoàn thành Huấn luyện (Tab 3) trước khi dự đoán.")
            st.stop()

        # Chọn phương thức nhập liệu
        st.subheader("4.1. Chọn Phương Thức Nhập Liệu")
        prediction_method = st.radio(
            "Bạn muốn nhập dữ liệu bằng cách nào?",
            ('Tải File CSV', 'Nhập Liệu Thủ Công', 'Tạo Mẫu Ngẫu Nhiên'),
            key="predict_method_selector",
            horizontal=True
        )

        df_new = pd.DataFrame()
        run_prediction = False

        # --- CSV ---
        if prediction_method == 'Tải File CSV':
            uploaded_predict = st.file_uploader("📄 Chọn file CSV cần dự đoán", type=["csv"], key="predict_upload")
            if uploaded_predict:
                df_new = load_csv_data(uploaded_predict)
                if st.button("🚀 Dự Đoán từ CSV"):
                    run_prediction = True

        # --- Nhập liệu thủ công (với giới hạn hợp lý) ---
        elif prediction_method == 'Nhập Liệu Thủ Công':
            st.info(f"Nhập giá trị cho {len(FEATURE_COLUMNS)}.")
            manual_data = {}
            with st.form("manual_predict_form"):
                cols = st.columns(3)
                for i, col_name in enumerate(FEATURE_COLUMNS):
                    c = cols[i % 3]
                    # Các giới hạn mặc định hợp lý (thay đổi nếu bạn muốn)
                    if col_name == 'power_factor':
                        val = c.number_input(col_name, min_value=0.0, max_value=1.0, value=0.95, step=0.01, format="%.2f", key=f"mi_{col_name}")
                    elif col_name == 'temp':
                        val = c.number_input(col_name, min_value=-30.0, max_value=60.0, value=28.0, key=f"mi_{col_name}")
                    elif col_name == 'pressure':
                        val = c.number_input(col_name, min_value=800.0, max_value=1200.0, value=1015.0, key=f"mi_{col_name}")
                    elif col_name == 'humidity':
                        val = c.number_input(col_name, min_value=0.0, max_value=100.0, value=70.0, key=f"mi_{col_name}")
                    elif col_name == 'speed':
                        val = c.number_input(col_name, min_value=0.0, max_value=50.0, value=2.0, key=f"mi_{col_name}")
                    elif col_name == 'year':
                        val = c.number_input(col_name, min_value=2000.0, max_value=2100.0, value=float(pd.Timestamp.now().year), step=1.0, key=f"mi_{col_name}")
                    elif col_name == 'month':
                        val = c.number_input(col_name, min_value=1.0, max_value=12.0, value=float(pd.Timestamp.now().month), step=1.0, key=f"mi_{col_name}")
                    elif col_name == 'day':
                        val = c.number_input(col_name, min_value=1.0, max_value=31.0, value=float(pd.Timestamp.now().day), step=1.0, key=f"mi_{col_name}")
                    elif col_name == 'hour':
                        val = c.number_input(col_name, min_value=0.0, max_value=23.0, value=12.0, step=1.0, key=f"mi_{col_name}")
                    elif col_name == 'day_of_week':
                        val = c.number_input(col_name, min_value=0.0, max_value=6.0, value=float(pd.Timestamp.now().dayofweek), step=1.0, key=f"mi_{col_name}")
                    elif col_name == 'week':
                        # Nếu bạn có trường week: giới hạn 1..4 (nếu cần)
                        val = c.number_input(col_name, min_value=1.0, max_value=4.0, value=1.0, step=1.0, key=f"mi_{col_name}")
                    else:
                        # Default generic numeric input
                        val = c.number_input(col_name, value=0.0, key=f"mi_{col_name}")
                    manual_data[col_name] = val

                if st.form_submit_button("🚀 Dự Đoán Mẫu Này"):
                    df_new = pd.DataFrame([manual_data])
                    # Đảm bảo các trường thời gian là int
                    for col in ['year', 'month', 'day', 'hour', 'day_of_week', 'week']:
                        if col in df_new.columns:
                            try:
                                df_new[col] = df_new[col].round(0).astype(int)
                            except Exception:
                                pass
                    run_prediction = True

        # --- Tạo ngẫu nhiên ---
        elif prediction_method == 'Tạo Mẫu Ngẫu Nhiên':
            num_samples = st.slider("Số lượng mẫu ngẫu nhiên:", 1, 50, 5)
            if st.button("🚀 Tạo & Dự Đoán"):
                df_new = create_random_data(num_samples)
                run_prediction = True

        # --- Thực hiện dự đoán ---
        if run_prediction and not df_new.empty:
            st.markdown("---")
            st.subheader("4.2. Kết Quả Dự Đoán")
            # Gọi hàm predict đã có (giữ nguyên)
            df_pred = predict(df_new, st.session_state['trained_model'], st.session_state['data_scaler'])
            st.success(f"✅ Dự đoán thành công {len(df_pred)} mẫu.")
            st.dataframe(df_pred)

            # Biểu đồ (nếu có cột target)
            if TARGET_COLUMN in df_pred.columns:
                st.subheader("4.3. Biểu Đồ Dự Đoán")
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.plot(df_pred[TARGET_COLUMN], marker='o', linestyle='-')
                ax.set_title("Công Suất Điện Dự Đoán")
                ax.set_xlabel("Mẫu")
                ax.set_ylabel("Công Suất (W)")
                st.pyplot(fig)

            # In CHI TIẾT tất cả đặc trưng cho mỗi mẫu (không chỉ 3 trường)
            st.subheader("4.4. Chi Tiết Mỗi Mẫu Dự Đoán")
            # Sắp xếp thứ tự hiển thị: thời gian trước, các đặc trưng, cuối cùng là target
            cols_display = list(df_pred.columns)
            if TARGET_COLUMN in cols_display:
                cols_display = [c for c in cols_display if c != TARGET_COLUMN] + [TARGET_COLUMN]

            for idx, row in df_pred.iterrows():
                # Thời gian dạng hh:mm:ss nếu có hour
                time_str = "N/A"
                if 'hour' in row and 'day' in row and 'month' in row and 'year' in row:
                    try:
                        time_str = f"{int(row['year'])}-{int(row['month']):02d}-{int(row['day']):02d} {int(row['hour']):02d}:00:00"
                    except Exception:
                        time_str = f"{int(row.get('hour',0)):02d}:00:00"
                elif 'hour' in row:
                    try:
                        time_str = f"{int(row['hour']):02d}:00:00"
                    except Exception:
                        time_str = "N/A"

                # Header cho mẫu
                st.markdown(f"### 🔹 Mẫu {idx + 1} — Thời gian: **{time_str}**")

                # Hiện tất cả cột theo dạng danh sách ngắn
                items = []
                for col in cols_display:
                    val = row[col]
                    if pd.isna(val):
                        display_val = "N/A"
                    else:
                        if col == TARGET_COLUMN:
                            display_val = f"⚡ **{val:.2f} W**"
                        elif isinstance(val, (int, float, np.floating, np.integer)):
                            # Hiển thị float với 2 chữ số thập phân
                            display_val = f"{val:.2f}"
                        else:
                            display_val = f"{val}"
                    # Icon nhỏ theo nhóm
                    if col in ('temp', 'humidity', 'pressure', 'speed', 'power_factor'):
                        icon = "🌡️" if col == 'temp' else ("💧" if col == 'humidity' else ("⚖️" if col=='pressure' else ("💨" if col=='speed' else "🔌")))
                    elif col in ('year','month','day','hour','day_of_week','week'):
                        icon = "🕒"
                    else:
                        icon = "🔹"
                    items.append(f"{icon} **{col}**: {display_val}")
                # In ra (dùng HTML break để dòng mới rõ ràng)
                st.markdown("<br>".join(items), unsafe_allow_html=True)
                st.markdown("---")

            # Tải kết quả
            st.subheader("4.5. Tải Kết Quả Dự Đoán")
            csv_data = df_pred.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Tải CSV", csv_data, "du_doan_cong_suat.csv", "text/csv")


# --- 5. CHẠY ỨNG DỤNG ---
if __name__ == "__main__":
    st.set_page_config(layout="wide", page_title="Đồ Án Dự Đoán Điện Năng")
    main_interface()