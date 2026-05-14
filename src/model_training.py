# ===============================================
# 📦 FILE: src/model_training.py
# ===============================================

import pandas as pd
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
import pickle
import os

# --- Import feature_engineering ---
try:
    from src.feature_engineering import process_data
except ImportError:
    st.error("❌ Không tìm thấy module feature_engineering.py")

# --- Import các hằng số ---
try:
    from src.constant import TARGET_COLUMN, RANDOM_STATE, TEST_SIZE
except ImportError:
    TARGET_COLUMN = 'active_power'
    RANDOM_STATE = 42
    TEST_SIZE = 0.2

# ======================================================
# 🧩 HÀM TIỆN ÍCH LƯU MÔ HÌNH
# ======================================================
def save_model(model, scaler=None, file_path: str = "model/model.pkl"):
    """Lưu mô hình xuống file .pkl (có thể kèm scaler)"""
    model_dir = os.path.dirname(file_path)
    if model_dir and not os.path.exists(model_dir):
        os.makedirs(model_dir)
        st.info(f"📂 Đã tạo thư mục: {model_dir}")
    try:
        data_to_save = {'model': model}
        if scaler is not None:
            data_to_save['scaler'] = scaler
        with open(file_path, 'wb') as file:
            pickle.dump(data_to_save, file)
        st.success(f"💾 Mô hình đã được lưu thành công tại: `{file_path}`")
    except Exception as e:
        st.error(f"❌ Lỗi khi lưu mô hình: {e}")

# ======================================================
# 🧠 HÀM HUẤN LUYỆN & ĐÁNH GIÁ
# ======================================================
def train_and_evaluate(data: pd.DataFrame, model_option="Random Forest"):
    """
    Huấn luyện và đánh giá mô hình Random Forest hoặc Gradient Boosting.
    model_option: "Random Forest" hoặc "Gradient Boosting"
    """
    st.markdown("---")
    st.header(f"3. Huấn Luyện & Đánh Giá Mô Hình ({model_option})")

    if data.empty:
        st.error("⚠️ Dữ liệu đầu vào rỗng. Không thể huấn luyện mô hình.")
        return None, None

    # --- Tiền xử lý & Feature Engineering ---
    df_processed, scaler = process_data(data)
    if df_processed.empty:
        st.error("⚠️ Dữ liệu sau khi tiền xử lý rỗng.")
        return None, None

    X = df_processed.drop(columns=[TARGET_COLUMN])
    y = df_processed[TARGET_COLUMN]

    # --- Chia tập dữ liệu ---
    st.subheader("3.1. Chia Tập Dữ Liệu")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    col1, col2 = st.columns(2)
    with col1:
        st.info(f"🧩 Train set: {len(X_train):,} dòng")
    with col2:
        st.info(f"🧪 Test set: {len(X_test):,} dòng")

    # --- Huấn luyện ---
    st.subheader("3.2. Huấn Luyện Mô Hình")
    with st.spinner(f"⏳ Đang huấn luyện {model_option}..."):
        if model_option == "Random Forest":
            model = RandomForestRegressor(
                n_estimators=500,
                max_depth=20,
                min_samples_split=2,
                min_samples_leaf=1,
                max_features='sqrt',
                bootstrap=True,
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
            model_file = "model/model_forest_random.pkl"
            model.fit(X_train, y_train)
            save_model(model, scaler=scaler, file_path=model_file)


        elif model_option == "Gradient Boosting":
            model_file = "model/model_gradient_boosting.pkl"

            # =========================================================
            # 1) NẾU ĐÃ CÓ MODEL → LOAD, KHÔNG TRAIN LẠI
            # =========================================================
            if os.path.exists(model_file):
                try:
                    with open(model_file, "rb") as f:
                        saved = pickle.load(f)
                        model = saved["model"]
                        scaler = saved.get("scaler", scaler)

                    st.success("✨ Đã load mô hình Gradient Boosting từ file — KHÔNG cần huấn luyện lại.")

                except Exception as e:
                    st.warning(f"⚠ Không thể load model cũ, sẽ train lại. Lỗi: {e}")
                    model = None
            else:
                model = None

            # =========================================================
            # 2) NẾU CHƯA CÓ MODEL → TRAIN RỒI LƯU
            # =========================================================
            if model is None:
                st.info("🔄 Đang huấn luyện mô hình Gradient Boosting (lần đầu)...")

                # Bạn muốn giữ nguyên param tuning → giữ nguyên
                param_grid = {
                    'n_estimators': [500, 700, 1000],
                    'learning_rate': [0.03, 0.05, 0.07, 0.1],
                    'max_depth': [3, 4, 5],
                    'subsample': [0.8, 1.0],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                }

                gbr = GradientBoostingRegressor(random_state=RANDOM_STATE)

                grid_search = GridSearchCV(
                    gbr, param_grid,
                    scoring="neg_mean_squared_error",
                    cv=3, n_jobs=-1, verbose=0
                )
                grid_search.fit(X_train, y_train)

                model = grid_search.best_estimator_

                st.success("🎯 Huấn luyện Gradient Boosting hoàn tất!")
                st.info(f"📌 Best Params: {grid_search.best_params_}")

                # Lưu lại model & scaler
                save_model(model, scaler=scaler, file_path=model_file)
                st.success("💾 Mô hình Gradient Boosting đã được lưu lại.")



    # --- Đánh giá hiệu suất ---
    st.subheader("3.3. Đánh Giá Hiệu Suất")
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

    metrics_col1, metrics_col2, metrics_col3, metrics_col4 = st.columns(4)
    metrics_col1.metric("MSE", f"{mse:,.2f}")
    metrics_col2.metric("RMSE", f"{rmse:,.2f}")
    metrics_col3.metric("R² Score", f"{r2:.4f}")
    metrics_col4.metric("MAPE (%)", f"{mape:.2f}%")

    st.markdown("""
    **💡 Giải thích các metric hồi quy:**
    - **MSE:** Sai số bình phương.
    - **RMSE:** Căn bậc 2 của MSE (Sai số thực tế).
    - **R² Score:** accuraccy độ chính xác của mô hình.
    - **MAPE:** Sai số theo %.
    """)

    # --- Feature importance ---
    st.markdown("---")
    st.subheader("3.4. Biểu đồ Tầm quan trọng của Đặc trưng")
    if hasattr(model, "feature_importances_"):
        feature_importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=True)
        st.bar_chart(feature_importance)
        st.write("🔎 **Top 10 đặc trưng quan trọng nhất:**")
        st.dataframe(feature_importance.sort_values(ascending=False).head(10))

    # --- Histogram lỗi ---
    st.markdown("---")
    st.subheader("3.5. Phân phối Sai số Dự đoán")
    errors = y_test - y_pred
    fig_err, ax_err = plt.subplots()
    ax_err.hist(errors, bins=30)
    ax_err.set_title("Phân phối Sai số Dự đoán (y_test - y_pred)")
    ax_err.set_xlabel("Sai số")
    ax_err.set_ylabel("Tần suất")
    st.pyplot(fig_err)

    # --- Bảng Predicted vs Actual ---
    st.markdown("---")
    st.subheader("3.6. Bảng Predicted vs Actual")
    comparison_df = pd.DataFrame({
        "Thực tế": y_test,
        "Dự đoán": y_pred,
        "Sai số": y_test - y_pred,
        "Sai số tuyệt đối": abs(y_test - y_pred)
    }).sort_values(by="Sai số tuyệt đối", ascending=False)
    st.dataframe(comparison_df.head(20))

    # --- Scatter Plot ---
    st.markdown("---")
    st.subheader("3.7. Scatter Plot: Thực tế vs Dự đoán")
    fig_scatter, ax_scatter = plt.subplots()
    ax_scatter.scatter(y_test, y_pred, alpha=0.6)
    ax_scatter.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    ax_scatter.set_xlabel("Thực tế")
    ax_scatter.set_ylabel("Dự đoán")
    ax_scatter.set_title(f"Scatter Plot: Thực tế vs Dự đoán ({model_option})")
    st.pyplot(fig_scatter)

    # --- Lưu mô hình ---
    st.markdown("---")
    st.subheader("3.8. Lưu Mô hình")
    st.info("💾 Mô hình đã được lưu ở bước huấn luyện hoặc đã load từ file .pkl.")

    # Nhận xét R²
    if r2 >= 0.9:
        st.balloons()
        st.success(f"🌟 R² Score = {r2:.4f} → Mô hình hoạt động rất mạnh!")
    elif r2 >= 0.8:
        st.info(f"👍 R² Score = {r2:.4f} → Mô hình khá ổn, sai số thấp.")
    else:
        st.warning(f"⚠️ R² Score = {r2:.4f} → Cần cải thiện thêm feature engineering hoặc tuning model.")

    return model, {
        'MSE': mse,
        'RMSE': rmse,
        'R2_Score': r2,
        'MAPE': mape
    }
