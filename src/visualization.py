import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

def correlation_heatmap(df):
    """Vẽ heatmap tương quan"""
    st.subheader("🔍 Ma trận tương quan giữa các biến")
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

def compare_prediction(y_true, y_pred):
    """Biểu đồ so sánh giá trị thực tế và dự đoán"""
    st.subheader("📈 So sánh giá trị thực tế và dự đoán")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(y_true.values[:100], label="Thực tế", color="blue")
    ax.plot(y_pred[:100], label="Dự đoán", color="orange")
    ax.legend()
    st.pyplot(fig)
