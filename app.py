import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="CGPA → Package Predictor",
    page_icon="🎓",
    layout="wide"
)

# ---------------- Load Model ----------------
model = joblib.load("regression_model.joblib")

# ---------------- Title ----------------
st.markdown(
    """
    <h1 style='text-align: center; color: #4CAF50;'>
    🎓 CGPA to Package Predictor
    </h1>
    <p style='text-align: center; font-size:18px;'>
    Predict your placement package using Machine Learning 🚀
    </p>
    """,
    unsafe_allow_html=True
)

# ---------------- Sidebar ----------------
st.sidebar.header("🎛 Control Panel")
cgpa = st.sidebar.slider(
    "📌 Select your CGPA",
    0.0, 10.0, 7.5, 0.1
)

st.sidebar.info("Move the slider and see results instantly 👀")

# ---------------- Tabs ----------------
tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📊 Visualization", "ℹ️ About"])

# ================= TAB 1 =================
with tab1:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📘 Your Academic Score")
        st.metric("CGPA", f"{cgpa}")

    with col2:
        st.subheader("💼 Expected Package")

        with st.spinner("Predicting your future... 🔮"):
            cgpa_input = np.array([[cgpa]])
            prediction = model.predict(cgpa_input)
            result = prediction.item()

        st.metric(
            label="Package (LPA)",
            value=f"{result:.2f}"
        )

        # Dynamic message
        if cgpa >= 8:
            st.success("🔥 Excellent CGPA! Great placement potential.")
        elif cgpa >= 6:
            st.warning("🙂 Good CGPA! Upskill to boost package.")
        else:
            st.error("⚠️ Low CGPA. Focus on skills & projects.")

# ================= TAB 2 =================
with tab2:
    st.subheader("📈 CGPA vs Package Curve")

    cgpa_range = np.linspace(0, 10, 50).reshape(-1, 1)
    package_preds = model.predict(cgpa_range)

    chart_df = pd.DataFrame({
        "CGPA": cgpa_range.flatten(),
        "Package (LPA)": package_preds.flatten()
    })

    st.line_chart(chart_df, x="CGPA", y="Package (LPA)")

    highlight_df = pd.DataFrame({
        "CGPA": [cgpa],
        "Package (LPA)": [result]
    })

    st.scatter_chart(highlight_df, x="CGPA", y="Package (LPA)")

# ================= TAB 3 =================
with tab3:
    st.subheader("ℹ️ About This App")

    st.markdown(
        """
        **🔹 Model Used:** Linear Regression  
        **🔹 Input:** CGPA  
        **🔹 Output:** Expected Package (LPA)  

        💡 *Note:* This is a prediction based on historical data.  
        Actual placements depend on skills, interviews, and company.
        """
    )

    st.progress(int(cgpa * 10))

# ---------------- Footer ----------------
st.markdown(
    "<hr><p style='text-align:center;'>Built with ❤️ using Streamlit & ML</p>",
    unsafe_allow_html=True
)
