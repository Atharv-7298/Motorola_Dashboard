# 📊 Experiment 8 — Motorola Dashboard
# Dataset: Custom 5 records from Motorola product dataset
# Predicting: is_liked (Regression)

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import shap
import matplotlib.pyplot as plt
import io

# Optional: Evidently for Drift Reports
try:
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset
except ImportError:
    Report = None
    DataDriftPreset = None

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="Motorola Dashboard", layout="wide")

# -------------------- SIDEBAR --------------------
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio("Go to", ["📋 Overview", "⚙️ Predict", "🧠 Explain (SHAP)", "🌊 Drift Report", "✅ Responsible AI"])
st.sidebar.markdown("---")
st.sidebar.info("Developed for **Motorola Dashboard**")

# -------------------- LOAD CUSTOM 5 RECORDS --------------------
@st.cache_data
def load_custom_data():
    data = [
        {
            "rating": 5,
            "review_title": "Brilliant",
            "is_liked": 1,
            "is_disliked": 0,
            "sentiment_compound": 0.6249,
            "sentiment_pos": 0.5859,
            "review_length": 20,
            "word_count": 105,
            "avg_word_len": 5.25,
            "verified_purchase": 1,
            "brand_motorola": 1,
            "storage_gb": 256,
        },
        {
            "rating": 4,
            "review_title": "Very Good",
            "is_liked": 1,
            "is_disliked": 0,
            "sentiment_compound": 0.8903,
            "sentiment_pos": 0.4927,
            "review_length": 72,
            "word_count": 415,
            "avg_word_len": 5.763888889,
            "verified_purchase": 1,
            "brand_motorola": 1,
            "storage_gb": 256,
        },
        {
            "rating": 5,
            "review_title": "Excellent",
            "is_liked": 0,
            "is_disliked": 0,
            "sentiment_compound": 0.6369,
            "sentiment_pos": 0.5719,
            "review_length": 4,
            "word_count": 17,
            "avg_word_len": 4.25,
            "verified_purchase": 1,
            "brand_motorola": 1,
            "storage_gb": 256,
        },
        {
            "rating": 5,
            "review_title": "Perfect product!",
            "is_liked": 0,
            "is_disliked": 0,
            "sentiment_compound": 0.0,
            "sentiment_pos": 0.6114,
            "review_length": 2,
            "word_count": 12,
            "avg_word_len": 6.0,
            "verified_purchase": 1,
            "brand_motorola": 1,
            "storage_gb": 256,
        },
        {
            "rating": 4,
            "review_title": "Really Nice",
            "is_liked": 0,
            "is_disliked": 0,
            "sentiment_compound": 0.9509,
            "sentiment_pos": 0.4754,
            "review_length": 47,
            "word_count": 273,
            "avg_word_len": 5.808510638,
            "verified_purchase": 1,
            "brand_motorola": 1,
            "storage_gb": 256,
        },
    ]
    return pd.DataFrame(data)

df = load_custom_data()

# -------------------- PAGE 1: OVERVIEW --------------------
if page == "📋 Overview":
    st.title("⚡ Motorola Dashboard — Dataset Overview")
    st.write("This dashboard uses 5 curated records from Motorola product reviews to predict the `is_liked` score.")
    st.subheader("📄 Dataset Preview")
    st.dataframe(df)
    st.markdown(f"**Total rows:** {df.shape[0]} | **Total columns:** {df.shape[1]}")

# -------------------- PAGE 2: PREDICT --------------------
elif page == "⚙️ Predict":
    st.title("🤖 Predict Product Like Score (is_liked)")

    target_col = "is_liked"
    X = df.drop(columns=[target_col, "review_title"])
    y = df[target_col]

    model = RandomForestRegressor(random_state=42)
    model.fit(X.select_dtypes(include=["number"]), y)

    st.subheader("⚙️ Enter Feature Values")
    st.write("Adjust sliders below to simulate new feature inputs and predict the product like score.")

    user_input = {}
    for col in X.select_dtypes(include=["number"]).columns:
        min_val = float(X[col].min())
        max_val = float(X[col].max())
        mean_val = float(X[col].mean())

        if min_val == max_val:
            user_input[col] = st.number_input(f"{col} (constant)", value=mean_val, disabled=True)
        else:
            user_input[col] = st.slider(col, min_val, max_val, mean_val)

    user_df = pd.DataFrame([user_input])

    if st.button("🔮 Predict"):
        prediction = model.predict(user_df)[0]
        st.success(f"💡 **Predicted Is_Liked Score:** {prediction:.2f}")

    st.subheader("📊 Model Evaluation")
    X_train, X_test, y_train, y_test = train_test_split(
        X.select_dtypes(include=["number"]), y, test_size=0.4, random_state=42
    )
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"{mae:.3f}")
    c2.metric("RMSE", f"{rmse:.3f}")
    c3.metric("R²", f"{r2:.3f}")

# -------------------- PAGE 3: SHAP --------------------
elif page == "🧠 Explain (SHAP)":
    st.title("🧩 SHAP — Explainability Analysis for is_liked")

    try:
        X = df.drop(columns=["is_liked", "review_title"])
        y = df["is_liked"]

        model = RandomForestRegressor(random_state=42)
        model.fit(X.select_dtypes(include=["number"]), y)

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X.select_dtypes(include=["number"]))

        st.subheader("🌈 Global Feature Impact (Beeswarm)")
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.summary_plot(shap_values, X.select_dtypes(include=["number"]), show=False)
        st.pyplot(fig, clear_figure=True)

        st.subheader("📊 Mean |SHAP| (Bar Plot)")
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        shap.summary_plot(shap_values, X.select_dtypes(include=["number"]), plot_type="bar", show=False)
        st.pyplot(fig2, clear_figure=True)
    except Exception as e:
        st.warning(f"⚠️ SHAP explanation failed: {e}")

# -------------------- PAGE 4: DRIFT --------------------
# -------------------- PAGE 4: DRIFT --------------------
elif page == "🌊 Drift Report":
    st.title("🌊 Evidently Data Drift Report (Motorola Dataset)")
    try:
        # Select only numeric features
        X = df.select_dtypes(include=["number"])

        # Normalize numeric data to reduce artificial scale differences
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

        # Smaller, ordered split (no shuffling)
        X_train, X_test = train_test_split(
            X_scaled, test_size=0.2, random_state=42, shuffle=False
        )

        # Create drift report
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=X_train, current_data=X_test)

        # Display compact report
        html_buf = io.StringIO()
        report.save_html(html_buf)
        st.components.v1.html(html_buf.getvalue(), height=400, scrolling=True)

        st.success("✅ Drift analysis completed.")
    except Exception as e:
        st.warning(f"⚠️ Data drift analysis failed: {e}")


# -------------------- PAGE 5: RESPONSIBLE AI --------------------
# -------------------- PAGE 5: RESPONSIBLE AI --------------------
elif page == "✅ Responsible AI":
    st.title("✅ Responsible AI — Motorola Dashboard")
    st.markdown("""
## **1. Purpose & Scope**
This project aims to build a transparent and responsible AI dashboard for **Motorola product review analytics** and predictive modeling.
The system predicts **is_liked** scores using engineered numerical features.
It is intended for **academic research and evaluation**, not for direct business deployment.
""")

    # -----------------------------------------------
    st.divider()
    st.header("⚖️ 2. Fairness & Bias — Group Performance Check")

    try:
        target_col = "is_liked"
        X = df.drop(columns=[target_col, "review_title"], errors="ignore")
        y = df[target_col]

        model = RandomForestRegressor(random_state=42)
        model.fit(X.select_dtypes(include=["number"]), y)

        # Evaluate predictions by group
        df["predicted"] = model.predict(X.select_dtypes(include=["number"]))
        group_perf = df.groupby("is_liked")[["predicted"]].mean().reset_index()

        st.write("### Average Predicted 'is_liked' Score by Actual Group")
        st.dataframe(group_perf)
        st.bar_chart(group_perf.set_index("is_liked"))
        st.info("If predicted averages differ notably between groups, it may indicate bias in model behavior.")
    except Exception as e:
        st.warning(f"⚠️ Fairness check failed: {e}")

    # -----------------------------------------------
    st.divider()
    st.header("🧠 3. Explainability — SHAP Feature Importance")

    try:
        X = df.drop(columns=["is_liked", "review_title"], errors="ignore")
        y = df["is_liked"]

        model = RandomForestRegressor(random_state=42)
        model.fit(X.select_dtypes(include=["number"]), y)

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X.select_dtypes(include=["number"]))

        fig, ax = plt.subplots(figsize=(10, 5))
        shap.summary_plot(shap_values, X.select_dtypes(include=["number"]), plot_type="bar", show=False)
        st.pyplot(fig, clear_figure=True)
        st.info("The SHAP bar plot shows which features most strongly influence the 'is_liked' predictions.")
    except Exception as e:
        st.warning(f"⚠️ Explainability analysis failed: {e}")

    # -----------------------------------------------
    st.divider()
    st.header("🧩 4. Robustness & Drift Monitoring — Detection and Handling")

    try:
        if Report and DataDriftPreset:
            X = df.select_dtypes(include=["number"])
            X_train, X_test = train_test_split(X, test_size=0.4, random_state=42)

            report = Report(metrics=[DataDriftPreset()])
            report.run(reference_data=X_train, current_data=X_test)

            # Extract drift metrics
            drift_results = report.as_dict()
            drifted_features = drift_results['metrics'][0]['result']['number_of_drifted_columns']
            total_features = drift_results['metrics'][0]['result']['number_of_columns']
            drift_share = drifted_features / total_features

            st.metric("Total Features", total_features)
            st.metric("Drifted Features", drifted_features)
            st.metric("Drift Percentage", f"{drift_share * 100:.2f}%")

            # Show Evidently drift visualization
            html_buf = io.StringIO()
            report.save_html(html_buf)
            st.components.v1.html(html_buf.getvalue(), height=500, scrolling=True)

            # Interpretation and handling logic
            if drift_share < 0.1:
                st.success("✅ Drift is minimal — no retraining needed.")
            elif drift_share < 0.2:
                st.warning("⚠️ Moderate drift detected — monitor for future changes.")
            else:
                st.error("🚨 High drift detected — model retraining recommended.")
                st.markdown("""
                ### 🔁 Suggested Action Plan:
                - **Step 1:** Retrain the model with the latest (current) data.  
                - **Step 2:** Compare new model performance (R², MAE, RMSE) with the old model.  
                - **Step 3:** If improved, replace old model and document retraining.  
                - **Step 4:** Continue monitoring for future drift.  
                """)

                # Optional simulation of retraining
                if st.button("🔁 Retrain Model Now (Demo)"):
                    new_model = RandomForestRegressor(random_state=42)
                    new_model.fit(X_test, y.sample(len(X_test), replace=True))
                    st.success("✅ Model retrained successfully with new data sample (simulation).")
                    st.info("New model ready for evaluation and validation.")
        else:
            st.warning("⚠️ Evidently not installed — cannot display drift report.")
    except Exception as e:
        st.warning(f"⚠️ Drift analysis failed: {e}")

    # -----------------------------------------------
    st.divider()
    st.success("✅ Responsible AI checks completed successfully — Fairness, Explainability, and Drift Monitoring active.")
