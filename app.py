import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from fpdf import FPDF
import io

st.set_page_config(page_title="Liver Cirrhosis AI Dashboard", layout="wide")

st.title("Liver Cirrhosis Risk Prediction System")
st.markdown("AI-Based Clinical Risk Assessment Dashboard")

model = joblib.load("models/trained_model.pkl")

# --------------------------
# Reference Table
# --------------------------
st.markdown("---")
st.subheader("Normal Medical Reference Ranges")

ref_df = pd.DataFrame({
    "Parameter": ["Total Bilirubin", "Direct Bilirubin", "Albumin",
                  "SGPT", "SGOT", "Alkaline Phosphatase"],
    "Normal Range": ["0.1–1.2", "0.0–0.3", "3.4–5.4",
                     "7–56", "10–40", "44–147"]
})

st.table(ref_df)

# --------------------------
# Sidebar Inputs
# --------------------------
st.sidebar.header("Enter Patient Details")

age = st.sidebar.number_input("Age", 1, 100, 40)
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
tot_bilirubin = st.sidebar.number_input("Total Bilirubin", 0.0, 20.0, 1.0)
direct_bilirubin = st.sidebar.number_input("Direct Bilirubin", 0.0, 10.0, 0.3)
tot_proteins = st.sidebar.number_input("Total Proteins", 0.0, 10.0, 6.0)
albumin = st.sidebar.number_input("Albumin", 0.0, 10.0, 3.0)
ag_ratio = st.sidebar.number_input("A/G Ratio", 0.0, 5.0, 1.0)
sgpt = st.sidebar.number_input("SGPT", 0, 500, 30)
sgot = st.sidebar.number_input("SGOT", 0, 500, 30)
alkphos = st.sidebar.number_input("Alkaline Phosphatase", 0, 500, 200)

gender = 1 if gender == "Male" else 0

# --------------------------
# Explanation Function
# --------------------------
def health_explanation(prob):
    if prob < 0.30:
        return "You are in SAFE ZONE. Maintain healthy lifestyle and regular monitoring."
    elif prob < 0.60:
        return "You are in MODERATE RISK zone. Consider medical evaluation and lifestyle adjustments."
    else:
        return "You are in HIGH RISK zone. Immediate medical consultation is recommended."

# --------------------------
# Parameter Feedback
# --------------------------
def parameter_feedback():
    messages = []

    if tot_bilirubin > 1.2:
        messages.append("Elevated Total Bilirubin may indicate liver dysfunction.")
    if albumin < 3.4:
        messages.append("Low Albumin levels may indicate reduced liver protein synthesis.")
    if sgpt > 56:
        messages.append("High SGPT suggests liver inflammation.")
    if sgot > 40:
        messages.append("High SGOT indicates possible liver cell damage.")
    if alkphos > 147:
        messages.append("Elevated Alkaline Phosphatase may indicate bile duct obstruction.")

    return messages

# --------------------------
# PDF Generator (FIXED)
# --------------------------
def create_pdf(result_text, prob):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)

    pdf.cell(200, 10, txt="Liver Risk Assessment Report", ln=True, align="C")
    pdf.ln(10)

    pdf.cell(200, 10, txt=f"Prediction: {result_text}", ln=True)
    pdf.cell(200, 10, txt=f"Risk Probability: {round(prob*100,2)}%", ln=True)

    pdf.ln(10)
    pdf.multi_cell(0, 8, txt=health_explanation(prob))

    pdf_output = pdf.output(dest="S").encode("latin1")
    return pdf_output

# --------------------------
# Prediction Section
# --------------------------
if st.sidebar.button("Analyze Health Risk"):

    input_data = np.array([[age, gender, tot_bilirubin, direct_bilirubin,
                            tot_proteins, albumin, ag_ratio,
                            sgpt, sgot, alkphos]])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.markdown("---")
    st.subheader("Prediction Result")

    if prediction == 1:
        result_text = "High Risk of Liver Disease"
        st.error(result_text)
    else:
        result_text = "Low Risk of Liver Disease"
        st.success(result_text)

    st.write(f"Risk Probability: {round(probability*100,2)}%")

    # --------------------------
    # Circular Gauge
    # --------------------------
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability*100,
        title={'text': "Liver Disease Risk (%)"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "black"},
            'steps': [
                {'range': [0, 30], 'color': "green"},
                {'range': [30, 60], 'color': "yellow"},
                {'range': [60, 100], 'color': "red"}
            ],
        }
    ))

    st.plotly_chart(fig, use_container_width=True)

    # --------------------------
    # Explanation
    # --------------------------
    st.subheader("Clinical Interpretation")
    st.info(health_explanation(probability))

    # --------------------------
    # Parameter Insights
    # --------------------------
    st.subheader("Parameter-Based Insights")

    insights = parameter_feedback()
    if insights:
        for msg in insights:
            st.warning(msg)
    else:
        st.success("All key liver indicators are within normal clinical range.")

    # --------------------------
    # Recommendation
    # --------------------------
    st.subheader("Medical Recommendation")

    if probability > 0.60:
        st.error("Consult a Hepatologist immediately.")
    elif probability > 0.30:
        st.warning("Schedule liver function test within 1-2 weeks.")
    else:
        st.success("Maintain balanced diet and periodic health checkups.")

    # --------------------------
    # PDF Download
    # --------------------------
    pdf_bytes = create_pdf(result_text, probability)

    st.download_button(
        label="Download Medical Report (PDF)",
        data=pdf_bytes,
        file_name="Liver_Disease_Report.pdf",
        mime="application/pdf"
    )