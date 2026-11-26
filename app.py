import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Risk Predictor", layout="wide")

model = joblib.load("models/best_model.pkl")
with open("models/metrics.json", "r") as f:
    metrics = json.load(f)
df = pd.read_csv("data/german_credit.csv")

opts = metrics["category_options"]

# readable labels for dataset values
label_map = {
    "<0": "Overdrawn (< 0)",
    "0<=X<200": "Low Balance (0 - 200)",
    ">=200": "Healthy Balance (>= 200)",
    "no checking": "No Checking Account",
    "<100": "Low Savings (< 100)",
    "100<=X<500": "Moderate Savings (100 - 500)",
    "500<=X<1000": "Good Savings (500 - 1000)",
    ">=1000": "High Savings (>= 1000)",
    "no known savings": "No Savings Account",
    "unemployed": "Unemployed",
    "<1": "Less than 1 year",
    "1<=X<4": "1 - 4 years",
    "4<=X<7": "4 - 7 years",
    ">=7": "7+ years",
}

def format_label(val):
    return label_map.get(val, val.replace("_", " ").replace("/", " / ").title())

st.title("Credit Risk & Loan Default Prediction")
st.caption(f"Dataset: {metrics['dataset_name']} ({metrics['total_records']} records) | Model: {metrics['best_model']}")

tab1, tab2, tab3 = st.tabs(["Risk Prediction", "Model Evaluation", "Dataset"])

with tab1:
    st.subheader("Applicant Details")
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=75, value=32)
        credit_amount = st.number_input("Loan Amount", min_value=250, max_value=20000, value=3500, step=250)
        duration = st.slider("Loan Duration (Months)", min_value=4, max_value=72, value=24)
        existing_credits = st.number_input("Existing Active Credits", min_value=1, max_value=4, value=1)
        purpose = st.selectbox("Loan Purpose", opts["purpose"], format_func=format_label)

    with col2:
        checking_status = st.selectbox("Checking Account Status", opts["checking_status"], format_func=format_label)
        savings_status = st.selectbox("Savings Account Status", opts["savings_status"], format_func=format_label)
        credit_history = st.selectbox("Credit History", opts["credit_history"], format_func=format_label)
        employment = st.selectbox("Employment Duration", opts["employment"], format_func=format_label)

    if st.button("Check Default Risk", type="primary", use_container_width=True):
        row = pd.DataFrame([{
            "age": age,
            "credit_amount": credit_amount,
            "duration": duration,
            "existing_credits": existing_credits,
            "checking_status": checking_status,
            "credit_history": credit_history,
            "purpose": purpose,
            "savings_status": savings_status,
            "employment": employment,
        }])

        pred = model.predict(row)[0]
        prob = model.predict_proba(row)[0][1] * 100

        st.divider()
        left, right = st.columns([2, 1])

        with left:
            if pred == 1:
                st.error(f"High Default Risk - Recommend Rejection / Review ({prob:.1f}% risk)")
            else:
                st.success(f"Low Default Risk - Safe to Approve ({prob:.1f}% risk)")
            st.progress(int(min(max(prob, 0), 100)), text=f"Default Probability: {prob:.1f}%")

        with right:
            st.metric("Approx. Monthly Payment", f"{credit_amount / duration:.0f} / mo")
            tier = "High" if prob >= 50 else ("Moderate" if prob >= 30 else "Low")
            st.metric("Risk Level", tier)

        st.subheader("Key Factors")
        notes = []
        if checking_status in ["<0", "0<=X<200"]:
            notes.append("- Low or overdrawn checking account balance.")
        if duration > 36:
            notes.append(f"- Long repayment duration ({duration} months).")
        if credit_amount > 8000:
            notes.append(f"- High loan amount ({credit_amount:,}).")
        if savings_status in ["<100", "no known savings"]:
            notes.append("- Low or no savings balance.")
        if not notes:
            notes.append("- Stable profile with manageable loan amount and duration.")

        for n in notes:
            st.write(n)

with tab2:
    st.subheader("Performance Summary")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best Model", metrics["best_model"])
    k2.metric("Test ROC-AUC", f"{metrics['best_roc_auc']}%")
    k3.metric("Test Accuracy", f"{metrics['best_accuracy']}%")
    k4.metric("Total Records", metrics["total_records"])

    st.subheader("Algorithm Comparison (80/20 Split & 5-Fold CV)")
    comp_df = pd.DataFrame(metrics["model_results"]).T
    comp_df.columns = ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1-Score (%)", "Test ROC-AUC (%)", "5-Fold CV ROC-AUC (%)"]
    st.dataframe(comp_df, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.image("plots/model_comparison.png", use_container_width=True)
        st.image("plots/target_distribution.png", use_container_width=True)
    with c2:
        st.image("plots/roc_curve.png", use_container_width=True)
        st.image("plots/confusion_matrix.png", use_container_width=True)

with tab3:
    st.subheader("UCI Statlog German Credit Dataset")
    st.write(f"Sample rows from `data/german_credit.csv` ({metrics['total_records']} records, {metrics['default_rate_pct']}% default rate).")
    st.dataframe(df.head(50), use_container_width=True)