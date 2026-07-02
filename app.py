import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import plotly.express as px
from PIL import Image
import sys
import shap

# Set page config at the very top
st.set_page_config(page_title='Credit Scoring Model', page_icon='💳', layout='wide')

# Paths
ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
DATA_DIR = ROOT_DIR / "data"

# Import feature engineering logic
sys.path.append(str(ROOT_DIR / "src"))
try:
    from feature_engineering import engineer_features
except ImportError:
    st.error("Could not import engineer_features from src.feature_engineering")

# -----------------------------------------------------------------------------
# Pre-load resources
# -----------------------------------------------------------------------------
@st.cache_resource
def load_models():
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")
    model = joblib.load(MODELS_DIR / "random_forest_tuned.pkl")
    return preprocessor, model

try:
    preprocessor, rf_model = load_models()
except Exception as e:
    preprocessor, rf_model = None, None
    st.sidebar.warning(f"Failed to load models: {e}. Did you run src/tune.py?")

# -----------------------------------------------------------------------------
# Tabs Setup
# -----------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["📊 Model Performance", "🔮 Live Prediction", "📋 About"])

# =============================================================================
# Tab 1: Model Performance
# =============================================================================
with tab1:
    st.header("📊 Model Performance")
    
    # Static metrics based on the evaluation output
    metrics_data = {
        "Model": ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"],
        "Accuracy": [0.7150, 0.6900, 0.7600, 0.7450],
        "Precision": [0.8487, 0.8305, 0.8108, 0.7900], 
        "Recall": [0.7214, 0.7000, 0.8571, 0.8400],
        "F1": [0.7799, 0.7597, 0.8333, 0.8223],
        "ROC-AUC": [0.7615, 0.7054, 0.7978, 0.7754]
    }
    df_metrics = pd.DataFrame(metrics_data)
    
    st.markdown("### Final Evaluation Metrics (Test Set)")
    st.dataframe(
        df_metrics.style.highlight_max(
            subset=['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC'], 
            color='rgba(79, 70, 229, 0.2)'
        ),
        use_container_width=True
    )
    
    st.markdown("### Evaluation Plots")
    
    # Display ROC Curves
    try:
        st.image(Image.open(REPORTS_DIR / "roc_curves.png"), caption="ROC Curves", use_container_width=True)
    except FileNotFoundError:
        st.info("roc_curves.png not found in reports/")
        
    col1, col2 = st.columns(2)
    with col1:
        try:
            st.image(Image.open(REPORTS_DIR / "confusion_matrices.png"), caption="Confusion Matrices", use_container_width=True)
        except FileNotFoundError:
            st.info("confusion_matrices.png not found")
    with col2:
        try:
            st.image(Image.open(REPORTS_DIR / "feature_importance.png"), caption="Feature Importances (Random Forest)", use_container_width=True)
        except FileNotFoundError:
            st.info("feature_importance.png not found")


# =============================================================================
# Tab 2: Live Prediction
# =============================================================================
with tab2:
    st.header("🔮 Live Prediction")
    st.markdown("Enter applicant details to predict credit risk using the **Tuned Random Forest Model**.")
    
    with st.form("prediction_form"):
        st.subheader("Applicant Information")
        applicant_name = st.text_input("Applicant Name")
        
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.slider("Age", 18, 70, 30)
            monthly_income = st.slider("Monthly Income (₹)", 10000, 500000, 50000, step=5000)
            employment = st.selectbox("Employment Status", ["Unemployed", "Less than 1 year", "1-4 years", "4-7 years", "7+ years"])
            savings = st.selectbox("Savings", ["No savings", "Less than ₹10,000", "₹10,000-₹50,000", "₹50,000-₹1,00,000", "Over ₹1,00,000"])
            checking = st.selectbox("Checking Account", ["No account", "Overdrawn", "Low balance", "Healthy balance"])
            
        with col2:
            loan_amount_inr = st.slider("Loan Amount (₹)", 10000, 2000000, 200000, step=10000)
            duration = st.slider("Loan Duration (months)", 6, 72, 24)
            credit_history = st.selectbox("Credit History", ["No credits taken", "All paid on time", "Existing credits paid", "Past delays", "Critical/other credits"])
            purpose = st.selectbox("Purpose", ["Car (new)", "Car (used)", "Furniture", "Electronics", "Education", "Business", "Other"])
            housing = st.selectbox("Housing", ["Renting", "Own home", "Free housing"])
            
        submit_button = st.form_submit_button(label="🔮 Predict Risk")

    if submit_button:
        if preprocessor is None or rf_model is None:
            st.error("Models are not loaded. Ensure tuning has finished and models/ directory exists.")
        else:
            # Map human-friendly inputs to expected codes
            emp_map = {"Unemployed": "A71", "Less than 1 year": "A72", "1-4 years": "A73", "4-7 years": "A74", "7+ years": "A75"}
            savings_map = {"No savings": "A65", "Less than ₹10,000": "A61", "₹10,000-₹50,000": "A62", "₹50,000-₹1,00,000": "A63", "Over ₹1,00,000": "A64"}
            checking_map = {"No account": "A14", "Overdrawn": "A11", "Low balance": "A12", "Healthy balance": "A13"}
            hist_map = {"No credits taken": "A30", "All paid on time": "A31", "Existing credits paid": "A32", "Past delays": "A33", "Critical/other credits": "A34"}
            purpose_map = {"Car (new)": "A40", "Car (used)": "A41", "Furniture": "A42", "Electronics": "A43", "Education": "A50", "Business": "A46", "Other": "A49"}
            housing_map = {"Renting": "A151", "Own home": "A152", "Free housing": "A153"}
            
            # Convert INR to DM equivalent as model was trained on DM
            amount_dm = loan_amount_inr / 50.0
            
            applicant = {
                "checking_account": checking_map[checking],
                "duration": duration,
                "credit_history": hist_map[credit_history],
                "purpose": purpose_map[purpose],
                "credit_amount": amount_dm,
                "savings_account": savings_map[savings],
                "employment": emp_map[employment],
                "installment_rate": 2,          # Default sensible hardcode
                "personal_status": "A93",       # Default (Single Male)
                "other_debtors": "A101",        # Default (None)
                "residence_since": 2,           # Default
                "property": "A121",             # Default (Real estate)
                "age": age,
                "other_installments": "A143",   # Default (None)
                "housing": housing_map[housing],
                "existing_credits": 1,          # Default
                "job": "A173",                  # Default (Skilled)
                "liable_people": 1,             # Default
                "telephone": "A192",            # Default (Yes)
                "foreign_worker": "A201"        # Default (Yes)
            }
            
            df = pd.DataFrame([applicant])
            
            LOG_COLS = ["duration", "credit_amount", "age", "existing_credits", "liable_people"]
            df_eng = engineer_features(df, log_cols=LOG_COLS)
            
            EXPECTED_COLS = [
                "checking_account", "duration", "credit_history", "purpose", "credit_amount",
                "savings_account", "employment", "installment_rate", "personal_status",
                "other_debtors", "residence_since", "property", "age", "other_installments",
                "housing", "existing_credits", "job", "liable_people", "telephone",
                "foreign_worker", "credit_x_duration", "age_x_installment", "monthly_instalment",
                "duration_log", "credit_amount_log", "age_log", "existing_credits_log",
                "liable_people_log", "age_bucket"
            ]
            
            # Align columns
            for col in EXPECTED_COLS:
                if col not in df_eng.columns:
                    df_eng[col] = 0
            df_eng = df_eng[EXPECTED_COLS]
            
            X_proc = preprocessor.transform(df_eng)
            prob = rf_model.predict_proba(X_proc)[0]
            
            class_0_idx = np.where(rf_model.classes_ == 0)[0][0]
            class_1_idx = np.where(rf_model.classes_ == 1)[0][0]
            
            prob_bad = prob[class_0_idx]
            prob_good = prob[class_1_idx]
            
            decision = "APPROVED" if prob_good > 0.5 else "REJECTED"
            confidence = max(prob_good, prob_bad) * 100.0
            risk_score = prob_bad * 100.0
            
            st.markdown("---")
            st.markdown(f"**Applicant**: {applicant_name if applicant_name else 'N/A'}")
            st.markdown(f"**Monthly Income**: ₹{monthly_income:,.0f}")
            st.markdown(f"**Loan Amount**: ₹{loan_amount_inr:,.0f}")
            st.markdown(f"**Employment**: {employment}")
            st.markdown("<br>", unsafe_allow_html=True)
            
            if decision == "APPROVED":
                st.success(f"## ✅ {decision}")
            else:
                st.error(f"## ❌ {decision}")
                
            st.markdown(f"**Confidence**: {confidence:.0f}%")
            st.markdown(f"**Risk Score**: {risk_score:.0f} / 100")
            
            st.markdown("---")
            st.markdown("### 🔍 Why this decision?")
            
            with st.spinner("Computing SHAP values..."):
                # Use TreeExplainer on the tuned random forest model
                X_dense = X_proc.toarray() if hasattr(X_proc, 'toarray') else X_proc
                explainer = shap.TreeExplainer(rf_model)
                shap_values = explainer.shap_values(X_dense)
                
                # shap_values is a list of arrays for RandomForestClassifier [class_0, class_1]
                if isinstance(shap_values, list):
                    class_1_idx = np.where(rf_model.classes_ == 1)[0][0]
                    sv = shap_values[class_1_idx][0]
                else:
                    if len(shap_values.shape) == 3:
                        class_1_idx = np.where(rf_model.classes_ == 1)[0][0]
                        sv = shap_values[0, :, class_1_idx]
                    else:
                        sv = shap_values[0]
                
                feature_names = preprocessor.get_feature_names_out()
                
                label_map = {
                    'savings_account_A61': 'Low savings',
                    'savings_account_A62': 'Moderate savings',
                    'savings_account_A63': 'Good savings',
                    'savings_account_A64': 'High savings',
                    'savings_account_A65': 'Unknown savings',
                    'checking_account_A11': 'Overdrawn account',
                    'checking_account_A12': 'Low balance',
                    'checking_account_A13': 'Healthy balance',
                    'checking_account_A14': 'No checking account',
                    'employment_A71': 'Unemployed',
                    'employment_A72': 'Employed < 1 year',
                    'employment_A73': 'Employed 1-4 years',
                    'employment_A74': 'Employed 4-7 years',
                    'employment_A75': 'Employed 7+ years',
                    'credit_history_A30': 'No credits taken',
                    'credit_history_A31': 'All credits paid',
                    'credit_history_A32': 'Existing credits paid',
                    'credit_history_A33': 'Past payment delays',
                    'credit_history_A34': 'Critical credit history',
                    'purpose_A40': 'New car loan',
                    'purpose_A41': 'Used car loan',
                    'purpose_A42': 'Furniture loan',
                    'purpose_A43': 'Electronics loan',
                    'purpose_A46': 'Education loan',
                    'purpose_A49': 'Other purpose',
                    'housing_A151': 'Renting',
                    'housing_A152': 'Own home',
                    'housing_A153': 'Free housing',
                    'credit_amount': 'Loan Amount',
                    'credit_amount_log': 'Loan Amount (log)',
                    'duration': 'Loan Duration',
                    'age': 'Age',
                    'installment_rate': 'Installment Rate',
                    'residence_since': 'Residence Duration',
                    'existing_credits_log': 'Existing Credits',
                    'liable_people_log': 'Number of Dependents',
                }

                def clean_label(name):
                    name_stripped = name.replace('num__', '').replace('cat__', '')
                    return label_map.get(name_stripped, name_stripped.replace('_', ' ').title())

                clean_names = [clean_label(name) for name in feature_names]
                
                df_shap = pd.DataFrame({
                    'Feature': clean_names,
                    'SHAP Value': sv
                })
                
                top_positive = df_shap[df_shap['SHAP Value'] > 0].sort_values(by='SHAP Value', ascending=False).head(5)
                top_negative = df_shap[df_shap['SHAP Value'] < 0].sort_values(by='SHAP Value', ascending=True).head(5)
                
                col_pos, col_neg = st.columns(2)
                with col_pos:
                    st.markdown("**✅ Factors in your favour:**")
                    for _, row in top_positive.iterrows():
                        st.markdown(f"• {row['Feature']} (+{row['SHAP Value']:.2f})")
                        
                with col_neg:
                    st.markdown("**❌ Factors against you:**")
                    for _, row in top_negative.iterrows():
                        st.markdown(f"• {row['Feature']} ({row['SHAP Value']:.2f})")
                
                # Plotly chart
                df_shap_plot = df_shap.sort_values(by='SHAP Value', ascending=True)
                fig_shap = px.bar(
                    df_shap_plot, 
                    x='SHAP Value', 
                    y='Feature',
                    orientation='h',
                    title='Feature Impact on Decision',
                    color=df_shap_plot['SHAP Value'] > 0,
                    color_discrete_map={True: 'green', False: 'red'}
                )
                fig_shap.update_layout(showlegend=False, height=600)
                st.plotly_chart(fig_shap, use_container_width=True)

# =============================================================================
# Tab 3: About
# =============================================================================
with tab3:
    st.header("📋 About the Project")
    
    st.markdown("""
    **Dataset**: [UCI Statlog (German Credit Data)](https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data))  
    **Samples**: 1000 applicants, 20 features  
    **Target**: Good Credit (1) / Bad Credit (0)  
    
    **Models Evaluated**: Logistic Regression, Decision Tree, Random Forest, XGBoost  
    **Imbalance Handling**: SMOTE (Synthetic Minority Over-sampling Technique)  
    **Best Model**: Tuned Random Forest Classifier  
    
    **Tech Stack**: Python, Scikit-Learn, XGBoost, Imbalanced-Learn, Pandas, Streamlit, Plotly
    """)
    
    st.markdown("---")
    st.subheader("Class Distribution (Train Set)")
    
    try:
        train_df = pd.read_csv(DATA_DIR / "train.csv")
        target_counts = train_df["credit_risk"].value_counts().reset_index()
        target_counts.columns = ["Credit Risk", "Count"]
        target_counts["Credit Risk"] = target_counts["Credit Risk"].map({1: "Good Credit", 0: "Bad Credit"})
        
        fig = px.bar(
            target_counts, 
            x="Credit Risk", 
            y="Count", 
            color="Credit Risk", 
            color_discrete_map={"Good Credit": "#4F46E5", "Bad Credit": "#F59E0B"},
            text="Count"
        )
        fig.update_traces(textposition='outside')
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.info("Could not load data/train.csv to plot class distribution.")
