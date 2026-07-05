import os
import joblib
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Student Academic Risk Prediction",
    page_icon="🎓",
    layout="wide"
)


st.markdown(
    """
    <style>
    .main {
        background-color: #f7f9fc;
    }

    .main-title {
        font-size: 42px;
        font-weight: 800;
        color: #1f2937;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #4b5563;
        margin-bottom: 25px;
    }

    .section-card {
        background-color: white;
        padding: 25px;
        border-radius: 16px;
        box-shadow: 0px 4px 18px rgba(0, 0, 0, 0.06);
        margin-bottom: 20px;
    }

    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 14px;
        box-shadow: 0px 4px 16px rgba(0, 0, 0, 0.05);
        text-align: center;
    }

    .risk-high {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 20px;
        border-radius: 14px;
        font-size: 22px;
        font-weight: 700;
        text-align: center;
    }

    .risk-low {
        background-color: #dcfce7;
        color: #166534;
        padding: 20px;
        border-radius: 14px;
        font-size: 22px;
        font-weight: 700;
        text-align: center;
    }

    .small-text {
        color: #6b7280;
        font-size: 14px;
    }

    .footer {
        text-align: center;
        color: #6b7280;
        font-size: 14px;
        margin-top: 35px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


@st.cache_resource
def load_model():
    model_path = "artifacts/student_risk_model.pkl"
    features_path = "artifacts/selected_features.pkl"

    if not os.path.exists(model_path):
        st.error("Model file not found. Please run train_model.py first.")
        st.stop()

    if not os.path.exists(features_path):
        st.error("Selected features file not found. Please run train_model.py first.")
        st.stop()

    model = joblib.load(model_path)
    selected_features = joblib.load(features_path)

    return model, selected_features


model, selected_features = load_model()


def get_risk_level(risk_probability):
    if risk_probability >= 0.70:
        return "High Risk"
    elif risk_probability >= 0.40:
        return "Moderate Risk"
    else:
        return "Low Risk"


def generate_recommendations(input_data, prediction, risk_probability):
    recommendations = []

    if input_data["failures"].iloc[0] > 0:
        recommendations.append("Past failures detected. The student may benefit from remedial classes and regular academic mentoring.")

    if input_data["studytime"].iloc[0] <= 2:
        recommendations.append("Study time is low. Increasing weekly study hours can help improve academic performance.")

    if input_data["absences"].iloc[0] > 10:
        recommendations.append("Absences are high. Attendance improvement should be a priority.")

    if input_data["schoolsup"].iloc[0] == "no":
        recommendations.append("Extra educational support is not being used. School-level academic support may help the student.")

    if input_data["internet"].iloc[0] == "no":
        recommendations.append("No internet access at home. Offline study material or computer lab access may be useful.")

    if input_data["higher"].iloc[0] == "no":
        recommendations.append("The student does not currently aim for higher education. Career guidance or counseling may improve motivation.")

    if input_data["goout"].iloc[0] >= 4:
        recommendations.append("The student frequently goes out with friends. Better time management may be helpful.")

    if len(recommendations) == 0:
        recommendations.append("No major risk factor detected from the provided inputs. Continue regular academic monitoring.")

    return recommendations


st.sidebar.title("🎓 Project Dashboard")

st.sidebar.markdown(
    """
    **Student Academic Risk Prediction System**

    This machine learning application predicts whether a student may be academically **At Risk** or **Not At Risk**.

    **Tech Stack:**
    - Python
    - Scikit-learn
    - Pandas
    - Streamlit
    - Joblib
    """
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    **ML Workflow**
    1. Data Collection  
    2. Data Preprocessing  
    3. Feature Encoding  
    4. Model Training  
    5. Model Evaluation  
    6. Risk Prediction  
    """
)

st.sidebar.divider()

st.sidebar.info(
    "This project is designed as an early academic support system and does not use G1, G2, or G3 as input features."
)


st.markdown('<div class="main-title">Student Academic Risk Prediction System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">A machine learning-based decision support system for identifying students who may need early academic support.</div>',
    unsafe_allow_html=True
)


tab1, tab2, tab3 = st.tabs(["Prediction System", "Project Overview", "Model Information"])


with tab1:
    left_col, right_col = st.columns([2, 1])

    with left_col:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Enter Student Details")

        with st.form("prediction_form"):
            st.markdown("### Basic Information")
            col1, col2, col3 = st.columns(3)

            with col1:
                school = st.selectbox("School", ["GP", "MS"])
                sex = st.selectbox("Gender", ["F", "M"])
                age = st.slider("Age", 15, 22, 17)

            with col2:
                address = st.selectbox("Address Type", ["U", "R"])
                famsize = st.selectbox("Family Size", ["LE3", "GT3"])
                Pstatus = st.selectbox("Parent Status", ["T", "A"])

            with col3:
                guardian = st.selectbox("Guardian", ["mother", "father", "other"])
                reason = st.selectbox("Reason for School Choice", ["home", "reputation", "course", "other"])

            st.markdown("### Family and Education Background")
            col4, col5 = st.columns(2)

            with col4:
                Medu = st.selectbox("Mother's Education Level", [0, 1, 2, 3, 4])
                Mjob = st.selectbox("Mother's Job", ["teacher", "health", "services", "at_home", "other"])

            with col5:
                Fedu = st.selectbox("Father's Education Level", [0, 1, 2, 3, 4])
                Fjob = st.selectbox("Father's Job", ["teacher", "health", "services", "at_home", "other"])

            st.markdown("### Academic and Support Details")
            col6, col7, col8 = st.columns(3)

            with col6:
                traveltime = st.selectbox("Travel Time", [1, 2, 3, 4])
                studytime = st.selectbox("Weekly Study Time", [1, 2, 3, 4])
                failures = st.selectbox("Past Class Failures", [0, 1, 2, 3])

            with col7:
                schoolsup = st.selectbox("Extra School Support", ["yes", "no"])
                famsup = st.selectbox("Family Support", ["yes", "no"])
                paid = st.selectbox("Extra Paid Classes", ["yes", "no"])

            with col8:
                activities = st.selectbox("Extra-Curricular Activities", ["yes", "no"])
                nursery = st.selectbox("Attended Nursery School", ["yes", "no"])
                higher = st.selectbox("Wants Higher Education", ["yes", "no"])

            st.markdown("### Lifestyle and Personal Factors")
            col9, col10, col11 = st.columns(3)

            with col9:
                internet = st.selectbox("Internet Access at Home", ["yes", "no"])
                romantic = st.selectbox("In Romantic Relationship", ["yes", "no"])
                absences = st.number_input("Number of Absences", min_value=0, max_value=100, value=4)

            with col10:
                famrel = st.slider("Family Relationship Quality", 1, 5, 4)
                freetime = st.slider("Free Time After School", 1, 5, 3)
                goout = st.slider("Going Out With Friends", 1, 5, 3)

            with col11:
                Dalc = st.slider("Workday Alcohol Consumption", 1, 5, 1)
                Walc = st.slider("Weekend Alcohol Consumption", 1, 5, 2)
                health = st.slider("Health Status", 1, 5, 3)

            submitted = st.form_submit_button("Predict Academic Risk")

        st.markdown('</div>', unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Input Guide")

        st.markdown(
            """
            **Education Level Values**
            - 0: None
            - 1: Primary Education
            - 2: 5th to 9th Grade
            - 3: Secondary Education
            - 4: Higher Education

            **Study Time Values**
            - 1: Less than 2 hours
            - 2: 2 to 5 hours
            - 3: 5 to 10 hours
            - 4: More than 10 hours

            **Travel Time Values**
            - 1: Less than 15 minutes
            - 2: 15 to 30 minutes
            - 3: 30 minutes to 1 hour
            - 4: More than 1 hour
            """
        )

        st.markdown('</div>', unsafe_allow_html=True)

    if submitted:
        input_data = pd.DataFrame([{
            "school": school,
            "sex": sex,
            "age": age,
            "address": address,
            "famsize": famsize,
            "Pstatus": Pstatus,
            "Medu": Medu,
            "Fedu": Fedu,
            "Mjob": Mjob,
            "Fjob": Fjob,
            "reason": reason,
            "guardian": guardian,
            "traveltime": traveltime,
            "studytime": studytime,
            "failures": failures,
            "schoolsup": schoolsup,
            "famsup": famsup,
            "paid": paid,
            "activities": activities,
            "nursery": nursery,
            "higher": higher,
            "internet": internet,
            "romantic": romantic,
            "famrel": famrel,
            "freetime": freetime,
            "goout": goout,
            "Dalc": Dalc,
            "Walc": Walc,
            "health": health,
            "absences": absences
        }])

        input_data = input_data[selected_features]

        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(input_data)
        classes = list(model.classes_)
        risk_probability = probability[0][classes.index("At Risk")]
        risk_percentage = risk_probability * 100
        risk_level = get_risk_level(risk_probability)

        st.markdown("## Prediction Result")

        result_col1, result_col2, result_col3 = st.columns(3)

        with result_col1:
            if prediction == "At Risk":
                st.markdown('<div class="risk-high">At Risk</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="risk-low">Not At Risk</div>', unsafe_allow_html=True)

        with result_col2:
            st.metric("Risk Probability", f"{risk_percentage:.2f}%")

        with result_col3:
            st.metric("Risk Level", risk_level)

        st.progress(int(risk_percentage))

        st.markdown("### Personalized Academic Recommendations")

        recommendations = generate_recommendations(input_data, prediction, risk_probability)

        for rec in recommendations:
            st.write(f"• {rec}")

        st.markdown("### Submitted Student Profile")
        st.dataframe(input_data, use_container_width=True)


with tab2:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)

    st.subheader("Project Overview")

    st.write(
        """
        The Student Academic Risk Prediction System is an end-to-end machine learning project
        designed to identify students who may be academically at risk. The goal is to support
        early intervention by predicting student risk status based on demographic, family,
        academic support, and lifestyle-related factors.
        """
    )

    st.markdown("### Problem Statement")

    st.write(
        """
        Many students show signs of academic difficulty before final exams. By analyzing factors
        such as study time, absences, family support, internet access, previous failures, and
        educational background, this system predicts whether a student may require additional
        academic support.
        """
    )

    st.markdown("### Key Features")

    st.write(
        """
        - Professional Streamlit-based user interface
        - Real-time academic risk prediction
        - Risk probability display
        - Personalized academic recommendations
        - Machine learning pipeline with preprocessing
        - Model trained without using final exam marks as input
        """
    )

    st.markdown("### Project Use Case")

    st.write(
        """
        This project can be useful for schools, teachers, counselors, and academic mentors
        to identify students who may need extra attention before final academic performance
        is affected.
        """
    )

    st.markdown('</div>', unsafe_allow_html=True)


with tab3:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)

    st.subheader("Model Information")

    st.write(
        """
        This project uses a trained machine learning classification model to predict whether
        a student is academically At Risk or Not At Risk.
        """
    )

    st.markdown("### Target Variable")

    st.write(
        """
        The final grade was converted into a binary classification target:
        """
    )

    target_df = pd.DataFrame({
        "Final Grade Condition": ["G3 < 10", "G3 >= 10"],
        "Risk Category": ["At Risk", "Not At Risk"]
    })

    st.table(target_df)

    st.markdown("### Input Features")

    st.write(
        """
        The model uses features related to:
        """
    )

    feature_df = pd.DataFrame({
        "Feature Group": [
            "Student Profile",
            "Family Background",
            "Academic Support",
            "Lifestyle Factors",
            "Attendance"
        ],
        "Examples": [
            "Age, gender, school, address",
            "Parent education, parent job, family size",
            "Study time, school support, family support, paid classes",
            "Free time, going out, health, activities",
            "Number of absences"
        ]
    })

    st.table(feature_df)

    st.markdown("### Why G1, G2, and G3 Are Not Used as Inputs")

    st.info(
        """
        G1 and G2 are previous grade scores and are highly related to the final grade G3.
        To make the project more useful for early academic risk detection, the app does not
        use G1, G2, or G3 as input features.
        """
    )

    st.markdown("### Machine Learning Pipeline")

    pipeline_df = pd.DataFrame({
        "Step": [
            "Data Loading",
            "Target Creation",
            "Feature Selection",
            "Categorical Encoding",
            "Numerical Scaling",
            "Model Training",
            "Model Evaluation",
            "Model Saving",
            "Web App Deployment"
        ],
        "Description": [
            "Loaded UCI Student Performance dataset",
            "Converted final grade into At Risk and Not At Risk",
            "Selected meaningful early-risk features",
            "Used OneHotEncoder for categorical values",
            "Used StandardScaler for numerical values",
            "Trained multiple ML classification models",
            "Evaluated using accuracy, precision, recall, and F1-score",
            "Saved best model using Joblib",
            "Built interactive Streamlit application"
        ]
    })

    st.table(pipeline_df)

    st.markdown('</div>', unsafe_allow_html=True)


st.markdown(
    """
    <div class="footer">
        Built with Python, Scikit-learn and Streamlit | Student Academic Risk Prediction System
    </div>
    """,
    unsafe_allow_html=True
)