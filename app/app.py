
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# =========================================================
# 1. CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AquaCheck | Water Quality Assessment",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "final_water_potability_model.pkl"
PREPROCESSOR_PATH = BASE_DIR / "models" / "preprocessor.pkl"
METRICS_PATH = BASE_DIR / "results" / "ensemble" / "final_test_results.csv"

FEATURES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity"
]

# =========================================================
# 2. PAGE STYLING
# =========================================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #F3F7FA;
    color: #183247;
}

/* Main content spacing */
.block-container {
    padding-top: 4rem;
    padding-bottom: 2rem;
    max-width: 1250px;
}

/* Streamlit header and toolbar spacing */
header[data-testid="stHeader"] {
    background-color: transparent;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #102F46;
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

/* Sidebar radio selection */
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    color: #FFFFFF;
}

/* Hero banner */
.hero {
    background: linear-gradient(120deg, #102F46, #176B78);
    padding: 38px 40px;
    border-radius: 16px;
    color: white;
    margin-top: 15px;
    margin-bottom: 30px;
    box-shadow: 0 8px 25px rgba(16,47,70,0.13);
}

.hero h1 {
    color: #FFFFFF;
    font-size: 36px;
    font-weight: 750;
    margin: 0 0 10px 0;
}

.hero p {
    color: #D8EDF0;
    font-size: 16px;
    margin: 5px 0;
}

/* Section headings */
.section-title {
    color: #123C52;
    font-size: 23px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 18px;
}

/* Metric cards */
.metric-card {
    background: #FFFFFF;
    border: 1px solid #E1EAF0;
    border-radius: 14px;
    padding: 20px;
    min-height: 110px;
    box-shadow: 0 3px 12px rgba(20,55,75,0.04);
}

.metric-label {
    color: #668092;
    font-size: 13px;
    font-weight: 600;
    text-transform: uppercase;
}

.metric-value {
    color: #123C52;
    font-size: 28px;
    font-weight: 750;
    margin-top: 8px;
}

/* Input form */
div[data-testid="stForm"] {
    background: #FFFFFF;
    padding: 24px;
    border-radius: 15px;
    border: 1px solid #E1EAF0;
}

/* Input fields */
div[data-baseweb="input"] {
    border-radius: 8px;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background: #176B78;
    color: #FFFFFF;
    border: none;
    border-radius: 9px;
    padding: 12px 20px;
    font-weight: 650;
    transition: 0.2s;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #125765;
    color: #FFFFFF;
    border: none;
}

/* Footer */
.footer {
    text-align: center;
    color: #78909C;
    font-size: 13px;
    padding: 25px 0 5px 0;
}

/* Dividers */
hr {
    border-color: #DDE7ED;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD MODEL AND PREPROCESSOR
# =========================================================

@st.cache_resource
def load_models():

    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    return model, preprocessor


try:

    model, preprocessor = load_models()

except Exception as error:

    st.error(f"Unable to load model files: {error}")
    st.stop()


# =========================================================
# 4. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown("# AquaCheck")

    st.markdown(
        "<p style='font-size:12px; letter-spacing:2px;'>"
        "WATER INTELLIGENCE"
        "</p>",
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Select a section",
        [
            "Overview",
            "Water Assessment",
            "Model Information"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Project Details")

    st.caption("Water Quality Assessment")
    st.caption("Machine Learning Classification")
    st.caption("Weighted Soft Voting Ensemble")

    st.divider()

    st.caption("Algorithms")
    st.caption("Random Forest")
    st.caption("CatBoost")
    st.caption("Extra Trees")


# =========================================================
# 5. HERO BANNER
# =========================================================

st.markdown("""
<div class="hero">
    <h1>AquaCheck</h1>
    <p>Water Quality Intelligence Platform</p>
    <p>
        Machine learning based assessment of water potability
        using nine physicochemical parameters.
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 6. LOAD PERFORMANCE METRICS
# =========================================================

if METRICS_PATH.exists():

    metrics = pd.read_csv(METRICS_PATH).iloc[0]

else:

    metrics = None


# =========================================================
# 7. OVERVIEW PAGE
# =========================================================

if page == "Overview":

    st.markdown(
        '<div class="section-title">Platform Overview</div>',
        unsafe_allow_html=True
    )

    st.write(
        "AquaCheck is a machine-learning-based water quality "
        "assessment system designed to predict whether a water "
        "sample belongs to the potable or non-potable class."
    )

    st.write(
        "The system analyses nine physicochemical parameters "
        "and generates predictions using a weighted soft-voting "
        "ensemble classifier."
    )

    # Performance metrics

    st.markdown(
        '<div class="section-title">Model Performance</div>',
        unsafe_allow_html=True
    )

    if metrics is not None:

        values = [
            ("Test Accuracy", f"{metrics['Accuracy'] * 100:.2f}%"),
            ("Macro F1 Score", f"{metrics['Macro_F1']:.4f}"),
            ("ROC-AUC", f"{metrics['ROC_AUC']:.4f}"),
            ("Balanced Accuracy", f"{metrics['Balanced_Accuracy']:.4f}")
        ]

        cols = st.columns(4)

        for col, (label, value) in zip(cols, values):

            with col:

                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """, unsafe_allow_html=True)

    else:

        st.warning("Performance metrics file not found.")

    st.markdown("---")

    # Workflow

    st.markdown(
        '<div class="section-title">How AquaCheck Works</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("### 01")

        st.markdown("**Input Parameters**")

        st.write(
            "Enter nine measured water-quality parameters."
        )

    with col2:

        st.markdown("### 02")

        st.markdown("**Machine Learning**")

        st.write(
            "The preprocessing pipeline prepares the input "
            "for the ensemble model."
        )

    with col3:

        st.markdown("### 03")

        st.markdown("**Prediction**")

        st.write(
            "View the predicted class and estimated "
            "probability distribution."
        )

    st.markdown("---")

    # Parameter information

    st.markdown(
        '<div class="section-title">Parameters Analysed</div>',
        unsafe_allow_html=True
    )

    parameter_data = pd.DataFrame({

        "Parameter": [
            "pH",
            "Hardness",
            "Solids",
            "Chloramines",
            "Sulfate",
            "Conductivity",
            "Organic Carbon",
            "Trihalomethanes",
            "Turbidity"
        ],

        "Description": [
            "Acidity or alkalinity of water",
            "Water hardness",
            "Total dissolved solids",
            "Chloramine concentration",
            "Sulfate concentration",
            "Electrical conductivity",
            "Organic carbon content",
            "Trihalomethane concentration",
            "Water cloudiness"
        ]

    })

    st.dataframe(
        parameter_data,
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# 8. WATER ASSESSMENT PAGE
# =========================================================

elif page == "Water Assessment":

    st.markdown(
        '<div class="section-title">Water Quality Assessment</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter the measured values of the water sample "
        "to generate a potability prediction."
    )

    st.info(
        "Enter values using the same units and measurement "
        "conventions as the training dataset."
    )

    with st.form("water_assessment_form"):

        st.markdown("### Chemical and Physical Parameters")

        col1, col2, col3 = st.columns(3)

        with col1:

            ph = st.number_input(
                "pH",
                min_value=0.0,
                max_value=14.0,
                value=7.0,
                step=0.1
            )

            hardness = st.number_input(
                "Hardness",
                min_value=0.0,
                value=197.0,
                step=1.0
            )

            solids = st.number_input(
                "Solids",
                min_value=0.0,
                value=20928.0,
                step=100.0
            )

        with col2:

            chloramines = st.number_input(
                "Chloramines",
                min_value=0.0,
                value=7.1,
                step=0.1
            )

            sulfate = st.number_input(
                "Sulfate",
                min_value=0.0,
                value=333.0,
                step=1.0
            )

            conductivity = st.number_input(
                "Conductivity",
                min_value=0.0,
                value=422.0,
                step=1.0
            )

        with col3:

            organic_carbon = st.number_input(
                "Organic Carbon",
                min_value=0.0,
                value=14.2,
                step=0.1
            )

            trihalomethanes = st.number_input(
                "Trihalomethanes",
                min_value=0.0,
                value=66.6,
                step=0.1
            )

            turbidity = st.number_input(
                "Turbidity",
                min_value=0.0,
                value=4.0,
                step=0.1
            )

        submitted = st.form_submit_button(
            "Assess Water Quality",
            use_container_width=True
        )

    # Prediction

    if submitted:

        input_data = pd.DataFrame([{

            "ph": ph,
            "Hardness": hardness,
            "Solids": solids,
            "Chloramines": chloramines,
            "Sulfate": sulfate,
            "Conductivity": conductivity,
            "Organic_carbon": organic_carbon,
            "Trihalomethanes": trihalomethanes,
            "Turbidity": turbidity

        }], columns=FEATURES)

        try:

            processed_data = preprocessor.transform(input_data)

            prediction = int(
                model.predict(processed_data)[0]
            )

            probabilities = model.predict_proba(
                processed_data
            )[0]

            classes = list(model.classes_)

            potable_probability = float(
                probabilities[classes.index(1)]
            )

            non_potable_probability = float(
                probabilities[classes.index(0)]
            )

            st.markdown("---")

            st.markdown(
                '<div class="section-title">Assessment Results</div>',
                unsafe_allow_html=True
            )

            if prediction == 1:

                st.success(
                    "MODEL PREDICTION: POTABLE CLASS"
                )

            else:

                st.error(
                    "MODEL PREDICTION: NOT POTABLE CLASS"
                )

            result1, result2 = st.columns(2)

            with result1:

                st.metric(
                    "Potable-Class Probability",
                    f"{potable_probability * 100:.2f}%"
                )

                st.progress(potable_probability)

            with result2:

                st.metric(
                    "Not-Potable-Class Probability",
                    f"{non_potable_probability * 100:.2f}%"
                )

                st.progress(non_potable_probability)

            st.markdown(
                "### Prediction Probability Distribution"
            )

            probability_chart = pd.DataFrame({

                "Class": [
                    "Not Potable",
                    "Potable"
                ],

                "Probability (%)": [
                    non_potable_probability * 100,
                    potable_probability * 100
                ]

            }).set_index("Class")

            st.bar_chart(probability_chart)

            st.warning(
                "This is an academic machine-learning prediction, "
                "not a drinking-water safety certification. "
                "Actual water safety must be established through "
                "appropriate laboratory testing against applicable "
                "drinking-water standards."
            )

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# =========================================================
# 9. MODEL INFORMATION PAGE
# =========================================================

elif page == "Model Information":

    st.markdown(
        '<div class="section-title">Model Information</div>',
        unsafe_allow_html=True
    )

    st.write(
        "AquaCheck uses a weighted soft-voting ensemble "
        "for binary water potability classification."
    )

    st.markdown("### Ensemble Architecture")

    architecture = pd.DataFrame({

        "Algorithm": [
            "Random Forest",
            "CatBoost",
            "Extra Trees"
        ],

        "Voting Weight": [
            1,
            1,
            2
        ]

    })

    st.dataframe(
        architecture,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    st.markdown("### Evaluation Metrics")

    if metrics is not None:

        metric_table = pd.DataFrame({

            "Metric": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "Macro F1",
                "ROC-AUC",
                "Balanced Accuracy"
            ],

            "Value": [
                metrics["Accuracy"],
                metrics["Precision"],
                metrics["Recall"],
                metrics["F1_Score"],
                metrics["Macro_F1"],
                metrics["ROC_AUC"],
                metrics["Balanced_Accuracy"]
            ]

        })

        st.dataframe(
            metric_table,
            use_container_width=True,
            hide_index=True
        )

    st.markdown("---")

    st.markdown("### Model Limitations")

    st.write("""
    - Model performance depends on the quality and distribution
      of the training dataset.
    - The model was developed using a relatively small dataset.
    - Some water-quality measurements may contain uncertainty.
    - The model predicts dataset potability labels and does not
      independently verify regulatory drinking-water compliance.
    - Predictions should not replace certified laboratory testing.
    """)


# =========================================================
# 10. FOOTER
# =========================================================

st.markdown("---")

st.markdown("""
<div class="footer">
    <b>AquaCheck</b>
    <br>
    Water Quality Assessment and Potability Prediction
    <br>
    Machine Learning Academic Project
</div>
""", unsafe_allow_html=True)
