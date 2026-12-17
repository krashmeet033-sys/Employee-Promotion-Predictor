
# ==========================================================
# EMPLOYEE PROMOTION ELIGIBILITY PREDICTOR
# Machine Learning Case Study No. 85
# ==========================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

# ==========================================================
# STEP 1: PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Employee Promotion Predictor",
    page_icon="📊",
    layout="wide"
)

# ==========================================================
# STEP 2: LOAD DATASET AND TRAINED MODEL
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "employee_promotion_model.pkl"
DATA_PATH = BASE_DIR / "dataset" / "employees.csv"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)

try:
    model = load_model()
    df = load_dataset()

except Exception as e:
    st.error(f"Error loading model or dataset: {e}")
    st.stop()

# Get preprocessing and classifier from pipeline
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# ==========================================================
# STEP 3: APPLICATION TITLE
# ==========================================================

st.title("Employee Promotion Eligibility Predictor")

st.subheader("Decision Tree Based Prediction System")

st.write(
    """
    This application predicts whether an employee is eligible
    for promotion based on their performance, training,
    experience and department.

    It also displays the decision path explaining why
    the model made its prediction.
    """
)

st.divider()

# ==========================================================
# STEP 4: EMPLOYEE INPUT SECTION
# ==========================================================

st.header("Enter Employee Details")

col1, col2 = st.columns(2)

# Get valid slider ranges from the dataset
rating_min = int(df["Rating"].min())
rating_max = int(df["Rating"].max())

training_min = int(df["Training_Score"].min())
training_max = int(df["Training_Score"].max())

tenure_min = int(df["Tenure"].min())
tenure_max = int(df["Tenure"].max())

targets_min = int(df["Targets_Met_Percent"].min())
targets_max = int(df["Targets_Met_Percent"].max())

departments = sorted(
    df["Department"].dropna().unique().tolist()
)

with col1:

    department = st.selectbox(
        "Select Department",
        departments
    )

    rating = st.slider(
        "Employee Rating",
        min_value=rating_min,
        max_value=rating_max,
        value=rating_min
    )

    training_score = st.slider(
        "Training Score",
        min_value=training_min,
        max_value=training_max,
        value=training_min
    )

with col2:

    tenure = st.slider(
        "Years of Experience (Tenure)",
        min_value=tenure_min,
        max_value=tenure_max,
        value=tenure_min
    )

    targets_met = st.slider(
        "Percentage of Targets Met",
        min_value=targets_min,
        max_value=targets_max,
        value=targets_min
    )

st.divider()

# ==========================================================
# STEP 5: PREDICTION BUTTON
# ==========================================================

if st.button("Predict Promotion Eligibility", type="primary"):

    # Create employee input DataFrame
    employee = pd.DataFrame([{
        "Rating": rating,
        "Training_Score": training_score,
        "Tenure": tenure,
        "Targets_Met_Percent": targets_met,
        "Department": department
    }])

    # ======================================================
    # STEP 6: MAKE PREDICTION
    # ======================================================

    prediction = model.predict(employee)[0]

    st.header("Prediction Result")

    if str(prediction).lower() == "yes":
        st.success("Employee is predicted to be ELIGIBLE for promotion.")

    else:
        st.error("Employee is predicted to be NOT ELIGIBLE for promotion.")

    st.metric(
        label="Predicted Eligibility",
        value=str(prediction)
    )

    # ======================================================
    # STEP 7: EXTRACT DECISION PATH
    # ======================================================

    # Transform employee input using saved preprocessing
    transformed_employee = preprocessor.transform(employee)

    # Get transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    # Extract decision tree structure
    tree = classifier.tree_

    # Obtain decision path
    node_indicator = classifier.decision_path(
        transformed_employee
    )

    # Get visited node numbers
    node_ids = node_indicator.indices[
        node_indicator.indptr[0]:
        node_indicator.indptr[1]
    ]

    # ======================================================
    # STEP 8: CONVERT PATH INTO READABLE SENTENCES
    # ======================================================

    st.subheader("Explanation of Prediction")

    st.write(
        "The following conditions were checked by the "
        "Decision Tree to reach its final prediction:"
    )

    with st.expander("View Employee Decision Path", expanded=True):

        for step, node_id in enumerate(node_ids[:-1], start=1):

            feature_index = tree.feature[node_id]

            threshold = tree.threshold[node_id]

            feature_name = feature_names[feature_index]

            actual_value = float(
                transformed_employee[0, feature_index]
            )

            # Determine the branch followed
            if actual_value <= threshold:
                branch = "left"
            else:
                branch = "right"

            # Convert conditions into readable sentences.
            # Robustly strip any transformer prefix such as "cat__" or
            # "num__" so department conditions are detected correctly even
            # when the ColumnTransformer adds prefixes (e.g. "cat__Department_Finance").
            clean_name = feature_name.split("__")[-1]

            if clean_name.startswith("Department_"):

                dept_name = clean_name.replace(
                    "Department_", ""
                )

                # One-hot encoded department is 1 when the employee
                # belongs to that department and 0 otherwise.
                if actual_value > 0.5:
                    explanation = (
                        f"Department is {dept_name}."
                    )
                else:
                    explanation = (
                        f"Department is not {dept_name}."
                    )

            else:

                feature_labels = {
                    "Rating": "employee rating",
                    "Training_Score": "training score",
                    "Tenure": "years of tenure",
                    "Targets_Met_Percent": "targets met percentage",
                }

                readable_name = feature_labels.get(
                    clean_name, clean_name.replace("_", " ")
                )

                if branch == "left":

                    explanation = (
                        f"{readable_name} is less than "
                        f"or equal to {threshold:.2f}."
                    )

                else:

                    explanation = (
                        f"{readable_name} is greater than "
                        f"{threshold:.2f}."
                    )

            st.write(f"**Step {step}:** {explanation}")

        st.success(
            f"Final decision reached: {prediction}"
        )

        st.caption(
            f"Total decision tree nodes visited: {len(node_ids)}"
        )

    # ======================================================
    # STEP 9: DISPLAY EMPLOYEE INFORMATION
    # ======================================================

    st.subheader("Employee Information")

    st.dataframe(
        employee,
        width="stretch",
        hide_index=True
    )

# ==========================================================
# STEP 10: FAIRNESS AND HUMAN REVIEW
# ==========================================================

st.divider()

st.header("Fairness and Human Review")

st.warning(
    """
    This application is designed to support HR decision-making,
    not replace human judgment.

    The model is trained using synthetic employee data.
    Its predictions may contain bias or inaccuracies.

    HR professionals must review employee performance,
    individual circumstances and other relevant information
    before making any actual promotion decision.

    No employee should be denied promotion solely
    on the basis of this model's prediction.
    """
)

st.caption(
    "Machine Learning Fundamentals | Case Study No. 85 | Module V"
)
