from urllib.error import URLError

import joblib
import pandas as pd
import streamlit as st

from train import FEATURES, MODEL, train

st.set_page_config(page_title="Student Academic Performance Prediction")
st.title("Student Academic Performance Prediction")
st.write("Estimate the final mathematics grade after the second grading period.")


@st.cache_resource(show_spinner="Preparing the prediction model…")
def load_model():
    if MODEL.is_file():
        return joblib.load(MODEL)
    return train(save=False)


try:
    bundle = load_model()
except URLError:
    st.error("The UCI dataset could not be downloaded. Add student-mat.csv to the data folder and restart.")
    st.stop()

with st.form("student_grades"):
    g1 = st.slider("First-period grade", 0, 20, 12)
    g2 = st.slider("Second-period grade", 0, 20, 12)
    study_time = st.selectbox(
        "Weekly study time", [1, 2, 3, 4],
        format_func={1: "Under 2 hours", 2: "2–5 hours", 3: "5–10 hours", 4: "Over 10 hours"}.get,
    )
    failures = st.selectbox(
        "Previous class failures", [0, 1, 2, 3],
        format_func={0: "None", 1: "One", 2: "Two", 3: "Three or more"}.get,
    )
    school_support = st.selectbox("Extra educational support", ["no", "yes"])
    family_support = st.selectbox("Family educational support", ["no", "yes"])
    paid_classes = st.selectbox("Extra paid mathematics classes", ["no", "yes"])
    submitted = st.form_submit_button("Predict final grade", type="primary")

if submitted:
    row = pd.DataFrame(
        [[g1, g2, study_time, failures, school_support, family_support, paid_classes]],
        columns=FEATURES,
    )
    prediction = float(bundle["pipeline"].predict(row)[0])
    st.metric("Predicted final grade", f"{min(20, max(0, prediction)):.1f} / 20")

report = bundle["report"]
st.caption(f"Selected model · {report['best_model']}")
with st.expander("Held-out test results"):
    metrics = report["test_metrics"]
    mae, rmse, r2 = st.columns(3)
    mae.metric("MAE", f"{metrics['mae']:.2f}")
    rmse.metric("RMSE", f"{metrics['rmse']:.2f}")
    r2.metric("R²", f"{metrics['r2']:.3f}")
