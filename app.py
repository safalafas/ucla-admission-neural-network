"""Basic Streamlit app for graduate admission classification."""

import streamlit as st

from src.data import load_data
from src.model import predict_admission, train_model
from src.utils import setup_logging


setup_logging()

st.set_page_config(page_title="Graduate Admission Prediction", page_icon="🎓")


@st.cache_data
def get_data():
    """Load the dataset once for input ranges."""
    return load_data()


@st.cache_resource
def get_model(data):
    """Train and cache the neural network."""
    return train_model(data)


def main():
    """Display the admission classification form."""
    st.title("Graduate Admission Prediction")
    st.write("Enter an applicant profile to predict the derived admission class.")

    try:
        data = get_data()
        trained = get_model(data)

        col1, col2 = st.columns(2)
        with col1:
            gre = st.number_input(
                "GRE score",
                int(data["GRE_Score"].min()),
                int(data["GRE_Score"].max()),
                int(data["GRE_Score"].median()),
            )
            toefl = st.number_input(
                "TOEFL score",
                int(data["TOEFL_Score"].min()),
                int(data["TOEFL_Score"].max()),
                int(data["TOEFL_Score"].median()),
            )
            university_rating = st.selectbox(
                "University rating", sorted(data["University_Rating"].unique())
            )
            research = st.selectbox(
                "Research experience",
                [0, 1],
                index=1,
                format_func=lambda value: "Yes" if value else "No",
            )
        with col2:
            sop = st.slider(
                "Statement of purpose strength",
                float(data["SOP"].min()),
                float(data["SOP"].max()),
                float(data["SOP"].median()),
                0.5,
            )
            lor = st.slider(
                "Recommendation letter strength",
                float(data["LOR"].min()),
                float(data["LOR"].max()),
                float(data["LOR"].median()),
                0.5,
            )
            cgpa = st.number_input(
                "CGPA",
                float(data["CGPA"].min()),
                float(data["CGPA"].max()),
                float(data["CGPA"].median()),
                step=0.01,
            )

        if st.button("Predict admission class"):
            values = {
                "GRE_Score": gre,
                "TOEFL_Score": toefl,
                "University_Rating": university_rating,
                "SOP": sop,
                "LOR": lor,
                "CGPA": cgpa,
                "Research": research,
            }
            result = predict_admission(trained, values)
            st.metric("Class probability", f"{result['probability']:.1%}")
            if result["admitted"]:
                st.success("Model result: Admit_Chance is at least 0.80")
            else:
                st.info("Model result: Admit_Chance is below 0.80")

        st.caption(
            f"Model: Tanh MLP | Test accuracy: {trained['test_accuracy']:.1%}"
        )
    except Exception as error:
        st.error(f"Unable to make a prediction: {error}")


if __name__ == "__main__":
    main()
