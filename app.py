import streamlit as st
import pandas as pd

from pipeline import TicketClassificationPipeline

st.set_page_config(
    page_title="Automatic Ticket Classification",
    page_icon="🎫",
    layout="wide"
)

@st.cache_resource
def load_pipeline():

    pipe = TicketClassificationPipeline()

    pipe.load()

    return pipe

pipeline = load_pipeline()

st.title(
    "🎫 Automatic Ticket Classification using LSTM + Gemini"
)

ticket = st.text_area(
    "Enter Customer Ticket",
    height=200
)

if st.button("Classify Ticket"):

    if not ticket.strip():

        st.warning(
            "Please enter ticket text."
        )

    else:

        queue, confidence, probs = (
            pipeline.predict_with_probabilities(ticket)
        )

        result = pipeline.classify_and_respond(ticket)

        st.success(
            "Prediction Completed"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.subheader(
                "Predicted Queue"
            )

            st.info(
                result["predicted_queue"]
            )

        with col2:

            st.subheader(
                "Confidence"
            )

            st.metric(
                "Confidence",
                f"{confidence*100:.2f}%"
            )

        st.progress(float(confidence))

        st.subheader(
            "Queue Probabilities"
        )

        prob_df = pd.DataFrame(
            probs.items(),
            columns=[
                "Queue",
                "Probability"
            ]
        )

        prob_df["Probability"] = (
            prob_df["Probability"] * 100
        )

        prob_df = prob_df.sort_values(
            "Probability",
            ascending=False
        )

        st.dataframe(
            prob_df,
            use_container_width=True
        )

        st.subheader(
            "Gemini Generated Reply"
        )

        st.text_area(
            "",
            value=result["gemini_response"],
            height=250
        )