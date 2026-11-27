
import streamlit as st
import numpy as np
from PIL import Image

from utils.prediction import predict_dr, model, CLASS_NAMES as model_class_names
from utils.gradcam import generate_gradcam
from utils.visualization import create_gradcam_overlay
from utils.gemini_report import generate_dr_report


st.set_page_config(
    page_title="Diabetic Retinopathy Screening",
    page_icon="👁️",
    layout="wide"
)

st.title("Diabetic Retinopathy Screening")
st.write(
    "AI-powered diabetic retinopathy screening using "
    "EfficientNetB0, CBAM, Grad-CAM and Gemini AI."
)

st.warning(
    "Educational screening prototype only. "
    "This application does not provide a medical diagnosis."
)

st.subheader("1. Upload Retinal Image")

uploaded_file = st.file_uploader(
    "Choose a retinal fundus image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    original_image = Image.open(uploaded_file).convert("RGB")

    st.image(
        original_image,
        caption="Uploaded Retinal Image",
        width=350
    )

    if st.button("Analyze Retinal Image", type="primary"):

        with st.spinner("Analyzing image..."):

            result = predict_dr(original_image)

            heatmap, predicted_class, probabilities = generate_gradcam(
                model,
                result["processed_image"]
            )

            overlay = create_gradcam_overlay(
                result["processed_image"],
                heatmap
            )

            st.session_state["result"] = result
            st.session_state["heatmap"] = heatmap
            st.session_state["overlay"] = overlay

    if "result" in st.session_state:

        result = st.session_state["result"]

        st.divider()
        st.subheader("2. Prediction Results")

        st.success(
            f"Predicted Class: {result['predicted_class']}"
        )

        st.metric(
            "Model Confidence",
            f"{result['confidence']:.2f}%"
        )

        st.subheader("Class-wise Probabilities")

        import pandas as pd

        probability_data = pd.DataFrame({
            "DR Category": model_class_names,
            "Probability (%)": (
                result["probabilities"] * 100
            )
        })

        st.bar_chart(
            probability_data.set_index("DR Category")
        )

        st.divider()
        st.subheader("3. Grad-CAM Visualization")

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                result["processed_image"],
                caption="Preprocessed Retinal Image",
                use_container_width=True
            )

        with col2:
            st.image(
                st.session_state["overlay"],
                caption="Grad-CAM Overlay",
                use_container_width=True
            )

        st.caption(
            "Grad-CAM highlights model attention and is not "
            "a clinically validated disease localization."
        )

        st.divider()
        st.subheader("4. Generate AI Screening Report")

        language = st.selectbox(
            "Select Report Language",
            ["English", "Marathi", "Hindi"]
        )

        if st.button("Generate Gemini Report"):

            try:
                api_key = st.secrets["GEMINI_API_KEY"]

                with st.spinner("Generating AI report..."):

                    report = generate_dr_report(
                        predicted_class=result["predicted_class"],
                        confidence=result["confidence"],
                        language=language,
                        api_key=api_key
                    )

                st.subheader("AI Screening Report")
                st.markdown(report)

            except Exception as error:
                st.error(
                    "Unable to generate the report. "
                    "Please check the Gemini API configuration."
                )

st.divider()

st.caption(
    "This application is an educational AI screening prototype. "
    "Always consult a qualified eye-care professional."
)
