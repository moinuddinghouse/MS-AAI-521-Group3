import io
from pathlib import Path

import streamlit as st
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "best.pt"

st.set_page_config(
    page_title="Forest-Road Wildlife Detection",
    page_icon="🦌",
    layout="wide",
)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")
    return YOLO(str(MODEL_PATH))

st.title("🦌 Forest-Road Wildlife Detection")
st.caption("AAI-521 Final Team Project · Team 03")
st.write(
    "Upload a roadside or wildlife image to detect the project's trained wildlife "
    "classes (deer, bear, and pig). The application runs the trained YOLOv8 model "
    "and displays its predicted bounding boxes and confidence scores."
)

with st.sidebar:
    st.header("About this prototype")
    st.markdown(
        "- **Model:** Fine-tuned YOLOv8s\n"
        "- **Classes:** Deer, bear, pig\n"
        "- **Checkpoint:** `model/best.pt`"
    )
    st.info(
        "This is a research prototype, not a safety-certified collision-warning "
        "system. Predictions can be wrong or missed."
    )
    confidence = st.slider("Detection confidence", 0.05, 0.95, 0.25, 0.05)

uploaded = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "webp"],
    help="For the first deployment, image inference is enabled.",
)

if uploaded is None:
    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("How to use")
        st.markdown(
            "1. Upload a JPG, JPEG, PNG, or WEBP image.\n"
            "2. Adjust the confidence threshold in the sidebar.\n"
            "3. Review the annotated image and detection summary."
        )
    with col2:
        st.subheader("Project validation results")
        st.metric("Precision", "79.82%")
        st.metric("Recall", "76.77%")
        st.metric("mAP@50", "84.73%")
        st.caption(
            "Reported validation-split metrics from the project README; "
            "not an independent test-set evaluation."
        )
else:
    image = Image.open(io.BytesIO(uploaded.getvalue())).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    with st.spinner("Loading model and running detection..."):
        try:
            model = load_model()
            result = model.predict(image, conf=confidence, verbose=False)[0]
            annotated = result.plot()
            annotated = Image.fromarray(annotated[:, :, ::-1])

            st.subheader("Detection result")
            st.image(annotated, caption="YOLOv8 predictions", use_container_width=True)

            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                st.warning("No wildlife detections found at this confidence threshold.")
            else:
                rows = []
                names = result.names
                for box in boxes:
                    class_id = int(box.cls[0].item())
                    rows.append(
                        {
                            "Detected class": names.get(class_id, str(class_id)),
                            "Confidence": f"{float(box.conf[0].item()):.1%}",
                        }
                    )
                st.subheader(f"Detected objects: {len(rows)}")
                st.dataframe(rows, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error("The model could not complete inference.")
            st.exception(exc)

st.divider()
st.caption(
    "Team 03 · Moinuddin K, Ravisha Krishnamurthy, and Amita Sirohi · "
    "University of San Diego"
)
