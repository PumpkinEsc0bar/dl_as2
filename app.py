import io
import os

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(
    page_title="Construction PPE Object Detection",
    page_icon="🦺",
    layout="wide",
)

st.title("Construction PPE Detection (Fine-Tuned YOLO11)")
st.markdown(
    "Upload an image to detect Personal Protective Equipment (PPE) objects using the "
    "fine-tuned `best.pt` weights."
)

WEIGHTS_PATH = os.getenv("PPE_WEIGHTS_PATH", "weights/best.pt")


@st.cache_resource
def load_finetuned_model(weights_path: str) -> YOLO:
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"Fine-tuned model weights not found at '{weights_path}'. "
            "Place best.pt in weights/best.pt or set PPE_WEIGHTS_PATH."
        )
    return YOLO(weights_path)


with st.sidebar:
    st.header("Inference Settings")
    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
    )
    iou_threshold = st.slider(
        "NMS IoU Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
    )
    st.caption(f"Model file: `{WEIGHTS_PATH}`")

try:
    model = load_finetuned_model(WEIGHTS_PATH)
except Exception as err:
    st.error(str(err))
    st.stop()

uploaded_file = st.file_uploader(
    "Choose an image file",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    original_img = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(original_img)

    with st.spinner("Running object detection..."):
        results = model.predict(
            source=img_array,
            conf=conf_threshold,
            iou=iou_threshold,
            verbose=False,
        )
        result = results[0]

    annotated_bgr = result.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    annotated_img = Image.fromarray(annotated_rgb)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Original Uploaded Image")
        st.image(original_img, use_container_width=True)
    with col_right:
        st.subheader("Detected Objects")
        st.image(annotated_img, use_container_width=True)

    boxes = result.boxes
    num_objects = len(boxes) if boxes is not None else 0

    st.divider()
    st.metric(label="Total Detected Objects", value=num_objects)

    if num_objects > 0:
        rows = []
        for idx, box in enumerate(boxes, start=1):
            cls_id = int(box.cls[0].item())
            conf_val = float(box.conf[0].item())
            x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]
            class_label = model.names.get(cls_id, f"class_{cls_id}")
            rows.append(
                {
                    "#": idx,
                    "Class Label": class_label,
                    "Confidence": f"{conf_val:.2%}",
                    "Bounding Box [x1, y1, x2, y2]": [x1, y1, x2, y2],
                }
            )
        st.subheader("Detected Object Labels & Confidence Scores")
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.info("No objects detected above the selected confidence threshold.")

    img_buffer = io.BytesIO()
    annotated_img.save(img_buffer, format="PNG")
    st.download_button(
        label="Download Annotated Output Image",
        data=img_buffer.getvalue(),
        file_name="ppe_detections.png",
        mime="image/png",
    )