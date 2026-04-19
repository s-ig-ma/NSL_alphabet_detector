import os
import time
from pathlib import Path
from typing import Optional, Tuple

import av
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

# ---------------------------
# Page config
# ---------------------------
st.set_page_config(
    page_title="Sigma Sign Detector",
    page_icon="✋",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_FILENAME = "best.pt"
DEFAULT_CONFIDENCE = 0.50
DEFAULT_IMG_SIZE = 640

# ---------------------------
# Styling
# ---------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top left, #0f172a 0%, #111827 45%, #020617 100%);
        color: #f8fafc;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 1.5rem;
        max-width: 1350px;
    }
    h1, h2, h3 {
        color: #f8fafc !important;
    }
    .hero {
        background: linear-gradient(135deg, rgba(59,130,246,0.24), rgba(14,165,233,0.18));
        border: 1px solid rgba(148,163,184,0.18);
        padding: 1.4rem 1.4rem;
        border-radius: 24px;
        box-shadow: 0 10px 35px rgba(15, 23, 42, 0.35);
        margin-bottom: 1rem;
    }
    .glass {
        background: rgba(15, 23, 42, 0.68);
        border: 1px solid rgba(148,163,184,0.16);
        border-radius: 22px;
        padding: 1rem;
        box-shadow: 0 10px 30px rgba(2,6,23,0.35);
    }
    .metric-card {
        background: linear-gradient(180deg, rgba(30,41,59,0.92), rgba(15,23,42,0.92));
        border: 1px solid rgba(148,163,184,0.18);
        padding: 1rem;
        border-radius: 20px;
        text-align: center;
    }
    .prediction-box {
        background: linear-gradient(135deg, rgba(22,163,74,0.22), rgba(59,130,246,0.18));
        border: 1px solid rgba(74,222,128,0.30);
        border-radius: 20px;
        padding: 1rem;
        margin-top: .7rem;
    }
    .small-muted {
        color: #cbd5e1;
        font-size: 0.95rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(15,23,42,0.65);
        border: 1px solid rgba(148,163,184,0.15);
        padding: 14px;
        border-radius: 18px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------
# Helpers
# ---------------------------
def find_model_file() -> Optional[Path]:
    candidates = [
        Path(__file__).resolve().parent / MODEL_FILENAME,
        Path.cwd() / MODEL_FILENAME,
        Path("/mount/src") / MODEL_FILENAME,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


@st.cache_resource(show_spinner=True)
def load_model(model_path: str):
    return YOLO(model_path)


@st.cache_data(show_spinner=False)
def get_class_names(model_path: str):
    model = YOLO(model_path)
    names = model.names
    if isinstance(names, dict):
        return [names[k] for k in sorted(names.keys())]
    return list(names)


@st.cache_data(show_spinner=False)
def predict_uploaded_image(
    image_bytes: bytes,
    model_path: str,
    conf: float,
    imgsz: int,
) -> Tuple[np.ndarray, Optional[str], Optional[float], int]:
    model = YOLO(model_path)
    file_bytes = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    results = model.predict(image_bgr, conf=conf, imgsz=imgsz, verbose=False)
    result = results[0]

    rendered = result.plot()

    detected_label = None
    detected_conf = None
    count = 0

    if result.boxes is not None and len(result.boxes) > 0:
        count = len(result.boxes)
        best_idx = int(result.boxes.conf.argmax().item())
        cls_id = int(result.boxes.cls[best_idx].cpu().numpy())
        detected_conf = float(result.boxes.conf[best_idx].cpu().numpy())
        detected_label = model.names[cls_id]

    rendered_rgb = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)
    return rendered_rgb, detected_label, detected_conf, count


class YOLOVideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.model = None
        self.conf = DEFAULT_CONFIDENCE
        self.imgsz = DEFAULT_IMG_SIZE
        self.last_label = "None"
        self.last_conf = 0.0
        self.last_seen = 0.0

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")

        if self.model is None:
            return av.VideoFrame.from_ndarray(img, format="bgr24")

        results = self.model.predict(img, conf=self.conf, imgsz=self.imgsz, verbose=False)
        result = results[0]
        display = img.copy()

        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes
            best_idx = int(boxes.conf.argmax().item())
            xyxy = boxes.xyxy[best_idx].cpu().numpy().astype(int)
            conf = float(boxes.conf[best_idx].cpu().numpy())
            cls_id = int(boxes.cls[best_idx].cpu().numpy())
            label = self.model.names[cls_id]
            x1, y1, x2, y2 = xyxy

            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(
                display,
                f"{label} ({conf:.2f})",
                (x1, max(35, y1 - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                display,
                f"Prediction: {label}",
                (25, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 0, 255),
                3,
            )
            self.last_label = str(label)
            self.last_conf = conf
            self.last_seen = time.time()
        else:
            cv2.putText(
                display,
                "Prediction: None",
                (25, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 0, 255),
                3,
            )
            if time.time() - self.last_seen > 1.2:
                self.last_label = "None"
                self.last_conf = 0.0

        return av.VideoFrame.from_ndarray(display, format="bgr24")


# ---------------------------
# Main UI
# ---------------------------
model_path = find_model_file()

st.markdown(
    """
    <div class="hero">
        <h1 style="margin-bottom:0.25rem;">✋ Sigma Sign Detector</h1>
        <p class="small-muted" style="margin-top:0;">
            Real-time sign detection with a polished Streamlit interface. Use your webcam for live detection
            or upload an image for instant prediction.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

left_top, mid_top, right_top = st.columns(3)
with left_top:
    st.markdown('<div class="metric-card"><h3>Mode 1</h3><p>Live webcam detection</p></div>', unsafe_allow_html=True)
with mid_top:
    st.markdown('<div class="metric-card"><h3>Mode 2</h3><p>Image upload inference</p></div>', unsafe_allow_html=True)
with right_top:
    st.markdown('<div class="metric-card"><h3>Output</h3><p>Highlighted hand + sign label</p></div>', unsafe_allow_html=True)

if model_path is None:
    st.error(
        "Model file not found. Put your 'best.pt' in the same folder as this Streamlit app, then refresh."
    )
    st.stop()

with st.sidebar:
    st.markdown("## Settings")
    confidence = st.slider("Confidence threshold", 0.10, 0.95, DEFAULT_CONFIDENCE, 0.05)
    imgsz = st.select_slider("Image size", options=[320, 416, 512, 640, 768, 960], value=DEFAULT_IMG_SIZE)
    st.markdown("---")
    st.success(f"Model loaded: {model_path.name}")
    class_names = get_class_names(str(model_path))
    st.markdown(f"**Classes detected:** {len(class_names)}")
    st.caption(", ".join(map(str, class_names[:12])) + (" ..." if len(class_names) > 12 else ""))
    st.markdown("---")
    st.markdown(
        "**Tip:** for cleaner live detection, keep your hand well lit and centered in front of the camera."
    )

model = load_model(str(model_path))

tab1, tab2 = st.tabs(["🎥 Live Webcam", "🖼️ Upload Image"])

with tab1:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.subheader("Live sign detection from webcam")
    st.caption("Your hand area will be highlighted and the predicted sign will appear on the video feed.")

    webrtc_ctx = webrtc_streamer(
        key="sign-detection",
        mode=WebRtcMode.SENDRECV,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
        video_processor_factory=YOLOVideoProcessor,
    )

    if webrtc_ctx.video_processor:
        webrtc_ctx.video_processor.model = model
        webrtc_ctx.video_processor.conf = confidence
        webrtc_ctx.video_processor.imgsz = imgsz

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Latest prediction", webrtc_ctx.video_processor.last_label)
        with c2:
            st.metric("Latest confidence", f"{webrtc_ctx.video_processor.last_conf:.2f}")
    else:
        st.info("Click **START** above to begin live webcam detection.")

    st.markdown('</div>', unsafe_allow_html=True)

with tab2:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.subheader("Upload a picture for prediction")
    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Upload a clear hand-sign image for detection.",
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.read()
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Original image**")
            st.image(Image.open(uploaded_file), use_container_width=True)
        with st.spinner("Running detection..."):
            rendered_rgb, label, score, count = predict_uploaded_image(
                image_bytes=file_bytes,
                model_path=str(model_path),
                conf=confidence,
                imgsz=imgsz,
            )
        with col2:
            st.markdown("**Detection result**")
            st.image(rendered_rgb, use_container_width=True)

        if label is not None:
            st.markdown(
                f"""
                <div class="prediction-box">
                    <h3 style="margin-bottom:0.2rem;">Detected sign: {label}</h3>
                    <p style="margin:0.2rem 0;">Confidence: <b>{score:.2f}</b></p>
                    <p style="margin:0.2rem 0;">Objects found: <b>{count}</b></p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.warning("No sign was detected in this image.")
    else:
        st.info("Upload an image to test the model.")

    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")
st.caption("Built with Streamlit, streamlit-webrtc, OpenCV, and Ultralytics YOLO for live sign detection.")
