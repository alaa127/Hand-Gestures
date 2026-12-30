
import streamlit as st
import streamlit.components.v1 as components
import cv2
import numpy as np
import mediapipe as mp
import threading
import time
from collections import deque
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
from model.predict import predict_gesture

st.set_page_config(
    page_title="GestureAI | Hand Recognition",
    page_icon="✋",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background: radial-gradient(ellipse at 50% 0%, #142b40 0%, #091522 45%, #060d17 100%);
    color: #e8f3fa;
}
.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}
header, footer, #MainMenu {
    visibility: hidden;
}
.hero {
    text-align: center;
    padding: 25px 10px 30px;
}
.logo {
    color: #36e0d0;
    font-size: 14px;
    font-weight: 800;
    letter-spacing: 4px;
}
.hero h1 {
    color: #f1f8fc;
    font-size: clamp(32px, 5vw, 52px);
    font-weight: 800;
    margin: 12px 0 8px;
}
.hero p {
    color: #91aabd;
    font-size: 15px;
}
.panel {
    background: linear-gradient(145deg, rgba(22,43,62,.96), rgba(12,27,42,.96));
    border: 1px solid rgba(70,207,205,.17);
    border-radius: 20px;
    padding: 22px;
    margin-bottom: 18px;
}
.panel-title {
    color: #eaf7fb;
    font-size: 17px;
    font-weight: 700;
    margin-bottom: 5px;
}
.muted {
    color: #8da7b8;
    font-size: 13px;
}
.result {
    background: linear-gradient(135deg, rgba(22,83,91,.45), rgba(15,40,58,.85));
    border: 1px solid rgba(54,224,208,.35);
    border-radius: 20px;
    padding: 25px;
    text-align: center;
}
.result-label {
    color: #8db8bd;
    font-size: 12px;
    letter-spacing: 2px;
    font-weight: 700;
}
.result-value {
    color: #48ead8;
    font-size: 30px;
    font-weight: 800;
    margin: 12px 0;
    overflow-wrap: anywhere;
}
.metric {
    background: rgba(16,37,54,.85);
    border: 1px solid rgba(120,170,190,.13);
    border-radius: 15px;
    padding: 17px;
    text-align: center;
}
.metric-value {
    color: #43e0d1;
    font-size: 24px;
    font-weight: 800;
}
.metric-label {
    color: #8da7b8;
    font-size: 12px;
    margin-top: 5px;
}
.gesture {
    background: rgba(19,42,59,.8);
    border: 1px solid rgba(100,160,180,.14);
    border-radius: 12px;
    padding: 13px;
    text-align: center;
    color: #d8e9f0;
    font-size: 13px;
    font-weight: 600;
}
div[data-testid="stButton"] button {
    background: #28cfc3;
    color: #071722;
    border: 0;
    border-radius: 10px;
    font-weight: 700;
}
div[data-testid="stButton"] button:hover {
    background: #54e9dc;
    color: #071722;
}
hr {
    border-color: rgba(120,170,190,.15);
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <div class="logo">GESTUREAI · DEEP LEARNING</div>
    <h1>Hand Gesture Recognition</h1>
    <p>Real-time hand gesture detection powered by MediaPipe and LSTM Neural Networks</p>
</div>
""", unsafe_allow_html=True)

class GestureProcessor(VideoProcessorBase):
    def __init__(self):
        self.hands = mp.solutions.hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )
        self.drawer = mp.solutions.drawing_utils
        self.sequence = deque(maxlen=30)
        self.history = deque(maxlen=5)
        self.lock = threading.Lock()
        self.gesture = "Waiting for hand"
        self.confidence = 0.0
        self.frame_count = 0
        self.last_prediction = 0.0

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        image = cv2.flip(image, 1)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)
        self.frame_count += 1

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            points = np.array(
                [[p.x, p.y, p.z] for p in hand.landmark],
                dtype=np.float32
            ).flatten()
            self.sequence.append(points)

            self.drawer.draw_landmarks(
                image, hand, mp.solutions.hands.HAND_CONNECTIONS
            )

            if len(self.sequence) == 30 and time.time() - self.last_prediction >= 0.15:
                try:
                    gesture, confidence = predict_gesture(np.array(self.sequence))
                    self.history.append((gesture, confidence))
                    counts = {}
                    for name, score in self.history:
                        counts[name] = counts.get(name, 0) + 1
                    selected = max(counts, key=counts.get)
                    scores = [score for name, score in self.history if name == selected]
                    with self.lock:
                        self.gesture = selected
                        self.confidence = float(np.mean(scores))
                    self.last_prediction = time.time()
                except Exception:
                    pass
        else:
            self.sequence.clear()
            self.history.clear()
            with self.lock:
                self.gesture = "No hand detected"
                self.confidence = 0.0

        with self.lock:
            label = self.gesture
            confidence = self.confidence

        if len(self.sequence) < 30:
            display = f"Collecting frames: {len(self.sequence)}/30"
            color = (0, 220, 255)
        else:
            display = f"{label}  |  {confidence * 100:.1f}%"
            color = (70, 235, 210)

        cv2.rectangle(image, (0, 0), (image.shape[1], 58), (8, 22, 34), -1)
        cv2.putText(
            image, display, (18, 38),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2
        )

        return type(frame).from_ndarray(image, format="bgr24")

st.markdown("""
<div class="panel">
    <div class="panel-title">📷 Live Camera</div>
    <div class="muted">Allow camera access in your browser to start real-time recognition.</div>
</div>
""", unsafe_allow_html=True)

ctx = webrtc_streamer(
    key="gestureai-camera",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=GestureProcessor,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True
)

st.markdown("<br>", unsafe_allow_html=True)

left, right = st.columns([1.4, 1])

with left:
    st.markdown("""
    <div class="panel">
        <div class="panel-title">Recognition Results</div>
        <div class="muted">Live prediction from the trained LSTM model</div>
    </div>
    """, unsafe_allow_html=True)

    result_area = st.empty()

with right:
    st.markdown("""
    <div class="panel">
        <div class="panel-title">Model Information</div>
        <div class="muted">Neural network configuration</div>
        <br>
        <div class="metric">
            <div class="metric-value">LSTM</div>
            <div class="metric-label">Deep Learning Model</div>
        </div>
        <br>
        <div class="metric">
            <div class="metric-value">30 × 63</div>
            <div class="metric-label">Input Sequence Shape</div>
        </div>
        <br>
        <div class="metric">
            <div class="metric-value">6</div>
            <div class="metric-label">Gesture Classes</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

if ctx.state.playing and ctx.video_processor:
    processor = ctx.video_processor
    with processor.lock:
        current_gesture = processor.gesture
        current_confidence = processor.confidence
        current_frames = len(processor.sequence)
        total_frames = processor.frame_count

    result_area.markdown(f"""
    <div class="result">
        <div class="result-label">DETECTED GESTURE</div>
        <div class="result-value">{current_gesture}</div>
        <div class="muted">Confidence: {current_confidence * 100:.2f}%</div>
    </div>
    <br>
    <div class="metric">
        <div class="metric-value">{current_frames}/30</div>
        <div class="metric-label">Sequence Frames Collected</div>
    </div>
    <br>
    <div class="metric">
        <div class="metric-value">{total_frames}</div>
        <div class="metric-label">Total Camera Frames</div>
    </div>
    """, unsafe_allow_html=True)
else:
    result_area.markdown("""
    <div class="result">
        <div class="result-label">DETECTED GESTURE</div>
        <div class="result-value">Waiting for camera</div>
        <div class="muted">Start the camera to see predictions here.</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br><div class='panel-title'>Supported Gestures</div>", unsafe_allow_html=True)

gestures = [
    ("✋", "None"),
    ("➡️", "Swipe Right"),
    ("⬅️", "Swipe Left"),
    ("⬆️", "Swipe Up"),
    ("⬇️", "Swipe Down"),
    ("🤏", "Pinch")
]

cols = st.columns(6)
for col, (emoji, name) in zip(cols, gestures):
    with col:
        st.markdown(
            f"<div class='gesture'>{emoji}<br>{name}</div>",
            unsafe_allow_html=True
        )

st.markdown("""
<br>
<hr>
<div style="text-align:center;color:#718b9c;font-size:12px;padding:12px;">
    GESTUREAI · Hand Gesture Recognition System · LSTM & MediaPipe
</div>
""", unsafe_allow_html=True)
