
import sys
import cv2
import numpy as np
import mediapipe as mp
import time

from collections import deque
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel,
    QVBoxLayout, QHBoxLayout, QFrame, QPushButton,
    QProgressBar, QGridLayout
)

from model.predict import predict_gesture


class CameraWorker(QThread):
    frame_ready = Signal(QImage)
    prediction_ready = Signal(str, float, int)
    camera_error = Signal(str)

    def run(self):
        cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

        if not cap.isOpened():
            cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            self.camera_error.emit("Camera could not be opened")
            return

        hands = mp.solutions.hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

        drawer = mp.solutions.drawing_utils
        sequence = deque(maxlen=30)
        history = deque(maxlen=5)

        last_prediction = 0
        frame_count = 0

        while not self.isInterruptionRequested():
            ret, frame = cap.read()

            if not ret:
                self.camera_error.emit("Could not read camera frame")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            frame_count += 1

            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]

                points = np.array(
                    [[p.x, p.y, p.z] for p in hand.landmark],
                    dtype=np.float32
                ).flatten()

                sequence.append(points)

                drawer.draw_landmarks(
                    frame,
                    hand,
                    mp.solutions.hands.HAND_CONNECTIONS
                )

                if len(sequence) == 30 and time.time() - last_prediction >= 0.2:
                    try:
                        gesture, confidence = predict_gesture(
                            np.array(sequence)
                        )

                        history.append((gesture, confidence))

                        counts = {}
                        for name, score in history:
                            counts[name] = counts.get(name, 0) + 1

                        selected = max(counts, key=counts.get)

                        scores = [
                            score for name, score in history
                            if name == selected
                        ]

                        self.prediction_ready.emit(
                            selected,
                            float(np.mean(scores)),
                            len(sequence)
                        )

                        last_prediction = time.time()

                    except Exception as e:
                        self.camera_error.emit(str(e))

            else:
                sequence.clear()
                history.clear()
                self.prediction_ready.emit(
                    "No hand detected", 0.0, 0
                )

            if len(sequence) < 30:
                label = f"COLLECTING {len(sequence)}/30"
            else:
                label = "GESTURE DETECTED"

            cv2.rectangle(
                frame, (0, 0), (frame.shape[1], 48),
                (12, 24, 38), -1
            )

            cv2.putText(
                frame, label, (18, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (70, 230, 215), 2
            )

            rgb_display = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            h, w, ch = rgb_display.shape
            image = QImage(
                rgb_display.data, w, h, ch * w,
                QImage.Format.Format_RGB888
            ).copy()

            self.frame_ready.emit(image)

            self.msleep(20)

        cap.release()
        hands.close()


class GestureAI(QMainWindow):
    def __init__(self):
        super().__init__()

        self.worker = None
        self.current_confidence = 0

        self.setWindowTitle("GESTURE AI | Hand Recognition")
        self.resize(1400, 850)
        self.setMinimumSize(1050, 700)

        self.setStyleSheet("""
            QMainWindow {
                background-color: #07111d;
            }
            QWidget {
                color: #edf6fc;
                font-family: Arial;
            }
            QFrame#panel {
                background-color: #101f30;
                border: 1px solid #20384b;
                border-radius: 16px;
            }
            QLabel#brand {
                color: #42e4d4;
                font-size: 14px;
                font-weight: bold;
                letter-spacing: 4px;
            }
            QLabel#heading {
                font-size: 34px;
                font-weight: bold;
                color: #f1f7fb;
            }
            QLabel#subtitle {
                color: #91a8ba;
                font-size: 13px;
            }
            QLabel#section {
                font-size: 17px;
                font-weight: bold;
                color: #edf6fc;
            }
            QLabel#muted {
                color: #91a8ba;
                font-size: 12px;
            }
            QLabel#prediction {
                color: #42e4d4;
                font-size: 27px;
                font-weight: bold;
            }
            QLabel#confidence {
                color: #ffffff;
                font-size: 30px;
                font-weight: bold;
            }
            QLabel#camera {
                background-color: #050c14;
                border: 1px solid #284357;
                border-radius: 12px;
                color: #7892a5;
                font-size: 16px;
            }
            QLabel#gesture {
                background-color: #172b3d;
                border: 1px solid #294457;
                border-radius: 10px;
                padding: 14px;
                color: #d8eaf2;
                font-size: 13px;
                font-weight: bold;
            }
            QPushButton {
                background-color: #35d8c9;
                color: #06151e;
                border: none;
                border-radius: 10px;
                padding: 13px 25px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #65eee0;
            }
            QPushButton:disabled {
                background-color: #294454;
                color: #91a8ba;
            }
            QProgressBar {
                background-color: #203548;
                border: none;
                border-radius: 5px;
                height: 9px;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #35d8c9;
                border-radius: 5px;
            }
        """)

        self.build_ui()

    def build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(35, 25, 35, 25)
        root.setSpacing(20)

        header = QHBoxLayout()

        brand = QLabel("GESTURE AI")
        brand.setObjectName("brand")

        version = QLabel("DESKTOP EDITION  |  LSTM MODEL")
        version.setObjectName("muted")

        header.addWidget(brand)
        header.addStretch()
        header.addWidget(version)

        root.addLayout(header)

        title = QLabel("Hand Gesture Recognition")
        title.setObjectName("heading")

        subtitle = QLabel(
            "Real-time computer vision powered by MediaPipe and LSTM"
        )
        subtitle.setObjectName("subtitle")

        root.addWidget(title)
        root.addWidget(subtitle)

        content = QHBoxLayout()
        content.setSpacing(20)

        camera_panel = QFrame()
        camera_panel.setObjectName("panel")

        camera_layout = QVBoxLayout(camera_panel)
        camera_layout.setContentsMargins(18, 18, 18, 18)

        camera_title = QLabel("LIVE CAMERA")
        camera_title.setObjectName("section")

        camera_subtitle = QLabel(
            "Position your hand inside the camera view"
        )
        camera_subtitle.setObjectName("muted")

        self.camera_view = QLabel("CAMERA OFFLINE")
        self.camera_view.setObjectName("camera")
        self.camera_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.camera_view.setMinimumSize(620, 420)

        self.camera_status = QLabel("● CAMERA OFFLINE")
        self.camera_status.setObjectName("muted")

        camera_layout.addWidget(camera_title)
        camera_layout.addWidget(camera_subtitle)
        camera_layout.addSpacing(10)
        camera_layout.addWidget(self.camera_view, 1)
        camera_layout.addWidget(self.camera_status)

        side = QFrame()
        side.setObjectName("panel")

        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(22, 22, 22, 22)
        side_layout.setSpacing(15)

        result_title = QLabel("RECOGNITION RESULT")
        result_title.setObjectName("section")

        result_caption = QLabel("CURRENT PREDICTION")
        result_caption.setObjectName("muted")

        self.prediction_label = QLabel("Waiting...")
        self.prediction_label.setObjectName("prediction")
        self.prediction_label.setWordWrap(True)

        confidence_title = QLabel("MODEL CONFIDENCE")
        confidence_title.setObjectName("muted")

        self.confidence_label = QLabel("0.00%")
        self.confidence_label.setObjectName("confidence")

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)

        self.frames_label = QLabel("Sequence: 0 / 30")
        self.frames_label.setObjectName("muted")

        self.total_label = QLabel("Model: LSTM")
        self.total_label.setObjectName("muted")

        self.start_button = QPushButton("START CAMERA")
        self.start_button.clicked.connect(self.start_camera)

        self.stop_button = QPushButton("STOP CAMERA")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_camera)

        side_layout.addWidget(result_title)
        side_layout.addSpacing(12)
        side_layout.addWidget(result_caption)
        side_layout.addWidget(self.prediction_label)
        side_layout.addSpacing(12)
        side_layout.addWidget(confidence_title)
        side_layout.addWidget(self.confidence_label)
        side_layout.addWidget(self.progress)
        side_layout.addSpacing(15)
        side_layout.addWidget(self.frames_label)
        side_layout.addWidget(self.total_label)
        side_layout.addStretch()
        side_layout.addWidget(self.start_button)
        side_layout.addWidget(self.stop_button)

        content.addWidget(camera_panel, 7)
        content.addWidget(side, 4)

        root.addLayout(content, 1)

        gestures_title = QLabel("SUPPORTED GESTURES")
        gestures_title.setObjectName("section")
        root.addWidget(gestures_title)

        gestures = [
            "NONE",
            "SWIPE RIGHT",
            "SWIPE LEFT",
            "SWIPE UP",
            "SWIPE DOWN",
            "PINCH"
        ]

        gesture_grid = QGridLayout()
        gesture_grid.setSpacing(10)

        for i, name in enumerate(gestures):
            label = QLabel(name)
            label.setObjectName("gesture")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            gesture_grid.addWidget(label, 0, i)

        root.addLayout(gesture_grid)

        footer = QLabel(
            "GESTURE AI  •  COMPUTER VISION  •  DEEP LEARNING"
        )
        footer.setObjectName("muted")
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)

        root.addWidget(footer)

    def start_camera(self):
        if self.worker and self.worker.isRunning():
            return

        self.worker = CameraWorker()
        self.worker.frame_ready.connect(self.update_frame)
        self.worker.prediction_ready.connect(self.update_prediction)
        self.worker.camera_error.connect(self.show_camera_error)
        self.worker.start()

        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.camera_status.setText("● CONNECTING TO CAMERA")

    def stop_camera(self):
        if self.worker and self.worker.isRunning():
            self.worker.requestInterruption()
            self.worker.wait()

        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.camera_status.setText("● CAMERA OFFLINE")
        self.camera_view.setText("CAMERA OFFLINE")
        self.camera_view.setPixmap(QPixmap())
        self.prediction_label.setText("Waiting...")
        self.confidence_label.setText("0.00%")
        self.progress.setValue(0)
        self.frames_label.setText("Sequence: 0 / 30")

    def update_frame(self, image):
        pixmap = QPixmap.fromImage(image)
        self.camera_view.setPixmap(
            pixmap.scaled(
                self.camera_view.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
        )
        self.camera_status.setText("● CAMERA CONNECTED")

    def update_prediction(self, gesture, confidence, frames):
        self.prediction_label.setText(gesture.replace("_", " ").upper())
        self.confidence_label.setText(f"{confidence * 100:.2f}%")
        self.progress.setValue(int(confidence * 100))
        self.frames_label.setText(f"Sequence: {frames} / 30")

    def show_camera_error(self, message):
        self.camera_status.setText("● CAMERA ERROR")
        self.prediction_label.setText("Camera Error")
        self.camera_view.setText(message)

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.worker.requestInterruption()
            self.worker.wait()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = GestureAI()
    window.show()
    sys.exit(app.exec())
