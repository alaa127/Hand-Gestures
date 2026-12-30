
import cv2
import numpy as np
import mediapipe as mp
from collections import deque
from model.predict import predict_gesture

SEQ_LEN = 30

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

sequence = deque(maxlen=SEQ_LEN)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open camera")
    exit()

with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
) as hands:

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0].landmark
            points = np.array(
                [[p.x, p.y, p.z] for p in landmarks],
                dtype=np.float32
            ).flatten()

            sequence.append(points)

            mp_draw.draw_landmarks(
                frame,
                results.multi_hand_landmarks[0],
                mp_hands.HAND_CONNECTIONS
            )
        else:
            sequence.clear()

        if len(sequence) == SEQ_LEN:
            gesture, confidence = predict_gesture(np.array(sequence))

            cv2.putText(
                frame,
                f"{gesture} ({confidence * 100:.1f}%)",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )
        else:
            cv2.putText(
                frame,
                f"Collecting: {len(sequence)}/{SEQ_LEN}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

        cv2.imshow("Live Hand Gesture Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
