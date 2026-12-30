"""
collect_data.py
Records dynamic hand-gesture sequences using MediaPipe Hands.

Usage:
    pip install opencv-python mediapipe numpy
    python collect_data.py

Keys (while the camera window is focused):
    1..6  -> choose gesture class
    SPACE -> record one sequence (after a 1-second countdown)
    q     -> quit

Each sample is saved as data/<gesture>/<n>.npy with shape (SEQ_LEN, 63).
"""
import os
import time
import cv2
import numpy as np
import mediapipe as mp

# ---------- Settings ----------
GESTURES = ["none", "swipe_right", "swipe_left", "swipe_up", "swipe_down", "pinch"]
SEQ_LEN = 30          # frames per sample
DATA_DIR = "data"
# ------------------------------

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def extract_landmarks(results):
    """Return a flat vector of 63 values (21 landmarks * x,y,z), or zeros if no hand."""
    if results.multi_hand_landmarks:
        lm = results.multi_hand_landmarks[0].landmark
        return np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32).flatten()
    return np.zeros(63, dtype=np.float32)


def next_index(folder):
    os.makedirs(folder, exist_ok=True)
    nums = [int(f.split(".")[0]) for f in os.listdir(folder) if f.endswith(".npy")]
    return max(nums) + 1 if nums else 0


def main():
    cap = cv2.VideoCapture(0)
    current = 0  # index in GESTURES

    with mp_hands.Hands(max_num_hands=1,
                        min_detection_confidence=0.6,
                        min_tracking_confidence=0.6) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)
            if results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, results.multi_hand_landmarks[0],
                                       mp_hands.HAND_CONNECTIONS)

            name = GESTURES[current]
            count = len(os.listdir(os.path.join(DATA_DIR, name))) \
                if os.path.isdir(os.path.join(DATA_DIR, name)) else 0
            cv2.putText(frame, f"Gesture: {name}  samples: {count}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, "1-6 select | SPACE record | q quit", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow("Collect", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if ord("1") <= key <= ord("0") + len(GESTURES):
                current = key - ord("1")
            if key == 32:  # SPACE -> countdown then record
                t0 = time.time()
                while time.time() - t0 < 1.0:
                    ok, f = cap.read()
                    f = cv2.flip(f, 1)
                    cv2.putText(f, "Get ready...", (200, 240),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                    cv2.imshow("Collect", f)
                    cv2.waitKey(1)

                seq = []
                while len(seq) < SEQ_LEN:
                    ok, f = cap.read()
                    f = cv2.flip(f, 1)
                    res = hands.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
                    seq.append(extract_landmarks(res))
                    if res.multi_hand_landmarks:
                        mp_draw.draw_landmarks(f, res.multi_hand_landmarks[0],
                                               mp_hands.HAND_CONNECTIONS)
                    cv2.putText(f, f"RECORDING {len(seq)}/{SEQ_LEN}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    cv2.imshow("Collect", f)
                    cv2.waitKey(1)

                folder = os.path.join(DATA_DIR, name)
                idx = next_index(folder)
                np.save(os.path.join(folder, f"{idx}.npy"), np.array(seq))
                print(f"Saved {name}/{idx}.npy")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()