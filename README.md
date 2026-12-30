# Hand Gestures Recognition

A real-time Hand Gesture Recognition system built using Deep Learning, LSTM, and MediaPipe. The project recognizes six different hand gestures from hand landmark sequences and provides predictions through a Streamlit web application.

## Project Overview

This project aims to recognize hand gestures using hand landmark coordinates extracted from video frames.

MediaPipe is used to detect and extract 21 hand landmarks, each containing X, Y, and Z coordinates. The extracted landmarks are processed as sequences and passed to an LSTM neural network to classify the gesture.

## Supported Gestures

The model recognizes six classes:

- None
- Swipe Right
- Swipe Left
- Swipe Up
- Swipe Down
- Pinch

## Technologies Used

- Python
- TensorFlow / Keras
- MediaPipe
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Streamlit WebRTC

## Model Architecture

The project uses an LSTM-based neural network to learn temporal patterns from hand landmark sequences.

**Input shape:** (30, 63)

- 30 frames per sequence.
- 21 hand landmarks per frame.
- 3 coordinates (X, Y, Z) per landmark.

**Architecture:**

- LSTM layer (64 units, return_sequences=True)
- Dropout (0.3)
- LSTM layer (64 units)
- Dropout (0.3)
- Dense layer (64 units, ReLU)
- Output Dense layer (6 units, Softmax)

## Dataset

The dataset consists of custom-collected hand landmark sequences for six gesture classes.

Each sample contains 30 frames, with 63 features per frame.

**Note:** The original dataset is not included in this public repository to protect personal data.

## Model Performance

The model was evaluated on a held-out test set.

- Test Accuracy: **77.78%**
- Test Samples: 54

Additional evaluation includes:
- Precision
- Recall
- F1-score
- Confusion Matrix
- Training and Validation Accuracy
- Training and Validation Loss

## Project Structure

```text
Hand-Gestures/
│
├── Hand_Gestures_Recognition.ipynb
├── app.py
├── app_backup.py
├── collect_data.py
├── live_camera.py
├── desktop_app.py
├── requirements.txt
├── .gitignore
│
├── model/
│   ├── predict.py
│   └── preprocess.py
│
├── saved_model/
│   ├── hand_gesture_model.keras
│   └── label_classes.npy
│
└── data/  (not included in the public repository)
```

## Installation

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Hand-Gestures
```

2. Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Run the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to use the application.

## How It Works

1. Capture hand movements using a camera.
2. Detect hand landmarks using MediaPipe.
3. Extract 30-frame sequences.
4. Preprocess the landmark data.
5. Pass the sequence to the trained LSTM model.
6. Display the predicted gesture and confidence score.

## Team Contributions

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for team members and their contributions.

## Future Improvements

- Improve model accuracy with more training samples.
- Enhance gesture recognition under different lighting conditions.
- Support additional hand gestures.
- Improve real-time prediction stability.

## License

This project was developed for educational purposes as part of an AI/ML training project.
