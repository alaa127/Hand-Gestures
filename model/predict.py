import numpy as np
import tensorflow as tf

from model.preprocess import preprocess_sequence

MODEL_PATH = "saved_model/hand_gesture_model.keras"
CLASSES_PATH = "saved_model/label_classes.npy"

model = tf.keras.models.load_model(MODEL_PATH)
classes = np.load(CLASSES_PATH)

def predict_gesture(sequence):
    sequence = preprocess_sequence(sequence)

    input_data = np.expand_dims(sequence, axis=0)

    predictions = model.predict(input_data, verbose=0)

    predicted_index = np.argmax(predictions[0])

    gesture = classes[predicted_index]
    confidence = float(predictions[0][predicted_index])

    return gesture, confidence