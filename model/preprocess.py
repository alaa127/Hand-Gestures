import numpy as np

def preprocess_sequence(sequence):
    sequence = np.asarray(sequence, dtype=np.float32)

    if sequence.shape != (30, 63):
        raise ValueError("Input must have shape (30, 63)")

    sequence = np.nan_to_num(sequence, nan=0.0, posinf=0.0, neginf=0.0)

    return sequence