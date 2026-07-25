import numpy as np
from preprocessing import Config

def predict_batch(model, x_data):
    """Performs inference and returns predicted classes and probability distributions."""
    probabilities = model.predict(x_data, verbose=0)
    predicted_classes = np.argmax(probabilities, axis=1)
    
    return predicted_classes, probabilities