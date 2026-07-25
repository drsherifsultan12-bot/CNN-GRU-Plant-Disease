import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from preprocessing import Config

def evaluate_model(y_true, y_pred):
    """Prints textual evaluation report and confusion matrix to console."""
    print("\n" + "="*50)
    print(" EVALUATION METRICS REPORT ")
    print("="*50)
    
    acc = accuracy_score(y_true, y_pred)
    print(f" Overall Accuracy: {acc * 100:.2f}%\n")

    print(" Classification Report:")
    print(classification_report(y_true, y_pred, target_names=Config.CLASS_NAMES))

    print("\n Confusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    print(cm)
    print("="*50)