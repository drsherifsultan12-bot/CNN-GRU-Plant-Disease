import numpy as np
from train import train_model
from evaluate import evaluate_model
from predict import predict_batch
from preprocessing import Config

if __name__ == "__main__":
    # 1. Train model and save weights
    model, val_ds, x_val, y_val_onehot = train_model()

    # 2. Perform predictions
    y_pred, y_prob = predict_batch(model, x_val)
    y_true = np.argmax(y_val_onehot, axis=1)

    # 3. Print evaluation metrics to console
    evaluate_model(y_true, y_pred)

    print("\n ALL TASKS COMPLETED SUCCESSFULLY!")