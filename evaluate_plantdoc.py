"""
External validation on the independent PlantDoc dataset (paper Section 5.5,
Tables 12/13). The model trained exclusively on PlantVillage (via train.py)
is evaluated here WITHOUT any retraining, fine-tuning, or domain adaptation.

Expected layout (2 classes only - PlantDoc has no Healthy potato leaves,
per the paper's Section 5.5 note):

    <plantdoc_dir>/
        Potato_Early_blight/*.jpg
        Potato_Late_blight/*.jpg

Usage:
    python evaluate_plantdoc.py --plantdoc-dir /path/to/PlantDoc/potato
"""
import os
import argparse
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from preprocessing import Config

# PlantDoc external set only contains these two potato disease classes,
# per Section 5.5. Kept as a distinct mapping from dataset.py's 3-class one.
_PLANTDOC_FOLDER_TO_LABEL = {
    "Potato_Early_blight": 1,  # matches Config.CLASS_NAMES index for Early_Blight
    "Potato_Late_blight": 2,   # matches Config.CLASS_NAMES index for Late_Blight
}


def _load_plantdoc(plantdoc_dir):
    paths, labels = [], []
    for folder, label in _PLANTDOC_FOLDER_TO_LABEL.items():
        class_dir = os.path.join(plantdoc_dir, folder)
        if not os.path.isdir(class_dir):
            raise FileNotFoundError(f"Expected folder not found: {class_dir}")
        for fname in os.listdir(class_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                paths.append(os.path.join(class_dir, fname))
                labels.append(label)
    return paths, labels


def _load_image(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, Config.INPUT_SHAPE[:2])
    img = tf.cast(img, tf.float32) / 255.0
    return img.numpy()


def evaluate_on_plantdoc(model, plantdoc_dir):
    paths, labels = _load_plantdoc(plantdoc_dir)
    if not paths:
        raise RuntimeError(f"No images found in {plantdoc_dir}")

    x = np.stack([_load_image(p) for p in paths], axis=0)
    y_true = np.array(labels)

    probs = model.predict(x, batch_size=Config.BATCH_SIZE, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    acc = accuracy_score(y_true, y_pred)
    used_classes = sorted(set(_PLANTDOC_FOLDER_TO_LABEL.values()))
    target_names = [Config.CLASS_NAMES[c] for c in used_classes]

    print(f"\nPlantDoc external evaluation: {len(paths)} images")
    print(f"Overall Accuracy: {acc * 100:.2f}%\n")
    print(classification_report(
        y_true, y_pred, labels=used_classes, target_names=target_names, zero_division=0
    ))
    print("Confusion Matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(y_true, y_pred, labels=used_classes))

    return {"accuracy": acc, "n_images": len(paths)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="External validation on PlantDoc (paper Section 5.5)")
    parser.add_argument("--plantdoc-dir", type=str, required=True,
                         help="Path to folder containing Potato_Early_blight/ and Potato_Late_blight/ subfolders")
    parser.add_argument("--weights", type=str, default=None)
    args = parser.parse_args()

    weights_path = args.weights or Config.BEST_MODEL_PATH
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"No trained model found at {weights_path}. Run train.py first.")
    model = tf.keras.models.load_model(weights_path, safe_mode=False, compile=False)

    evaluate_on_plantdoc(model, args.plantdoc_dir)
