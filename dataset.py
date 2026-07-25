import os
import numpy as np
import tensorflow as tf
from preprocessing import Config

# Folder names on disk -> class index, matching Config.CLASS_NAMES order
# (["Healthy", "Early_Blight", "Late_Blight"]) and the class weights in
# Config.CLASS_WEIGHTS / paper Table 5.
_FOLDER_TO_LABEL = {
    "Potato_healthy": 0,
    "Potato_Early_blight": 1,
    "Potato_Late_blight": 2,
}


def _load_split(split_dir):
    """Loads every image under split_dir/<class_folder>/*.jpg into arrays."""
    image_paths, labels = [], []
    for folder_name, label in _FOLDER_TO_LABEL.items():
        class_dir = os.path.join(split_dir, folder_name)
        if not os.path.isdir(class_dir):
            continue
        for fname in os.listdir(class_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                image_paths.append(os.path.join(class_dir, fname))
                labels.append(label)
    return image_paths, labels


def _decode_and_resize(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, Config.INPUT_SHAPE[:2])
    img = tf.cast(img, tf.float32) / 255.0  # normalize to [0, 1] (paper Section 4.4)
    label = tf.one_hot(label, Config.NUM_CLASSES)
    return img, label


def _build_dataset(image_paths, labels, shuffle, augment):
    ds = tf.data.Dataset.from_tensor_slices((image_paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(image_paths), seed=Config.SEED)
    ds = ds.map(_decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        ds = ds.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(Config.BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


def _augment(img, label):
    # Horizontal/vertical flips + brightness jitter, per paper Section 4.4.
    # (Rotation/zoom augmentation would need tf.keras layers.RandomRotation/
    # RandomZoom added to this pipeline for full parity with the paper.)
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    img = tf.image.random_brightness(img, max_delta=0.1)
    img = tf.clip_by_value(img, 0.0, 1.0)
    return img, label


def get_datasets():
    """Loads the real PlantVillage training/testing split from Config.TRAIN_DIR
    and Config.TEST_DIR (shipped alongside this code under Dataset/), instead
    of generating synthetic random data.
    """
    train_paths, train_labels = _load_split(Config.TRAIN_DIR)
    val_paths, val_labels = _load_split(Config.TEST_DIR)

    if not train_paths or not val_paths:
        raise FileNotFoundError(
            f"No images found under {Config.TRAIN_DIR} or {Config.TEST_DIR}. "
            f"Set the PLANT_DISEASE_PROJECT_DIR environment variable to the "
            f"folder containing your Dataset/training and Dataset/testing subfolders."
        )

    train_ds = _build_dataset(train_paths, train_labels, shuffle=True, augment=True)
    val_ds = _build_dataset(val_paths, val_labels, shuffle=False, augment=False)

    # Also materialize the validation set as arrays for evaluate.py/predict.py,
    # which expect (x_val, y_val) rather than a tf.data.Dataset.
    x_val, y_val = [], []
    for imgs, labels in _build_dataset(val_paths, val_labels, shuffle=False, augment=False):
        x_val.append(imgs.numpy())
        y_val.append(labels.numpy())
    x_val = np.concatenate(x_val, axis=0)
    y_val = np.concatenate(y_val, axis=0)

    return train_ds, val_ds, x_val, y_val