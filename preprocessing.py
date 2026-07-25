import os
import numpy as np
import tensorflow as tf

try:
    import keras
    from keras import layers, models
    register_keras_serializable = keras.saving.register_keras_serializable
except (ImportError, AttributeError):
    from tensorflow import keras
    from tensorflow.keras import layers, models
    register_keras_serializable = tf.keras.utils.register_keras_serializable


class Config:
    SEED = 42
    IMG_SIZE = 256
    INPUT_SHAPE = (256, 256, 3)
    NUM_CLASSES = 3
    CLASS_NAMES = ["Healthy", "Early_Blight", "Late_Blight"]
    BATCH_SIZE = 32
    EPOCHS = 20
    LEARNING_RATE = 0.001
    GRU_HIDDEN = 128
    DROPOUT_RATE = 0.5
    CLASS_WEIGHTS = {0: 4.72, 1: 0.72, 2: 0.72}

    # Portable base dir: project_root by default, overridable via env var.
    BASE_DIR = os.environ.get(
        "PLANT_DISEASE_PROJECT_DIR",
        os.path.dirname(os.path.abspath(__file__)),
    )
    DATASET_DIR = os.path.join(BASE_DIR, "Dataset")
    TRAIN_DIR = os.path.join(DATASET_DIR, "training")
    TEST_DIR = os.path.join(DATASET_DIR, "testing")
    WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
    BEST_MODEL_PATH = os.path.join(WEIGHTS_DIR, "best_model.keras")
    BEST_WEIGHTS_PATH = os.path.join(WEIGHTS_DIR, "best_model.weights.h5")
    FINAL_MODEL_PATH = os.path.join(WEIGHTS_DIR, "final_model.keras")

    @staticmethod
    def ensure_dirs():
        os.makedirs(Config.WEIGHTS_DIR, exist_ok=True)


np.random.seed(Config.SEED)
tf.random.set_seed(Config.SEED)
Config.ensure_dirs()


@register_keras_serializable(package="cnn_gru_leaf")
class DeterministicSpatialSequencing(layers.Layer):
    """Row-wise reshape of a (B, H, W, D) feature map into (B, H*W, D)."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, feature_map):
        batch = tf.shape(feature_map)[0]
        h = feature_map.shape[1] if feature_map.shape[1] is not None else tf.shape(feature_map)[1]
        w = feature_map.shape[2] if feature_map.shape[2] is not None else tf.shape(feature_map)[2]
        d = feature_map.shape[3] if feature_map.shape[3] is not None else tf.shape(feature_map)[3]
        return tf.reshape(feature_map, (batch, h * w, d))

    def get_config(self):
        return super().get_config()