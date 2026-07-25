import tensorflow as tf
from tensorflow.keras import layers, models
from preprocessing import Config, DeterministicSpatialSequencing

def build_cnn_backbone(input_shape=None):
    """5-block CNN backbone with 3x3 kernels & He-normal initialization."""
    input_shape = input_shape or Config.INPUT_SHAPE
    filters = (32, 64, 128, 256, 512)

    inputs = layers.Input(shape=input_shape, name="input_image")
    x = inputs
    for i, f in enumerate(filters, start=1):
        x = layers.Conv2D(
            f, (3, 3), padding="same", activation="relu",
            kernel_initializer="he_normal", name=f"conv{i}"
        )(x)
        # 5 MaxPool stages -> for a 256x256 input this yields an 8x8x512
        # feature map (sequence length T = H'*W' = 64), matching Table 3 /
        # Section 3.2 of the paper ("ordered spatial sequence of length 64").
        x = layers.MaxPooling2D((2, 2), name=f"pool{i}")(x)

    return inputs, x


def create_cnn_gru_model(gru_units=None):
    """Builds full CNN-GRU model adhering to Config.

    gru_units: override for Config.GRU_HIDDEN, used by ablation_gru_config.py
    to reproduce the hidden-size sweep in paper Section 5.7.3.
    """
    gru_units = gru_units or Config.GRU_HIDDEN
    inputs, feature_map = build_cnn_backbone(Config.INPUT_SHAPE)
    seq = DeterministicSpatialSequencing(name="row_wise_seq")(feature_map)

    gru = layers.GRU(
        gru_units,
        activation="tanh",
        recurrent_activation="sigmoid",
        return_sequences=False,
        dropout=0.0,
        name="gru_final"
    )
    x = gru(seq)

    x = layers.Dropout(Config.DROPOUT_RATE, name="post_gru_dropout")(x)
    outputs = layers.Dense(Config.NUM_CLASSES, activation="softmax", name="classifier")(x)

    return models.Model(inputs, outputs, name="CNN_GRU_Leaf")