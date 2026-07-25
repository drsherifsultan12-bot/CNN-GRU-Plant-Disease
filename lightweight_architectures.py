"""
Custom Keras implementations of the three lightweight architectures used
in paper Table 11 that are NOT available in tf.keras.applications:
SqueezeNet, ShuffleNetV2, and a compact MobileViT-style hybrid.

These are standard-architecture reimplementations (trained from scratch,
since no official ImageNet-pretrained Keras weights ship for them) rather
than a port of a specific third-party checkpoint. Parameter counts will
therefore not exactly match Table 11 (which likely used pretrained
torch/timm checkpoints); re-run benchmark.py after training to get the
counts/accuracy that are actually reproducible with this codebase, and
update Table 11 in the manuscript to match if they differ.
"""
import tensorflow as tf
from tensorflow.keras import layers, models


# ----------------------------------------------------------------------
# SqueezeNet (Iandola et al., 2016) - Fire module based
# ----------------------------------------------------------------------
def _fire_module(x, squeeze_filters, expand_filters, name):
    x = layers.Conv2D(squeeze_filters, 1, activation="relu", padding="same",
                       name=f"{name}_squeeze")(x)
    left = layers.Conv2D(expand_filters, 1, activation="relu", padding="same",
                          name=f"{name}_expand1x1")(x)
    right = layers.Conv2D(expand_filters, 3, activation="relu", padding="same",
                           name=f"{name}_expand3x3")(x)
    return layers.Concatenate(name=f"{name}_concat")([left, right])


def build_squeezenet(input_shape, num_classes):
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(96, 7, strides=2, activation="relu", padding="same")(inputs)
    x = layers.MaxPooling2D(3, strides=2, padding="same")(x)

    x = _fire_module(x, 16, 64, "fire2")
    x = _fire_module(x, 16, 64, "fire3")
    x = _fire_module(x, 32, 128, "fire4")
    x = layers.MaxPooling2D(3, strides=2, padding="same")(x)

    x = _fire_module(x, 32, 128, "fire5")
    x = _fire_module(x, 48, 192, "fire6")
    x = _fire_module(x, 48, 192, "fire7")
    x = _fire_module(x, 64, 256, "fire8")
    x = layers.MaxPooling2D(3, strides=2, padding="same")(x)

    x = _fire_module(x, 64, 256, "fire9")
    x = layers.Dropout(0.5)(x)
    x = layers.Conv2D(num_classes, 1, activation="relu", padding="same")(x)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Activation("softmax")(x)
    return models.Model(inputs, outputs, name="squeezenet")


# ----------------------------------------------------------------------
# ShuffleNetV2 (Ma et al., 2018) - channel-split + channel-shuffle
# ----------------------------------------------------------------------
def _channel_shuffle(x, groups=2):
    b, h, w, c = x.shape
    x = layers.Reshape((h, w, groups, c // groups))(x)
    x = layers.Permute((1, 2, 4, 3))(x)
    x = layers.Reshape((h, w, c))(x)
    return x


def _shufflenet_unit(x, out_channels, stride, name):
    if stride == 1:
        c = x.shape[-1]
        left, right = layers.Lambda(lambda t: tf.split(t, 2, axis=-1),
                                     name=f"{name}_split")(x)
        branch_channels = c // 2
    else:
        left, right = x, x
        branch_channels = out_channels // 2

        left = layers.DepthwiseConv2D(3, strides=stride, padding="same", name=f"{name}_left_dw")(left)
        left = layers.BatchNormalization()(left)
        left = layers.Conv2D(branch_channels, 1, padding="same", activation="relu",
                              name=f"{name}_left_pw")(left)
        left = layers.BatchNormalization()(left)

    right = layers.Conv2D(branch_channels, 1, padding="same", activation="relu",
                           name=f"{name}_right_pw1")(right)
    right = layers.BatchNormalization()(right)
    right = layers.DepthwiseConv2D(3, strides=stride, padding="same", name=f"{name}_right_dw")(right)
    right = layers.BatchNormalization()(right)
    right = layers.Conv2D(branch_channels, 1, padding="same", activation="relu",
                           name=f"{name}_right_pw2")(right)
    right = layers.BatchNormalization()(right)

    out = layers.Concatenate(name=f"{name}_concat")([left, right])
    out = _channel_shuffle(out, groups=2)
    return out


def build_shufflenetv2(input_shape, num_classes, width_mult=1.0):
    stage_out_channels = [int(116 * width_mult), int(232 * width_mult), int(464 * width_mult)]
    stage_repeats = [3, 7, 3]

    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(24, 3, strides=2, padding="same", activation="relu")(inputs)
    x = layers.MaxPooling2D(3, strides=2, padding="same")(x)

    for stage_idx, (out_c, repeats) in enumerate(zip(stage_out_channels, stage_repeats)):
        x = _shufflenet_unit(x, out_c, stride=2, name=f"stage{stage_idx}_unit0")
        for r in range(repeats):
            x = _shufflenet_unit(x, out_c, stride=1, name=f"stage{stage_idx}_unit{r + 1}")

    x = layers.Conv2D(1024, 1, padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name="shufflenetv2")


# ----------------------------------------------------------------------
# Compact MobileViT-style hybrid (Mehta & Rastegari, 2022) - simplified
# ----------------------------------------------------------------------
def _mv2_block(x, out_channels, stride, expand_ratio=4):
    in_channels = x.shape[-1]
    hidden_dim = in_channels * expand_ratio
    m = layers.Conv2D(hidden_dim, 1, padding="same", activation=None)(x)
    m = layers.BatchNormalization()(m)
    m = layers.ReLU(6.0)(m)
    m = layers.DepthwiseConv2D(3, strides=stride, padding="same")(m)
    m = layers.BatchNormalization()(m)
    m = layers.ReLU(6.0)(m)
    m = layers.Conv2D(out_channels, 1, padding="same", activation=None)(m)
    m = layers.BatchNormalization()(m)
    if stride == 1 and in_channels == out_channels:
        m = layers.Add()([x, m])
    return m


def _transformer_encoder(x, num_heads=4, key_dim=32, mlp_ratio=2):
    dim = x.shape[-1]
    attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim)(x, x)
    x = layers.Add()([x, attn_out])
    x = layers.LayerNormalization()(x)

    mlp = layers.Dense(dim * mlp_ratio, activation="swish")(x)
    mlp = layers.Dense(dim)(mlp)
    x = layers.Add()([x, mlp])
    x = layers.LayerNormalization()(x)
    return x


def _mobilevit_block(x, dim, num_transformer_layers=2, patch_size=2):
    h, w, c = x.shape[1], x.shape[2], x.shape[3]
    local = layers.Conv2D(c, 3, padding="same", activation="swish")(x)
    local = layers.Conv2D(dim, 1, padding="same", activation="swish")(local)

    # Simplified global representation: flatten spatial dims into a token
    # sequence of length h*w and run a small transformer encoder over it.
    # (A full patch-unfold/fold as in the original MobileViT paper is
    # omitted here for simplicity; patch_size is currently unused.)
    tokens = layers.Reshape((h * w, dim))(local)
    for _ in range(num_transformer_layers):
        tokens = _transformer_encoder(tokens, key_dim=max(dim // 4, 8))
    global_feat = layers.Reshape((h, w, dim))(tokens)

    fused = layers.Concatenate()([x, global_feat]) if c == dim else layers.Concatenate()([local, global_feat])
    fused = layers.Conv2D(c, 1, padding="same", activation="swish")(fused)
    return fused


def build_mobilevit(input_shape, num_classes):
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(16, 3, strides=2, padding="same", activation="swish")(inputs)

    x = _mv2_block(x, 32, stride=1)
    x = _mv2_block(x, 64, stride=2)
    x = _mv2_block(x, 64, stride=1)
    x = _mv2_block(x, 96, stride=2)
    x = _mobilevit_block(x, dim=96, num_transformer_layers=2)

    x = _mv2_block(x, 128, stride=2)
    x = _mobilevit_block(x, dim=128, num_transformer_layers=4)

    x = _mv2_block(x, 160, stride=2)
    x = _mobilevit_block(x, dim=160, num_transformer_layers=3)

    x = layers.Conv2D(640, 1, padding="same", activation="swish")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.1)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name="mobilevit")


CUSTOM_MODEL_BUILDERS = {
    "squeezenet": build_squeezenet,
    "shufflenetv2": build_shufflenetv2,
    "mobilevit": build_mobilevit,
}
