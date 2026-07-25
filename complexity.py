import tensorflow as tf
from preprocessing import Config
from model import create_cnn_gru_model


def count_params(model):
    trainable = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable = sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])
    return trainable, non_trainable


def count_flops(model):
    """
    Measures FLOPs via the TF graph profiler on a concrete function.
    This is an empirical cross-check against the analytical formulas in
    Section 5.6.1 (Eqs. 19-26), not a replacement for them: the reported
    Table 14 values in the paper should ultimately come from this function
    run against the actual trained model, not be entered manually.
    """
    forward_pass = tf.function(
        model.call,
        input_signature=[tf.TensorSpec(shape=(1,) + model.input_shape[1:], dtype=tf.float32)]
    )
    concrete_fn = forward_pass.get_concrete_function()
    frozen_graph = concrete_fn.graph

    graph_info = tf.compat.v1.profiler.profile(
        frozen_graph,
        options=tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
    )
    return graph_info.total_float_ops


def analytical_gru_params(input_dim, hidden_dim):
    """Eq. (21): P_GRU = 3 * (D*H + H^2 + H)"""
    return 3 * (input_dim * hidden_dim + hidden_dim ** 2 + hidden_dim)


def analytical_gru_flops(seq_len, input_dim, hidden_dim):
    """Eq. (25): FLOPs_GRU = 6*T*(D*H + H^2)"""
    return 6 * seq_len * (input_dim * hidden_dim + hidden_dim ** 2)


def analytical_conv_flops(out_h, out_w, kernel_size, in_channels, out_channels):
    """Eq. (24): FLOPs_Conv = 2 * H_l * W_l * K^2 * C_in * C_out"""
    return 2 * out_h * out_w * (kernel_size ** 2) * in_channels * out_channels


# CNN backbone as defined in models.py / Table 2: 5 Conv(3x3) blocks, each
# followed by MaxPool(2x2), input 256x256x3. (out_h, out_w) below is the
# spatial size at which each conv itself operates, i.e. AFTER the previous
# block's pooling but BEFORE this block's own pooling.
_BACKBONE_LAYERS = [
    (256, 256, 3, 3, 32),     # Conv1
    (128, 128, 3, 32, 64),    # Conv2 (after pool1)
    (64, 64, 3, 64, 128),     # Conv3 (after pool2)
    (32, 32, 3, 128, 256),    # Conv4 (after pool3)
    (16, 16, 3, 256, 512),    # Conv5 (after pool4) -> pool5 gives 8x8x512
]


def analytical_cnn_flops():
    """Sum of Eq. (24) over all 5 convolutional blocks of the backbone."""
    return sum(analytical_conv_flops(*layer_spec) for layer_spec in _BACKBONE_LAYERS)


def analyze_complexity():
    model = create_cnn_gru_model()
    trainable_params, non_trainable_params = count_params(model)

    print("Model Summary:")
    print(f"Total Parameters: {trainable_params + non_trainable_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"Non-trainable Parameters: {non_trainable_params:,}")

    # Cross-check with the analytical GRU formulas used in the paper.
    # Final feature map is 8x8x512 -> sequence length T=64, D=512, H=128.
    gru_params_analytical = analytical_gru_params(input_dim=512, hidden_dim=Config.GRU_HIDDEN)
    gru_flops_analytical = analytical_gru_flops(seq_len=64, input_dim=512, hidden_dim=Config.GRU_HIDDEN)
    cnn_flops_analytical = analytical_cnn_flops()
    total_flops_analytical = cnn_flops_analytical + gru_flops_analytical

    print(f"\nAnalytical GRU parameters (Eq. 21): {gru_params_analytical:,}")
    print(f"Analytical CNN FLOPs (Eq. 24, summed over Conv1-5): {cnn_flops_analytical / 1e9:.4f} GFLOPs")
    print(f"Analytical GRU FLOPs (Eq. 25): {gru_flops_analytical / 1e9:.4f} GFLOPs")
    print(f"Analytical Total FLOPs (Eq. 26, CNN+GRU): {total_flops_analytical / 1e9:.4f} GFLOPs")

    try:
        flops = count_flops(model)
        print(f"\nMeasured total FLOPs (profiler): {flops / 1e9:.3f} GFLOPs")
    except Exception as e:
        print(f"\nFLOPs profiling skipped ({e}).")
        print("Fallback: install a dedicated tool such as keras-flops or "
              "use tf.compat.v1.profiler directly on a frozen concrete function.")


if __name__ == "__main__":
    analyze_complexity()
