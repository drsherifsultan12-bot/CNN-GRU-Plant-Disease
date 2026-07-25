"""
Grad-CAM interpretability module (paper Section 5.9 / Fig. 13).

Implements Gradient-weighted Class Activation Mapping on the final
convolutional layer of the CNN backbone (Conv5, i.e. "conv5" in model.py),
followed by the quantitative ROI Activation Ratio (ROIAR) / Background
Activation Ratio (BAR) analysis of Section 5.9.1 / Table 21.

Usage:
    python gradcam.py --image path/to/leaf.jpg
    python gradcam.py --roi-analysis   # runs ROIAR/BAR over the test set
"""
import os
import argparse
import numpy as np
import tensorflow as tf
import cv2

from preprocessing import Config
from model import create_cnn_gru_model

LAST_CONV_LAYER_NAME = "conv5"


def load_trained_model(weights_path=None):
    weights_path = weights_path or Config.BEST_MODEL_PATH
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"No trained model found at {weights_path}. Run train.py first."
        )
    return tf.keras.models.load_model(
        weights_path, safe_mode=False, compile=False
    )


def make_gradcam_heatmap(img_array, model, last_conv_layer_name=LAST_CONV_LAYER_NAME,
                          pred_index=None):
    """Standard Grad-CAM (Selvaraju et al.), applied to Conv5 feature maps.

    img_array: (1, H, W, 3) float32 in [0, 1]
    Returns a (h, w) heatmap normalized to [0, 1].
    """
    grad_model = tf.keras.models.Model(
        model.inputs, [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_output)
    # Global-average the gradients over H,W -> per-channel importance weights
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # ReLU + normalize to [0, 1]
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    return heatmap.numpy(), int(pred_index)


def overlay_heatmap(image_rgb_uint8, heatmap, alpha=0.4):
    """Resizes heatmap to image size and overlays it with a jet colormap."""
    heatmap_resized = cv2.resize(heatmap, (image_rgb_uint8.shape[1], image_rgb_uint8.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(image_rgb_uint8 * (1 - alpha) + heatmap_color * alpha)
    return overlay, heatmap_resized


def segment_leaf_roi(image_rgb_uint8):
    """Fixed HSV-threshold leaf segmentation + morphological open/close,
    per paper Section 5.9.1. Used only for post-hoc ROIAR/BAR evaluation,
    never during training or inference.
    """
    hsv = cv2.cvtColor(image_rgb_uint8, cv2.COLOR_RGB2HSV)
    # Broad "not-background" mask: excludes near-gray/near-white background
    lower = np.array([0, 20, 20])
    upper = np.array([179, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)

    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return (mask > 0)


def compute_roiar_bar(heatmap_resized, roi_mask):
    """Eq. (33)/(34): ROI Activation Ratio and Background Activation Ratio."""
    total_energy = heatmap_resized.sum()
    if total_energy <= 0:
        return 0.0, 0.0
    roi_energy = heatmap_resized[roi_mask].sum()
    roiar = 100.0 * roi_energy / total_energy
    bar = 100.0 - roiar
    return float(roiar), float(bar)


def run_single_image(image_path, model, out_dir="gradcam_outputs"):
    os.makedirs(out_dir, exist_ok=True)

    raw = cv2.imread(image_path)
    raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    raw_resized = cv2.resize(raw, Config.INPUT_SHAPE[:2])
    img_array = raw_resized.astype(np.float32) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)

    heatmap, pred_index = make_gradcam_heatmap(img_batch, model)
    overlay, heatmap_resized = overlay_heatmap(raw_resized, heatmap, alpha=0.4)
    roi_mask = segment_leaf_roi(raw_resized)
    roiar, bar = compute_roiar_bar(heatmap_resized, roi_mask)

    base = os.path.splitext(os.path.basename(image_path))[0]
    cv2.imwrite(os.path.join(out_dir, f"{base}_heatmap.png"),
                cv2.cvtColor(np.uint8(255 * heatmap_resized), cv2.COLOR_GRAY2BGR))
    cv2.imwrite(os.path.join(out_dir, f"{base}_overlay.png"),
                cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(out_dir, f"{base}_roi_mask.png"),
                np.uint8(roi_mask) * 255)

    predicted_class = Config.CLASS_NAMES[pred_index]
    print(f"[{base}] Predicted: {predicted_class} | ROIAR: {roiar:.1f}% | BAR: {bar:.1f}%")
    return predicted_class, roiar, bar


def run_roi_analysis(model, x_val, y_val, n_per_class=30, seed=42):
    """Reproduces Table 21: stratified sample of correctly-classified images,
    n_per_class per class, mean +/- std ROIAR/BAR per class and overall.
    """
    rng = np.random.default_rng(seed)
    y_true = np.argmax(y_val, axis=1)
    preds = np.argmax(model.predict(x_val, verbose=0), axis=1)
    correct_mask = preds == y_true

    results_per_class = {c: [] for c in range(Config.NUM_CLASSES)}
    for c in range(Config.NUM_CLASSES):
        idx = np.where(correct_mask & (y_true == c))[0]
        if len(idx) == 0:
            continue
        chosen = rng.choice(idx, size=min(n_per_class, len(idx)), replace=False)
        for i in chosen:
            img = x_val[i]
            img_uint8 = np.uint8(np.clip(img, 0, 1) * 255)
            img_batch = np.expand_dims(img, axis=0)
            heatmap, _ = make_gradcam_heatmap(img_batch, model, pred_index=int(y_true[i]))
            heatmap_resized = cv2.resize(heatmap, (img_uint8.shape[1], img_uint8.shape[0]))
            roi_mask = segment_leaf_roi(img_uint8)
            roiar, _ = compute_roiar_bar(heatmap_resized, roi_mask)
            results_per_class[c].append(roiar)

    all_vals = []
    print("\nClass            No.  ROIAR (%%)        BAR (%%)")
    for c in range(Config.NUM_CLASSES):
        vals = np.array(results_per_class[c])
        all_vals.extend(vals.tolist())
        if len(vals) == 0:
            continue
        print(f"{Config.CLASS_NAMES[c]:<16} {len(vals):<4} "
              f"{vals.mean():.1f} +/- {vals.std():.1f}      "
              f"{100 - vals.mean():.1f} +/- {vals.std():.1f}")

    all_vals = np.array(all_vals)
    print(f"{'Overall':<16} {len(all_vals):<4} "
          f"{all_vals.mean():.1f} +/- {all_vals.std():.1f}      "
          f"{100 - all_vals.mean():.1f} +/- {all_vals.std():.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Grad-CAM analysis for the CNN-GRU model")
    parser.add_argument("--image", type=str, help="Path to a single leaf image")
    parser.add_argument("--roi-analysis", action="store_true",
                         help="Run the quantitative ROIAR/BAR analysis (Table 21) over the test set")
    parser.add_argument("--weights", type=str, default=None)
    args = parser.parse_args()

    model = load_trained_model(args.weights)

    if args.image:
        run_single_image(args.image, model)
    elif args.roi_analysis:
        from dataset import get_datasets
        _, _, x_val, y_val = get_datasets()
        run_roi_analysis(model, x_val, y_val)
    else:
        parser.print_help()
