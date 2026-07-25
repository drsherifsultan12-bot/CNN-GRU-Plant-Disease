import numpy as np
import tensorflow as tf

try:
    import cv2
except ImportError:
    cv2 = None


def add_gaussian_noise(image, std=0.05):
    # Paper Section 4.5 / Table 22: sigma = 0.05
    noise = np.random.normal(0, std, image.shape)
    return np.clip(image + noise, 0.0, 1.0).astype(np.float32)


def add_motion_blur(image, kernel_size=7):
    # Paper: motion blur generated using a 7x7 convolution kernel
    if cv2 is None:
        raise ImportError("opencv-python is required for motion blur (pip install opencv-python)")
    kernel = np.zeros((kernel_size, kernel_size))
    kernel[kernel_size // 2, :] = 1.0
    kernel /= kernel_size
    blurred = cv2.filter2D(image, -1, kernel)
    return np.clip(blurred, 0.0, 1.0).astype(np.float32)


def reduce_illumination(image, factor=0.5):
    # Paper: brightness scaled by 50% (factor = 0.5)
    return np.clip(image * factor, 0.0, 1.0).astype(np.float32)


def evaluate_accuracy(model, images, labels, batch_size=32):
    preds = model.predict(images, batch_size=batch_size, verbose=0)
    y_pred = np.argmax(preds, axis=1)
    return float(np.mean(y_pred == labels))


def test_robustness(model, test_images, test_labels):
    """
    Reproduces Table 22 of the paper: baseline accuracy vs. accuracy under
    Gaussian noise (sigma=0.05), motion blur (7x7 kernel), and reduced
    illumination (brightness x 0.5). The trained model is NOT retrained or
    fine-tuned for any of these scenarios.
    """
    results = {}

    baseline_acc = evaluate_accuracy(model, test_images, test_labels)
    results["baseline"] = baseline_acc
    print(f"Baseline (no perturbation) accuracy: {baseline_acc * 100:.2f}%")

    noisy_imgs = np.array([add_gaussian_noise(img, std=0.05) for img in test_images])
    noisy_acc = evaluate_accuracy(model, noisy_imgs, test_labels)
    results["gaussian_noise_std_0.05"] = noisy_acc
    print(f"Gaussian noise (std=0.05) accuracy: {noisy_acc * 100:.2f}%")

    if cv2 is not None:
        blurred_imgs = np.array([add_motion_blur(img, kernel_size=7) for img in test_images])
        blur_acc = evaluate_accuracy(model, blurred_imgs, test_labels)
        results["motion_blur_7x7"] = blur_acc
        print(f"Motion blur (7x7 kernel) accuracy: {blur_acc * 100:.2f}%")
    else:
        print("Skipping motion blur test: opencv-python not installed.")

    dark_imgs = np.array([reduce_illumination(img, factor=0.5) for img in test_images])
    dark_acc = evaluate_accuracy(model, dark_imgs, test_labels)
    results["illumination_x0.5"] = dark_acc
    print(f"Reduced illumination (x0.5) accuracy: {dark_acc * 100:.2f}%")

    return results


if __name__ == "__main__":
    print("Robustness testing script initialized.")
