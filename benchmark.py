import os
import tensorflow as tf
from preprocessing import Config
from dataset import get_datasets

# Models below use tf.keras.applications with ImageNet weights, matching
# Section 4.5 ("Baseline Model Configuration and Fair Comparison").
_KERAS_APPLICATION_MODELS = {
    "resnet50": tf.keras.applications.ResNet50,
    "mobilenetv2": tf.keras.applications.MobileNetV2,
    "mobilenetv3": tf.keras.applications.MobileNetV3Large,
    "vgg16": tf.keras.applications.VGG16,
    "xception": tf.keras.applications.Xception,
    "efficientnetb0": tf.keras.applications.EfficientNetB0,
}

# squeezenet/shufflenetv2/mobilevit (paper Table 11) have no tf.keras.applications
# entry, so they are implemented from scratch in lightweight_architectures.py
# and trained here without ImageNet pretraining (unlike the tf.keras.applications
# models below, which load ImageNet weights per Section 4.5). This is a
# reproducibility caveat: re-verify Table 11's accuracy/parameter numbers for
# these three models against this codebase before publishing, since the paper's
# reported figures may have come from pretrained torch/timm checkpoints instead.
from lightweight_architectures import CUSTOM_MODEL_BUILDERS as _CUSTOM_MODELS


def build_benchmark_model(name="resnet50"):
    input_shape = (Config.IMG_SIZE, Config.IMG_SIZE, 3)

    if name in _CUSTOM_MODELS:
        return _CUSTOM_MODELS[name](input_shape, Config.NUM_CLASSES)

    if name not in _KERAS_APPLICATION_MODELS:
        raise ValueError(f"Unknown benchmark model: {name}")

    inputs = tf.keras.layers.Input(shape=input_shape)
    base_cls = _KERAS_APPLICATION_MODELS[name]
    base = base_cls(include_top=False, weights="imagenet", input_tensor=inputs)

    x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
    x = tf.keras.layers.Dropout(Config.DROPOUT_RATE)(x)
    outputs = tf.keras.layers.Dense(Config.NUM_CLASSES, activation="softmax")(x)
    return tf.keras.models.Model(inputs, outputs, name=name)

def run_benchmark(train_ds=None, val_ds=None, class_weights=None):
    """Trains each baseline under the same pipeline as CNN-GRU (Table 11)."""
    print("Running baseline benchmarks...")
    if train_ds is None or val_ds is None:
        train_ds, val_ds, _, _ = get_datasets()
    class_weights = class_weights or Config.CLASS_WEIGHTS

    models_to_test = [
        "squeezenet", "shufflenetv2", "mobilenetv2", "mobilenetv3",
        "mobilevit", "efficientnetb0", "xception", "resnet50", "vgg16",
    ]
    for m in models_to_test:
        if m not in _KERAS_APPLICATION_MODELS and m not in _CUSTOM_MODELS:
            print(f"Skipping {m}: no implementation available (see NOTE above).")
            continue
        model = build_benchmark_model(m)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=Config.LEARNING_RATE),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )
        print(f"Initialized {m} successfully. Parameter count: {model.count_params():,}")

        if train_ds is not None and val_ds is not None:
            callbacks = [
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
            ]
            model.fit(
                train_ds, validation_data=val_ds, epochs=Config.EPOCHS,
                class_weight=class_weights, callbacks=callbacks, verbose=2
            )

if __name__ == "__main__":
    run_benchmark()
