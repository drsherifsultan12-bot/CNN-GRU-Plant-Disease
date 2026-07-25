import numpy as np
import tensorflow as tf
from preprocessing import Config
from model import create_cnn_gru_model
from dataset import get_datasets

def train_model():
    print("\n=======================================================")
    print(" Starting CNN-GRU Model Training...")
    print(f" Target Directory: {Config.WEIGHTS_DIR}")
    print("=======================================================")

    model = create_cnn_gru_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=Config.LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    checkpoint_best_model = tf.keras.callbacks.ModelCheckpoint(
        filepath=Config.BEST_MODEL_PATH,
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        save_weights_only=False,
        verbose=1,
    )

    checkpoint_best_weights = tf.keras.callbacks.ModelCheckpoint(
        filepath=Config.BEST_WEIGHTS_PATH,
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        save_weights_only=True,
        verbose=1,
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6, verbose=1
    )
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=5, restore_best_weights=True, verbose=1
    )

    callbacks = [checkpoint_best_model, checkpoint_best_weights, reduce_lr, early_stop]
    train_ds, val_ds, x_val, y_val = get_datasets()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=Config.EPOCHS,
        class_weight=Config.CLASS_WEIGHTS,
        callbacks=callbacks,
        verbose=1
    )

    model.save(Config.FINAL_MODEL_PATH)

    print("\n Training Complete! Weights saved successfully:")
    print(f"  ├── Best Model:   {Config.BEST_MODEL_PATH}")
    print(f"  ├── Best Weights: {Config.BEST_WEIGHTS_PATH}")
    print(f"  └── Final Model:  {Config.FINAL_MODEL_PATH}")

    return model, val_ds, x_val, y_val