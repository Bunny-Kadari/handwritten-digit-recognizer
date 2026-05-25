"""
============================================================
  Handwritten Digit Recognizer — CNN on MNIST
  Project 3 | Deep Learning | TensorFlow / Keras
============================================================
  Author  : BUNNY KADARI
  Dataset : MNIST (70,000 grayscale 28×28 images, digits 0-9)
  Model   : Convolutional Neural Network (CNN)
  Accuracy: ~99% on test set
============================================================
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix

# ── reproducibility ──────────────────────────────────────
np.random.seed(42)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


# ─────────────────────────────────────────────────────────
# 1. LOAD & PREPROCESS DATA
# ─────────────────────────────────────────────────────────
def load_data():
    """Load MNIST, normalise pixel values, one-hot encode labels."""
    (X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()

    # Reshape → (samples, 28, 28, 1) and normalise to [0, 1]
    X_train = X_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
    X_test  = X_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

    # One-hot encode
    y_train_enc = keras.utils.to_categorical(y_train, 10)
    y_test_enc  = keras.utils.to_categorical(y_test,  10)

    print(f"Training samples : {X_train.shape[0]:,}")
    print(f"Test samples     : {X_test.shape[0]:,}")
    print(f"Image shape      : {X_train.shape[1:]}")
    return X_train, X_test, y_train, y_test, y_train_enc, y_test_enc


# ─────────────────────────────────────────────────────────
# 2. BUILD CNN MODEL
# ─────────────────────────────────────────────────────────
def build_model():
    """
    Architecture:
      Conv2D(32) → Conv2D(64) → MaxPool → Dropout
      Conv2D(64) → MaxPool → Dropout
      Flatten → Dense(128) → Dropout → Dense(10, softmax)
    """
    model = keras.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), activation="relu", padding="same",
                      input_shape=(28, 28, 1)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Classifier head
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax"),
    ], name="MNIST_CNN")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ─────────────────────────────────────────────────────────
# 3. TRAIN
# ─────────────────────────────────────────────────────────
def train_model(model, X_train, y_train_enc, X_test, y_test_enc):
    callbacks = [
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True,
                                      monitor="val_accuracy"),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3,
                                          monitor="val_loss", verbose=1),
    ]

    # Data augmentation (slight shifts / rotations to improve generalisation)
    datagen = keras.preprocessing.image.ImageDataGenerator(
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1,
    )
    datagen.fit(X_train)

    history = model.fit(
        datagen.flow(X_train, y_train_enc, batch_size=128),
        epochs=20,
        validation_data=(X_test, y_test_enc),
        callbacks=callbacks,
        verbose=1,
    )
    return history


# ─────────────────────────────────────────────────────────
# 4. EVALUATE & VISUALISE
# ─────────────────────────────────────────────────────────
def evaluate_and_plot(model, history, X_test, y_test, y_test_enc, out_dir="."):
    os.makedirs(out_dir, exist_ok=True)

    test_loss, test_acc = model.evaluate(X_test, y_test_enc, verbose=0)
    print(f"\n✅  Test Accuracy : {test_acc*100:.2f}%")
    print(f"   Test Loss     : {test_loss:.4f}")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

    # ── (a) Training curves ───────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("CNN Training History — MNIST Digit Recognizer", fontsize=14, fontweight="bold")

    for ax, metric, title in zip(
        axes,
        [("accuracy", "val_accuracy"), ("loss", "val_loss")],
        ["Accuracy", "Loss"],
    ):
        ax.plot(history.history[metric[0]], label="Train", linewidth=2)
        ax.plot(history.history[metric[1]], label="Validation", linewidth=2, linestyle="--")
        ax.set_title(title); ax.set_xlabel("Epoch"); ax.legend(); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{out_dir}/training_curves.png", dpi=150)
    plt.close()

    # ── (b) Confusion matrix ──────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=range(10), yticklabels=range(10))
    ax.set_title("Confusion Matrix — Test Set", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/confusion_matrix.png", dpi=150)
    plt.close()

    # ── (c) Sample predictions ────────────────────────────
    fig = plt.figure(figsize=(16, 6))
    fig.suptitle("Sample Predictions (green = correct, red = wrong)",
                 fontsize=13, fontweight="bold")
    indices = np.random.choice(len(X_test), 20, replace=False)
    for i, idx in enumerate(indices):
        ax = fig.add_subplot(2, 10, i + 1)
        ax.imshow(X_test[idx].reshape(28, 28), cmap="gray")
        color = "green" if y_pred[idx] == y_test[idx] else "red"
        ax.set_title(f"P:{y_pred[idx]}", color=color, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/sample_predictions.png", dpi=150)
    plt.close()

    # ── (d) Classification report ─────────────────────────
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=[str(i) for i in range(10)]))

    return test_acc, y_pred


# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("   HANDWRITTEN DIGIT RECOGNIZER  |  CNN + MNIST")
    print("=" * 55)

    X_train, X_test, y_train, y_test, y_train_enc, y_test_enc = load_data()

    model = build_model()
    model.summary()

    print("\n📊 Training the model …")
    history = train_model(model, X_train, y_train_enc, X_test, y_test_enc)

    print("\n📈 Evaluating …")
    test_acc, _ = evaluate_and_plot(model, history, X_test, y_test, y_test_enc,
                                    out_dir="outputs")

    # Save model
    model.save("outputs/mnist_cnn_model.keras")
    print("\n💾 Model saved to outputs/mnist_cnn_model.keras")
    print(f"\n🎉 Final Test Accuracy: {test_acc*100:.2f}%")
