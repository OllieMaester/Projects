"""
Chest X-Ray Pneumonia Classifier
=================================
A deep learning classifier using MobileNetV2 transfer learning to detect
pneumonia from chest X-ray images.

Features:
    - Transfer learning with MobileNetV2 (ImageNet weights)
    - Class weight balancing for imbalanced dataset
    - Data augmentation for training robustness
    - Grad-CAM visualization for model interpretability
    - Automated training curve & confusion matrix plots

Usage:
    python pneumonia_classifier.py          # Train the model
    python pneumonia_classifier.py --eval   # Evaluate a saved model on the test set
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, applications
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, 'chest_xray', 'train')
VAL_DIR   = os.path.join(BASE_DIR, 'chest_xray', 'val')
TEST_DIR  = os.path.join(BASE_DIR, 'chest_xray', 'test')

# Hyperparameters
IMAGE_SIZE    = 224           # MobileNetV2 native input size
BATCH_SIZE    = 16            # Smaller batch for CPU training
EPOCHS        = 15            # Max epochs (EarlyStopping may stop sooner)
LEARNING_RATE = 1e-4
FINE_TUNE_LR  = 1e-5          # Lower LR for fine-tuning phase

# Output paths
MODEL_SAVE_PATH       = os.path.join(BASE_DIR, 'pneumonia_model.keras')
HISTORY_PLOT_PATH     = os.path.join(BASE_DIR, 'training_history.png')
CONFUSION_MATRIX_PATH = os.path.join(BASE_DIR, 'confusion_matrix.png')
REPORT_PATH           = os.path.join(BASE_DIR, 'classification_report.txt')
GRADCAM_SAMPLE_PATH   = os.path.join(BASE_DIR, 'gradcam_sample.png')


# ============================================================
# 2. DATA LOADING & AUGMENTATION
# ============================================================

def create_data_generators():
    """Create training (with augmentation), validation, and test data generators."""
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    # Training generator — includes data augmentation to reduce overfitting
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest',
    )

    # Validation & test generators — only rescale, NO augmentation
    test_val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary',
    )

    val_gen = test_val_datagen.flow_from_directory(
        VAL_DIR,
        target_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary',
    )

    test_gen = test_val_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=False,  # Keep order for evaluation metrics
    )

    print(f"\nClass indices: {train_gen.class_indices}")
    print(f"Training samples:   {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    print(f"Test samples:       {test_gen.samples}\n")

    return train_gen, val_gen, test_gen


# ============================================================
# 3. CLASS WEIGHT COMPUTATION
# ============================================================

def compute_class_weights(train_gen):
    """Compute class weights to handle dataset imbalance (NORMAL vs PNEUMONIA)."""
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.unique(train_gen.classes)
    weights = compute_class_weight('balanced', classes=classes, y=train_gen.classes)
    class_weights = dict(zip(classes, weights))

    print(f"Class weights: {class_weights}")
    # Map to labels for readability
    idx_to_label = {v: k for k, v in train_gen.class_indices.items()}
    for idx, w in class_weights.items():
        print(f"  {idx_to_label[idx]}: {w:.3f}")

    return class_weights


# ============================================================
# 4. MODEL DEFINITION — MobileNetV2 Transfer Learning
# ============================================================

def build_model():
    """
    Build a transfer learning model using MobileNetV2 as feature extractor.

    Architecture:
        MobileNetV2 (frozen) → GlobalAveragePooling2D
        → Dense(256, ReLU) → BatchNorm → Dropout(0.5)
        → Dense(1, Sigmoid)
    """
    # Load MobileNetV2 with ImageNet weights, exclude top classification layer
    base_model = applications.MobileNetV2(
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        include_top=False,
        weights='imagenet',
    )

    # Freeze the base model initially (feature extraction phase)
    base_model.trainable = False

    # Build custom classification head
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid'),  # Binary output
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy'],
    )

    print("\n" + "=" * 60)
    print("  MODEL ARCHITECTURE (Feature Extraction Phase)")
    print("=" * 60)
    model.summary()

    return model, base_model


def unfreeze_and_fine_tune(model, base_model, num_layers_to_unfreeze=30):
    """
    Unfreeze the top layers of MobileNetV2 for fine-tuning.
    Uses a lower learning rate to avoid destroying pre-trained features.
    """
    base_model.trainable = True

    # Freeze all layers except the last `num_layers_to_unfreeze`
    for layer in base_model.layers[:-num_layers_to_unfreeze]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
        loss='binary_crossentropy',
        metrics=['accuracy'],
    )

    trainable = sum(1 for layer in model.layers for sublayer in
                    (layer.layers if hasattr(layer, 'layers') else [layer])
                    if sublayer.trainable)
    print(f"\nFine-tuning: unfroze top {num_layers_to_unfreeze} layers of MobileNetV2")
    print(f"Total trainable params now: {model.count_params():,}")

    return model


# ============================================================
# 5. TRAINING
# ============================================================

def train_model(model, base_model, train_gen, val_gen, class_weights):
    """
    Two-phase training:
      Phase 1: Feature extraction (base frozen)
      Phase 2: Fine-tuning (top layers unfrozen, lower LR)
    """
    # --- Phase 1: Feature Extraction ---
    print("\n" + "=" * 60)
    print("  PHASE 1: FEATURE EXTRACTION (base model frozen)")
    print("=" * 60)

    phase1_callbacks = [
        callbacks.EarlyStopping(
            monitor='val_loss', patience=3,
            restore_best_weights=True, verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=2,
            min_lr=1e-7, verbose=1,
        ),
    ]

    history1 = model.fit(
        train_gen,
        epochs=8,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=phase1_callbacks,
    )

    # --- Phase 2: Fine-Tuning ---
    print("\n" + "=" * 60)
    print("  PHASE 2: FINE-TUNING (top layers unfrozen)")
    print("=" * 60)

    model = unfreeze_and_fine_tune(model, base_model)

    phase2_callbacks = [
        callbacks.EarlyStopping(
            monitor='val_loss', patience=4,
            restore_best_weights=True, verbose=1,
        ),
        callbacks.ModelCheckpoint(
            MODEL_SAVE_PATH, monitor='val_loss',
            save_best_only=True, verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=2,
            min_lr=1e-7, verbose=1,
        ),
    ]

    history2 = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=phase2_callbacks,
    )

    # Merge histories
    combined_history = {}
    for key in history1.history:
        combined_history[key] = history1.history[key] + history2.history[key]

    return combined_history


# ============================================================
# 6. VISUALIZATION
# ============================================================

def plot_training_history(history):
    """Save accuracy & loss curves as a PNG."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    ax1.plot(history['accuracy'], label='Train Accuracy', linewidth=2)
    ax1.plot(history['val_accuracy'], label='Val Accuracy', linewidth=2)
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Loss
    ax2.plot(history['loss'], label='Train Loss', linewidth=2)
    ax2.plot(history['val_loss'], label='Val Loss', linewidth=2)
    ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(HISTORY_PLOT_PATH, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Training history plot saved to: {HISTORY_PLOT_PATH}")


def plot_confusion_matrix(y_true, y_pred, class_labels):
    """Save a styled confusion matrix heatmap as a PNG."""
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_labels, yticklabels=class_labels,
        annot_kws={'size': 16},
    )
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=13)
    plt.ylabel('True Label', fontsize=13)
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to: {CONFUSION_MATRIX_PATH}")


# ============================================================
# 7. GRAD-CAM
# ============================================================

def generate_gradcam(model, img_array, class_index=None):
    """
    Generate a Grad-CAM heatmap for the given image.

    Args:
        model: Keras model
        img_array: Preprocessed image array (1, H, W, 3)
        class_index: Target class index (None = predicted class)

    Returns:
        heatmap: Numpy array of shape (H, W) normalized to [0, 1]
    """
    # Get the base model (MobileNetV2) — it's the first layer in Sequential
    base_model_layer = model.layers[0]

    # Find the last conv layer in MobileNetV2
    last_conv_layer_name = None
    for layer in reversed(base_model_layer.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer_name = layer.name
            break

    if last_conv_layer_name is None:
        print("Warning: Could not find a Conv2D layer for Grad-CAM")
        return np.zeros((IMAGE_SIZE, IMAGE_SIZE))

    # Build a model that outputs both conv layer activations and predictions
    grad_model = tf.keras.Model(
        inputs=base_model_layer.input,
        outputs=[
            base_model_layer.get_layer(last_conv_layer_name).output,
            base_model_layer.output,
        ]
    )

    # Build the classifier portion (everything after the base model)
    classifier_input = tf.keras.Input(shape=base_model_layer.output.shape[1:])
    x = classifier_input
    for layer in model.layers[1:]:
        x = layer(x)
    classifier_model = tf.keras.Model(inputs=classifier_input, outputs=x)

    # Compute gradients
    with tf.GradientTape() as tape:
        conv_outputs, base_output = grad_model(img_array)
        # Pool spatial dimensions to feed into classifier
        pooled = tf.keras.layers.GlobalAveragePooling2D()(base_output)
        predictions = classifier_model(pooled[tf.newaxis, ...] if len(pooled.shape) == 1 else pooled)

        if class_index is None:
            class_index = 1 if predictions[0][0] > 0.5 else 0

        # For binary sigmoid, use the output directly
        loss = predictions[0][0] if class_index == 1 else (1 - predictions[0][0])

    # Get gradients of the loss w.r.t. conv layer outputs
    grads = tape.gradient(loss, conv_outputs)

    if grads is None:
        print("Warning: Gradients are None — Grad-CAM unavailable")
        return np.zeros((IMAGE_SIZE, IMAGE_SIZE))

    # Global average pooling of gradients
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight the conv outputs by the pooled gradients
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # ReLU and normalize
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()

    # Resize to image size
    heatmap = tf.image.resize(
        heatmap[..., tf.newaxis], (IMAGE_SIZE, IMAGE_SIZE)
    ).numpy().squeeze()

    return heatmap


def save_gradcam_samples(model, test_gen, num_samples=4):
    """Generate Grad-CAM visualizations for sample test images."""
    test_gen.reset()
    batch_x, batch_y = next(iter(test_gen))

    fig, axes = plt.subplots(2, num_samples, figsize=(4 * num_samples, 8))
    class_labels = {v: k for k, v in test_gen.class_indices.items()}

    for i in range(min(num_samples, len(batch_x))):
        img = batch_x[i]
        true_label = class_labels[int(batch_y[i])]

        # Prediction
        pred_prob = model.predict(img[np.newaxis, ...], verbose=0)[0][0]
        pred_label = 'PNEUMONIA' if pred_prob > 0.5 else 'NORMAL'
        confidence = pred_prob if pred_prob > 0.5 else 1 - pred_prob

        # Original image
        axes[0, i].imshow(img)
        color = 'green' if pred_label == true_label else 'red'
        axes[0, i].set_title(
            f'True: {true_label}\nPred: {pred_label} ({confidence:.1%})',
            fontsize=10, color=color, fontweight='bold'
        )
        axes[0, i].axis('off')

        # Grad-CAM overlay
        try:
            heatmap = generate_gradcam(model, img[np.newaxis, ...])
            axes[1, i].imshow(img)
            axes[1, i].imshow(heatmap, cmap='jet', alpha=0.4)
            axes[1, i].set_title('Grad-CAM', fontsize=10, fontweight='bold')
        except Exception as e:
            axes[1, i].text(0.5, 0.5, f'Grad-CAM\nunavailable',
                          ha='center', va='center', transform=axes[1, i].transAxes)
        axes[1, i].axis('off')

    plt.suptitle('Model Predictions with Grad-CAM Visualization',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(GRADCAM_SAMPLE_PATH, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Grad-CAM samples saved to: {GRADCAM_SAMPLE_PATH}")


# ============================================================
# 8. EVALUATION
# ============================================================

def evaluate_model(model, test_gen):
    """Evaluate the trained model on the test set and save metrics."""
    from sklearn.metrics import classification_report, confusion_matrix

    # Overall accuracy & loss
    test_loss, test_accuracy = model.evaluate(test_gen)

    print(f"\n{'=' * 60}")
    print(f"  TEST RESULTS")
    print(f"{'=' * 60}")
    print(f"  Loss:     {test_loss:.4f}")
    print(f"  Accuracy: {test_accuracy:.4f}  ({test_accuracy * 100:.1f}%)")
    print(f"{'=' * 60}\n")

    # Detailed classification report
    y_true = test_gen.classes
    y_pred_prob = model.predict(test_gen)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()

    class_labels = list(test_gen.class_indices.keys())

    report = classification_report(y_true, y_pred, target_names=class_labels)
    print("Classification Report:")
    print(report)

    # Save report to file
    with open(REPORT_PATH, 'w') as f:
        f.write("CHEST X-RAY PNEUMONIA CLASSIFIER — TEST RESULTS\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Test Loss:     {test_loss:.4f}\n")
        f.write(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy * 100:.1f}%)\n\n")
        f.write("Classification Report:\n")
        f.write(report + "\n")
        f.write(f"Confusion Matrix:\n")
        cm = confusion_matrix(y_true, y_pred)
        f.write(f"  {'':>12} {'Pred NORMAL':>12} {'Pred PNEUMONIA':>14}\n")
        f.write(f"  {'True NORMAL':>12} {cm[0][0]:>12} {cm[0][1]:>14}\n")
        f.write(f"  {'True PNEUM.':>12} {cm[1][0]:>12} {cm[1][1]:>14}\n")
    print(f"Classification report saved to: {REPORT_PATH}")

    # Plot confusion matrix
    plot_confusion_matrix(y_true, y_pred, class_labels)

    # Generate Grad-CAM samples
    try:
        save_gradcam_samples(model, test_gen)
    except Exception as e:
        print(f"Note: Grad-CAM sample generation encountered an issue: {e}")

    return test_loss, test_accuracy


# ============================================================
# 9. MAIN
# ============================================================

def main():
    eval_only = '--eval' in sys.argv

    print("=" * 60)
    print("  CHEST X-RAY PNEUMONIA CLASSIFIER (MobileNetV2)")
    print("=" * 60)

    # Verify data directories exist
    for name, path in [('Train', TRAIN_DIR), ('Val', VAL_DIR), ('Test', TEST_DIR)]:
        if not os.path.isdir(path):
            print(f"ERROR: {name} directory not found at: {path}")
            print("Please ensure the chest_xray dataset is extracted correctly.")
            sys.exit(1)

    # Create data generators
    train_gen, val_gen, test_gen = create_data_generators()

    if eval_only:
        # --- Evaluation-only mode ---
        if not os.path.exists(MODEL_SAVE_PATH):
            print(f"ERROR: No saved model found at: {MODEL_SAVE_PATH}")
            print("Train the model first by running without --eval.")
            sys.exit(1)
        print(f"Loading saved model from: {MODEL_SAVE_PATH}")
        model = tf.keras.models.load_model(MODEL_SAVE_PATH)
        evaluate_model(model, test_gen)
    else:
        # --- Full training pipeline ---
        # Compute class weights for imbalanced dataset
        class_weights = compute_class_weights(train_gen)

        # Build and train model (two-phase)
        model, base_model = build_model()
        history = train_model(model, base_model, train_gen, val_gen, class_weights)

        # Save training history plot
        plot_training_history(history)

        print(f"\nModel saved to: {MODEL_SAVE_PATH}")
        print("\nEvaluating on test set...")
        evaluate_model(model, test_gen)

        print("\n" + "=" * 60)
        print("  TRAINING COMPLETE!")
        print("=" * 60)
        print(f"  Model:            {MODEL_SAVE_PATH}")
        print(f"  Training curves:  {HISTORY_PLOT_PATH}")
        print(f"  Confusion matrix: {CONFUSION_MATRIX_PATH}")
        print(f"  Report:           {REPORT_PATH}")
        print(f"  Grad-CAM samples: {GRADCAM_SAMPLE_PATH}")
        print("=" * 60)


if __name__ == '__main__':
    main()