
import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# =====================================================
# 1. CONFIGURATION
# =====================================================

# Project root = parent of evaluation folder
ROOT_DIR = Path(__file__).resolve().parent.parent

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

CLASS_NAMES = [
    "garbage",
    "open_manhole",
    "pothole"
]

TEST_DIR = ROOT_DIR / "dataset" / "test"
MODEL_PATH = ROOT_DIR / "best_model.h5"
CLASS_INDICES_PATH = ROOT_DIR / "class_indices.json"

OUTPUT_DIR = Path(__file__).resolve().parent
GRADCAM_DIR = OUTPUT_DIR / "gradcam"

OUTPUT_DIR.mkdir(exist_ok=True)
GRADCAM_DIR.mkdir(exist_ok=True)


# =====================================================
# 2. CHECK REQUIRED FILES
# =====================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError("best_model.h5 not found!")

if not CLASS_INDICES_PATH.exists():
    raise FileNotFoundError("class_indices.json not found!")

if not TEST_DIR.exists():
    raise FileNotFoundError("dataset/test folder not found!")


# =====================================================
# 3. LOAD TRAINED MODEL
# =====================================================

print("\nLoading trained MobileNetV2 model...")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_INDICES_PATH, "r") as f:
    class_indices = json.load(f)

class_names = [
    name for name, index in sorted(
        class_indices.items(),
        key=lambda item: item[1]
    )
]

if class_names != CLASS_NAMES:
    raise ValueError(
        f"Expected classes {CLASS_NAMES}, but model uses {class_names}"
    )

print("Model loaded successfully!")
print("Classes:", class_names)


# =====================================================
# 4. LOAD TEST DATASET
# =====================================================

print("\nLoading unseen test dataset...")

test_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)

test_gen = test_datagen.flow_from_directory(
    str(TEST_DIR),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=CLASS_NAMES,
    shuffle=False
)

if test_gen.samples == 0:
    raise ValueError("No test images found!")

print("Test images:", test_gen.samples)


# =====================================================
# 5. MODEL PREDICTIONS
# =====================================================

print("\nPredicting test images...")

y_true = test_gen.classes

predictions = model.predict(
    test_gen,
    verbose=1
)

y_pred = np.argmax(
    predictions,
    axis=1
)


# =====================================================
# 6. ACCURACY, PRECISION, RECALL AND F1
# =====================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(CLASS_NAMES))),
    target_names=CLASS_NAMES,
    zero_division=0
)

print("\n========== EVALUATION RESULTS ==========")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(report)

with open(
    OUTPUT_DIR / "classification_report.txt",
    "w"
) as f:

    f.write("URBAN HAZARD DETECTION EVALUATION\n\n")
    f.write(f"Test Images: {test_gen.samples}\n")
    f.write(f"Accuracy: {accuracy * 100:.2f}%\n\n")
    f.write(report)


# =====================================================
# 7. CONFUSION MATRIX
# =====================================================

print("\nGenerating confusion matrix...")

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(CLASS_NAMES)))
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES
)

fig, ax = plt.subplots(figsize=(9, 7))

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    xticks_rotation=30,
    colorbar=False
)

plt.title("MobileNetV2 - Hazard Detection Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()

print("Confusion matrix saved!")


# =====================================================
# 8. TRAINING AND VALIDATION CURVES
# =====================================================

training_plot = ROOT_DIR / "training_results.png"

if training_plot.exists():

    print("\nExisting training/validation curves found.")

else:

    print("\nWARNING: training_results.png not found.")


# =====================================================
# 9. GRAD-CAM SETUP
# =====================================================

print("\nSetting up Grad-CAM...")

# Locate MobileNetV2 nested model
base_model = None

for layer in model.layers:

    if isinstance(layer, tf.keras.Model):

        try:
            layer.get_layer("out_relu")
            base_model = layer
            break

        except ValueError:
            continue

if base_model is None:
    raise ValueError("MobileNetV2 base model not found!")

# Create feature extractor ending at final convolutional activation
feature_extractor = tf.keras.Model(
    inputs=base_model.input,
    outputs=base_model.get_layer("out_relu").output
)

# Get classification head layers after MobileNetV2
base_index = model.layers.index(base_model)

head_layers = model.layers[base_index + 1:]


# =====================================================
# 10. GENERATE GRAD-CAM HEATMAP
# =====================================================

def generate_gradcam(image_array, class_index):

    image_tensor = tf.convert_to_tensor(
        image_array,
        dtype=tf.float32
    )

    with tf.GradientTape() as tape:

        # Extract convolutional feature maps
        features = feature_extractor(
            image_tensor,
            training=False
        )

        tape.watch(features)

        # Pass features through original classification head
        x = features

        for layer in head_layers:
            x = layer(x, training=False)

        class_score = x[:, class_index]

    gradients = tape.gradient(
        class_score,
        features
    )

    if gradients is None:
        raise ValueError("Could not calculate Grad-CAM gradients!")

    # Average gradients spatially
    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    feature_maps = features[0]

    heatmap = tf.reduce_sum(
        feature_maps * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(
        heatmap,
        0
    )

    heatmap = tf.math.divide_no_nan(
        heatmap,
        tf.reduce_max(heatmap)
    )

    return heatmap.numpy()


# =====================================================
# 11. SAVE GRAD-CAM VISUALIZATIONS
# =====================================================

def save_gradcam(image_path, image_array, predicted_class, index):

    heatmap = generate_gradcam(
        image_array,
        predicted_class
    )

    # Resize heatmap
    heatmap_image = Image.fromarray(
        np.uint8(heatmap * 255)
    )

    heatmap_image = heatmap_image.resize(
        IMG_SIZE,
        Image.Resampling.BILINEAR
    )

    heatmap = np.array(heatmap_image) / 255.0

    # Original image
    original = Image.open(image_path).convert("RGB")
    original = original.resize(IMG_SIZE)

    original_array = np.array(original)

    # Color heatmap
    cmap = plt.get_cmap("jet")

    colored_heatmap = cmap(heatmap)[:, :, :3]

    colored_heatmap = np.uint8(
        colored_heatmap * 255
    )

    # Overlay
    overlay = np.uint8(
        0.6 * original_array +
        0.4 * colored_heatmap
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(14, 5)
    )

    axes[0].imshow(original_array)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title(
        f"Predicted: {CLASS_NAMES[predicted_class]}"
    )
    axes[2].axis("off")

    plt.tight_layout()

    plt.savefig(
        GRADCAM_DIR / f"gradcam_{index}.png",
        dpi=200
    )

    plt.close()


# =====================================================
# 12. GENERATE GRAD-CAM FOR TEST IMAGES
# =====================================================

print("\nGenerating Grad-CAM heatmaps...")

for index, image_path in enumerate(test_gen.filepaths):

    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMG_SIZE
    )

    image_array = tf.keras.utils.img_to_array(image)

    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    predicted_class = int(y_pred[index])

    save_gradcam(
        image_path,
        image_array,
        predicted_class,
        index
    )

    if (index + 1) % 10 == 0:

        print(
            f"Generated {index + 1}/{test_gen.samples}"
        )


# =====================================================
# 13. SAVE FINAL EVALUATION SUMMARY
# =====================================================

with open(
    OUTPUT_DIR / "evaluation_results.txt",
    "w"
) as f:

    f.write("URBAN HAZARD DETECTION SYSTEM\n")
    f.write("FINAL EVALUATION RESULTS\n\n")

    f.write(f"Model: MobileNetV2\n")
    f.write(f"Test Images: {test_gen.samples}\n")
    f.write(f"Accuracy: {accuracy * 100:.2f}%\n\n")

    f.write("Classes:\n")

    for name in CLASS_NAMES:
        f.write(f"- {name}\n")

    f.write("\nClassification Report:\n")
    f.write(report)

    f.write("\nConfusion Matrix:\n")
    f.write(str(cm))


print("\n====================================")
print("EVALUATION COMPLETED SUCCESSFULLY!")
print("====================================")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nGenerated files:")
print("evaluation/classification_report.txt")
print("evaluation/confusion_matrix.png")
print("evaluation/evaluation_results.txt")
print("evaluation/gradcam/")

