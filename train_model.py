import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import matplotlib.pyplot as plt
import json
import os


os.environ['CUDA_VISIBLE_DEVICES'] = '-1'


IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32
EPOCHS      = 20
DATASET_DIR = "dataset"


CLASS_NAMES = ["garbage", "open_manhole", "pothole"]


train_datagen = ImageDataGenerator(
    rescale            = 1./255,
    rotation_range     = 20,
    width_shift_range  = 0.2,
    height_shift_range = 0.2,
    shear_range        = 0.2,
    zoom_range         = 0.2,
    horizontal_flip    = True,
    fill_mode          = 'nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    f"{DATASET_DIR}/train",
    target_size = IMG_SIZE,
    batch_size  = BATCH_SIZE,
    class_mode  = 'categorical'
)

val_gen = val_datagen.flow_from_directory(
    f"{DATASET_DIR}/val",
    target_size = IMG_SIZE,
    batch_size  = BATCH_SIZE,
    class_mode  = 'categorical'
)

# ─Save class indices
with open("class_indices.json", "w") as f:
    json.dump(train_gen.class_indices, f)

print("Classes found:", train_gen.class_indices)
print("Train images :", train_gen.samples)
print("Val images   :", val_gen.samples)

# ── Sanity check ────────────────────────────────────────
if train_gen.samples == 0:
    print("\n ERROR: No images found in dataset/train/")
    print("Check your folder structure and image paths.")
    exit()

# ── Build model
base_model = MobileNetV2(
    weights     = 'imagenet',
    include_top = False,
    input_shape = (224, 224, 3)
)
base_model.trainable = False

x= base_model.output
x= GlobalAveragePooling2D()(x)
x= Dropout(0.3)(x)
x= Dense(128, activation='relu')(x)
x= Dropout(0.3)(x)
predictions = Dense(3, activation='softmax')(x)  # 3 classes

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001),
    loss      = 'categorical_crossentropy',
    metrics   = ['accuracy']
)

model.summary()

# ── Callbacks
checkpoint = ModelCheckpoint(
    'best_model.h5',
    monitor          = 'val_accuracy',
    save_best_only   = True,
    verbose          = 1
)

early_stop = EarlyStopping(
    monitor              = 'val_accuracy',
    patience             = 5,
    restore_best_weights = True,
    verbose              = 1
)

#  Phase 1: Train top layers only 
print("\n--- Phase 1: Training top layers (base frozen) ---")
history1 = model.fit(
    train_gen,
    epochs          = 10,
    validation_data = val_gen,
    callbacks       = [checkpoint, early_stop]
)

# ── Phase 2: Fine-tune last 30 layers 
print("\n--- Phase 2: Fine-tuning last 30 layers ---")
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss      = 'categorical_crossentropy',
    metrics   = ['accuracy']
)

history2 = model.fit(
    train_gen,
    epochs          = EPOCHS,
    validation_data = val_gen,
    callbacks       = [checkpoint, early_stop]
)

# ── Plot & save results ──────────────────────────────────
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history2.history['accuracy'],     label='Train Accuracy')
plt.plot(history2.history['val_accuracy'], label='Val Accuracy')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history2.history['loss'],     label='Train Loss')
plt.plot(history2.history['val_loss'], label='Val Loss')
plt.title('Loss')
plt.xlabel('Epoch')
plt.legend()

plt.tight_layout()
plt.savefig('training_results.png')
plt.show()

print("\n✅ Training complete!")
print(" Model saved as:         best_model.h5")
print(" Class indices saved as: class_indices.json")
print(" Training plot saved as: training_results.png")
