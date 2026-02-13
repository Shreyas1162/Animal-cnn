"""
End-to-End CNN Image Classifier for Dog Thermal Dataset
Optimized for fast training with fewer epochs
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt
import json
from datetime import datetime

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Configuration
IMG_SIZE = 224  # Using smaller size for faster training
BATCH_SIZE = 32
EPOCHS = 10  # Reduced epochs for faster training
LEARNING_RATE = 0.001

# Paths
BASE_DIR = r'c:\CNN'
TRAIN_DIR = os.path.join(BASE_DIR, 'train_organized')
VALID_DIR = os.path.join(BASE_DIR, 'valid_organized')
TEST_DIR = os.path.join(BASE_DIR, 'test_organized')
MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'dog_thermal_classifier.h5')
HISTORY_PATH = os.path.join(BASE_DIR, 'training_history.json')

print("=" * 60)
print("CNN Image Classifier - Dog Thermal Dataset")
print("=" * 60)
print(f"Image Size: {IMG_SIZE}x{IMG_SIZE}")
print(f"Batch Size: {BATCH_SIZE}")
print(f"Epochs: {EPOCHS}")
print("=" * 60)

# Data Augmentation for training (helps with small datasets)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    zoom_range=0.2,
    fill_mode='nearest'
)

# Only rescaling for validation and test
valid_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

# Load datasets
print("\nLoading datasets...")
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

valid_generator = valid_datagen.flow_from_directory(
    VALID_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

num_classes = len(train_generator.class_indices)
print(f"\nNumber of classes: {num_classes}")
print(f"Class indices: {train_generator.class_indices}")
print(f"Training samples: {train_generator.samples}")
print(f"Validation samples: {valid_generator.samples}")
print(f"Test samples: {test_generator.samples}")

# Build efficient CNN model using Transfer Learning with MobileNetV2
# MobileNetV2 is lightweight and fast, perfect for quick training
print("\nBuilding model using MobileNetV2 (Transfer Learning)...")

# Load pre-trained MobileNetV2 without top layers
base_model = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze base model layers for faster training
base_model.trainable = False

# Build the model
model = keras.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(num_classes, activation='softmax')
])

# Compile model
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\nModel Summary:")
model.summary()

# Callbacks for efficient training
callbacks = [
    # Early stopping to prevent overfitting and save time
    EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),
    # Reduce learning rate when validation loss plateaus
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        verbose=1
    ),
    # Save best model
    ModelCheckpoint(
        MODEL_SAVE_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

# Train the model
print("\n" + "=" * 60)
print("Starting Training...")
print("=" * 60)

start_time = datetime.now()

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=valid_generator,
    callbacks=callbacks,
    verbose=1
)

end_time = datetime.now()
training_duration = (end_time - start_time).total_seconds()

print("\n" + "=" * 60)
print(f"Training completed in {training_duration:.2f} seconds ({training_duration/60:.2f} minutes)")
print("=" * 60)

# Save training history
history_dict = {
    'accuracy': [float(x) for x in history.history['accuracy']],
    'val_accuracy': [float(x) for x in history.history['val_accuracy']],
    'loss': [float(x) for x in history.history['loss']],
    'val_loss': [float(x) for x in history.history['val_loss']],
    'training_duration_seconds': training_duration,
    'epochs_trained': len(history.history['accuracy'])
}

with open(HISTORY_PATH, 'w') as f:
    json.dump(history_dict, f, indent=4)

print(f"\nTraining history saved to: {HISTORY_PATH}")

# Evaluate on test set
print("\n" + "=" * 60)
print("Evaluating on Test Set...")
print("=" * 60)

test_loss, test_accuracy = model.evaluate(test_generator, verbose=1)
print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# Plot training history
print("\nGenerating training plots...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy plot
axes[0].plot(history.history['accuracy'], label='Training Accuracy', marker='o')
axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy', marker='s')
axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Loss plot
axes[1].plot(history.history['loss'], label='Training Loss', marker='o')
axes[1].plot(history.history['val_loss'], label='Validation Loss', marker='s')
axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(BASE_DIR, 'training_plots.png')
plt.savefig(plot_path, dpi=150, bbox_inches='tight')
print(f"Training plots saved to: {plot_path}")

# Save model info
model_info = {
    'model_architecture': 'MobileNetV2 Transfer Learning',
    'image_size': IMG_SIZE,
    'batch_size': BATCH_SIZE,
    'epochs': EPOCHS,
    'num_classes': num_classes,
    'class_indices': train_generator.class_indices,
    'training_samples': train_generator.samples,
    'validation_samples': valid_generator.samples,
    'test_samples': test_generator.samples,
    'test_accuracy': float(test_accuracy),
    'test_loss': float(test_loss),
    'training_duration_seconds': training_duration,
    'model_path': MODEL_SAVE_PATH,
    'trained_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
}

model_info_path = os.path.join(BASE_DIR, 'model_info.json')
with open(model_info_path, 'w') as f:
    json.dump(model_info, f, indent=4)

print(f"Model info saved to: {model_info_path}")

print("\n" + "=" * 60)
print("MODEL READY FOR DEPLOYMENT!")
print("=" * 60)
print(f"\nModel saved at: {MODEL_SAVE_PATH}")
print(f"Test Accuracy: {test_accuracy*100:.2f}%")
print(f"Training Time: {training_duration/60:.2f} minutes")
print("\nYou can now use this model for inference!")
print("=" * 60)
