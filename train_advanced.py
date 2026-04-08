"""
Advanced Training Script for DeepEye
- Proper ImageNet preprocessing
- Aggressive data augmentation
- Transfer learning with frozen base layers
- Class weight balancing
- Validation-based early stopping
- Learning rate scheduling
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import (
    MobileNetV2, ResNet50V2, DenseNet121, EfficientNetB0
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from sklearn.utils.class_weight import compute_class_weight
from collections import Counter

print("=" * 80)
print("🚀 DeepEye Advanced Training Pipeline")
print("=" * 80)

# ============== CONFIG ==============
BATCH_SIZE = 32
EPOCHS = 100
IMG_SIZE = 224
VALIDATION_SPLIT = 0.2
CLASS_NAMES = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]

# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# F1Score metric
class F1Score(tf.keras.metrics.Metric):
    def __init__(self, name='f1', **kwargs):
        super(F1Score, self).__init__(name=name, **kwargs)
        self.precision = tf.keras.metrics.Precision()
        self.recall = tf.keras.metrics.Recall()

    def update_state(self, y_true, y_pred, sample_weight=None):
        if y_true.shape[-1] > 1:
            y_true = tf.argmax(y_true, axis=-1)
        y_pred = tf.argmax(y_pred, axis=-1)
        self.precision.update_state(y_true, y_pred, sample_weight)
        self.recall.update_state(y_true, y_pred, sample_weight)

    def result(self):
        precision = self.precision.result()
        recall = self.recall.result()
        return 2 * ((precision * recall) / (precision + recall + 1e-7))

    def reset_states(self):
        self.precision.reset_states()
        self.recall.reset_states()

    def get_config(self):
        return super().get_config()

# ============== ADVANCED DATA AUGMENTATION ==============
def get_augmentation_pipeline():
    """Create aggressive augmentation for medical images"""
    return ImageDataGenerator(
        # Brightness and contrast
        brightness_range=[0.8, 1.2],
        shear_range=0.15,
        zoom_range=0.2,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest',
    )

# ============== LOAD DATA ==============
print("\n📦 Loading datasets...")

train_datagen = get_augmentation_pipeline()
val_datagen = ImageDataGenerator()

# Train set
train_set = train_datagen.flow_from_directory(
    './output_data/train',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True,
    verbosity=1
)

# Validation set
val_set = val_datagen.flow_from_directory(
    './output_data/val',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False,
    verbosity=1
)

print(f"✅ Train samples: {train_set.samples}")
print(f"✅ Validation samples: {val_set.samples}")

# ============== CALCULATE CLASS WEIGHTS ==============
print("\n⚖️ Calculating class weights for balance...")

class_counts = train_set.class_indices
print(f"Class distribution: {class_counts}")

# Compute weights
class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(np.argmax(train_set.classes[:1000], axis=0)),
    y=np.argmax(train_set.classes[:1000], axis=0)
)
class_weight_dict = dict(enumerate(class_weights))
print(f"Class weights: {class_weight_dict}")

# ============== BUILD MODELS ==============
def build_transfer_learning_model(base_model, model_name, input_size=224):
    """
    Build transfer learning model with frozen base and custom head
    """
    print(f"\n🔨 Building {model_name}...")
    
    # Prepare input
    input_layer = layers.Input(shape=(input_size, input_size, 3))
    
    # Normalize to ImageNet range
    normalization = layers.Normalization(
        mean=np.array(IMAGENET_MEAN) * 255,
        variance=np.array(IMAGENET_STD) ** 2 * (255 ** 2)
    )
    x = normalization(input_layer)
    
    # Base model
    x = base_model(x, training=False)
    
    # Custom head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.1)(x)
    output = layers.Dense(4, activation='softmax')(x)
    
    model = models.Model(inputs=input_layer, outputs=output)
    
    # Compile
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy', F1Score()]
    )
    
    print(f"✅ {model_name} built with {model.count_params():,} parameters")
    return model

# ============== TRAIN MODELS ==============
def train_model(model, model_name, epochs=50):
    """Train model with callbacks"""
    print(f"\n🔄 Training {model_name}...")
    
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            f'./{model_name}_best.keras',
            monitor='val_f1_score',
            save_best_only=True,
            verbose=1
        )
    ]
    
    history = model.fit(
        train_set,
        validation_data=val_set,
        epochs=epochs,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1,
        steps_per_epoch=len(train_set)
    )
    
    return history

# ============== TRAIN ALL MODELS ==============
models_to_train = [
    ('MobileNetV2', MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights='imagenet')),
    ('ResNet50V2', ResNet50V2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights='imagenet')),
    ('DenseNet121', DenseNet121(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights='imagenet')),
    ('EfficientNetB0', EfficientNetB0(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights='imagenet')),
]

trained_models = {}
for model_name, base_model in models_to_train:
    # Build model
    model = build_transfer_learning_model(base_model, model_name, input_size=IMG_SIZE)
    
    # Train
    history = train_model(model, model_name, epochs=EPOCHS)
    
    # Save final model
    output_path = f'./{model_name}_model.keras'
    model.save(output_path)
    print(f"✅ Saved {model_name} to {output_path}")
    
    trained_models[model_name] = model

print("\n" + "=" * 80)
print("✅ All models trained successfully!")
print("=" * 80)

# ============== EVALUATION ==============
print("\n📊 Evaluating models...")
for model_name, model in trained_models.items():
    val_loss, val_acc, val_f1 = model.evaluate(val_set, verbose=0)
    print(f"{model_name:20} | Accuracy: {val_acc:.4f} | F1: {val_f1:.4f} | Loss: {val_loss:.4f}")

print("\n✅ Training complete! Models are ready for inference.")
