"""
STEP 4: Balanced Training Script
Fixes class imbalance with class weights, proper preprocessing, and data augmentation
Uses Transfer Learning (MobileNetV2, ResNet50V2, DenseNet121, EfficientNetB0)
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
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard
)
from sklearn.utils.class_weight import compute_class_weight
from datetime import datetime

print("=" * 80)
print("🚀 DEEPEYE BALANCED TRAINING SCRIPT")
print("=" * 80)

# ============== CONFIG ==============
BATCH_SIZE = 32
EPOCHS = 100
IMG_SIZE = 224
LEARNING_RATE = 1e-4
CLASS_NAMES = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]

# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ============== CUSTOM METRICS ==============
class F1Score(tf.keras.metrics.Metric):
    """F1 Score metric for multi-class classification"""
    def __init__(self, name='f1', **kwargs):
        super(F1Score, self).__init__(name=name, **kwargs)
        self.precision = tf.keras.metrics.Precision()
        self.recall = tf.keras.metrics.Recall()

    def update_state(self, y_true, y_pred, sample_weight=None):
        # Convert one-hot to class index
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

# ============== AGGRESSIVE DATA AUGMENTATION ==============
def get_training_augmentation():
    """Create aggressive data augmentation pipeline"""
    return ImageDataGenerator(
        rotation_range=25,           # Random rotation
        width_shift_range=0.2,       # Random horizontal shift
        height_shift_range=0.2,      # Random vertical shift
        horizontal_flip=True,        # Random horizontal flip
        zoom_range=0.2,              # Random zoom
        shear_range=0.15,            # Random shear
        brightness_range=[0.8, 1.2], # Random brightness
        fill_mode='nearest',
        preprocessing_function=None  # Will use flow_from_directory preprocessing
    )

def get_validation_preprocessing():
    """Validation preprocessing (no augmentation)"""
    return ImageDataGenerator()

# ============== LOAD DATASETS ==============
print("\n📦 LOADING DATASETS WITH PROPER PREPROCESSING\n")

# Training data with augmentation
train_datagen = get_training_augmentation()
train_generator = train_datagen.flow_from_directory(
    './output_data/train',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True,
    seed=42
)

# Validation data without augmentation
val_datagen = get_validation_preprocessing()
val_generator = val_datagen.flow_from_directory(
    './output_data/val',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

print(f"\n✅ Training samples: {train_generator.samples}")
print(f"✅ Validation samples: {val_generator.samples}")

# ============== CALCULATE CLASS WEIGHTS ==============
print("\n" + "="*80)
print("⚖️  CALCULATING BALANCED CLASS WEIGHTS")
print("="*80 + "\n")

# Get class distribution
class_counts = {}
for class_name in CLASS_NAMES:
    path = f"./output_data/train/{class_name}"
    if os.path.exists(path):
        count = len([f for f in os.listdir(path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        class_counts[class_name] = count
        percentage = (count / train_generator.samples) * 100
        print(f"{class_name:25} {count:6} samples ({percentage:5.1f}%)")

# Compute balanced class weights
print("\n✅ Computing class weights...")
class_indices = train_generator.class_indices
print(f"Class indices: {class_indices}")

# Method: balanced weight = total / (num_classes * count)
class_weights = {}
total_samples = train_generator.samples
for idx, class_name in enumerate(sorted(class_indices, key=class_indices.get)):
    count = class_counts.get(class_name, 1)
    weight = total_samples / (len(CLASS_NAMES) * max(count, 1))
    class_weights[idx] = weight
    print(f"Class {idx} ({class_name:25}): weight = {weight:.3f}")

print(f"\n✅ Class weights dictionary:")
print(class_weights)

# ============== BUILD TRANSFER LEARNING MODEL ==============
def build_transfer_learning_model(base_model_name, input_size=IMG_SIZE):
    """Build transfer learning model with frozen base"""
    print(f"\n🔨 Building {base_model_name} model...")
    
    # Load pre-trained base model
    if base_model_name == "MobileNetV2":
        base = MobileNetV2(input_shape=(input_size, input_size, 3), include_top=False, weights='imagenet')
    elif base_model_name == "ResNet50V2":
        base = ResNet50V2(input_shape=(input_size, input_size, 3), include_top=False, weights='imagenet')
    elif base_model_name == "DenseNet121":
        base = DenseNet121(input_shape=(input_size, input_size, 3), include_top=False, weights='imagenet')
    elif base_model_name == "EfficientNetB0":
        base = EfficientNetB0(input_shape=(input_size, input_size, 3), include_top=False, weights='imagenet')
    else:
        raise ValueError(f"Unknown model: {base_model_name}")
    
    # Freeze base model
    base.trainable = False
    
    # Build model with ImageNet preprocessing
    model = models.Sequential([
        # Input
        layers.Input(shape=(input_size, input_size, 3)),
        
        # ImageNet preprocessing layer
        layers.Normalization(
            mean=np.array(IMAGENET_MEAN) * 255,
            variance=(np.array(IMAGENET_STD) ** 2) * (255 ** 2)
        ),
        
        # Base model
        base,
        
        # Custom head
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(len(CLASS_NAMES), activation='softmax')
    ])
    
    # Compile
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall(), F1Score()]
    )
    
    print(f"✅ {base_model_name} model built")
    print(f"   Total parameters: {model.count_params():,}")
    print(f"   Trainable parameters: {sum([tf.size(w).numpy() for w in model.trainable_weights]):,}")
    
    return model

# ============== TRAIN MODELS ==============
def train_model(model, model_name, class_weights, epochs=EPOCHS):
    """Train model with callbacks"""
    print(f"\n{'='*80}")
    print(f"🔄 TRAINING {model_name.upper()}")
    print(f"{'='*80}\n")
    
    callbacks = [
        # Early stopping on validation loss
        EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Reduce learning rate on plateau
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        
        # Save best model
        ModelCheckpoint(
            f'./best_{model_name}.keras',
            monitor='val_f1_score',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        
        # TensorBoard logging
        TensorBoard(
            log_dir=f'./logs/{model_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
            histogram_freq=0
        )
    ]
    
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=epochs,
        class_weight=class_weights,  # 🔑 KEY: Apply class weights
        callbacks=callbacks,
        verbose=1,
        steps_per_epoch=len(train_generator)
    )
    
    return history

# ============== TRAIN ALL MODELS ==============
models_config = [
    ("MobileNetV2", 224),
    ("ResNet50V2", 224),
    ("DenseNet121", 224),
    ("EfficientNetB0", 224),
]

trained_models = {}

for model_name, input_size in models_config:
    # Build
    model = build_transfer_learning_model(model_name, input_size)
    
    # Train
    history = train_model(model, model_name.replace('V2', ''), class_weights, epochs=EPOCHS)
    
    # Save
    output_filename = f"./{model_name.replace('V2', '')}_model.keras"
    model.save(output_filename)
    print(f"\n✅ Saved model to: {output_filename}")
    
    trained_models[model_name] = model

# ============== FINAL EVALUATION ==============
print("\n" + "="*80)
print("📊 FINAL MODEL EVALUATION")
print("="*80 + "\n")

results = {}
for model_name, model in trained_models.items():
    print(f"\n{model_name}:")
    metrics = model.evaluate(val_generator, verbose=0)
    
    metric_names = ['loss', 'accuracy', 'precision', 'recall', 'f1_score']
    for name, value in zip(metric_names, metrics):
        print(f"  {name:15} {value:.4f}")
        results[model_name] = dict(zip(metric_names, metrics))

print("\n" + "="*80)
print("✅ TRAINING COMPLETE!")
print("="*80)
print("\n✅ Key improvements applied:")
print("  • Class weights to handle imbalance")
print("  • ImageNet preprocessing")
print("  • Transfer learning with frozen base")
print("  • Aggressive data augmentation")
print("  • Early stopping and LR scheduling")
print("  • F1 score optimization")

print("\n💾 Models saved:")
for model_name, _ in models_config:
    print(f"  • {model_name.replace('V2', '')}_model.keras")
