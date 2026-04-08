"""
Quick retraining script to rebuild all models with balanced class weights
Run this to fix the cataract prediction bias issue
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.utils import image_dataset_from_directory
from collections import Counter

# ============== SETUP ==============
print("=" * 80)
print("🚀 DeepEye Model Retraining with Balanced Class Weights")
print("=" * 80)

# Define F1Score metric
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

# ============== LOAD DATASETS ==============
print("\n📦 Loading datasets...")
train_set = image_dataset_from_directory(
    './output_data/train',
    labels="inferred",
    label_mode="categorical",
    batch_size=32,
    image_size=(224, 224),
    shuffle=True,
    verbose=False,
)

validation_set = image_dataset_from_directory(
    './output_data/val',
    labels="inferred",
    label_mode="categorical",
    batch_size=32,
    image_size=(224, 224),
    shuffle=True,
    verbose=False,
)
print("✅ Datasets loaded")

# ============== CALCULATE CLASS WEIGHTS ==============
print("\n⚖️ Calculating balanced class weights...")

def get_label_counts(ds, max_batches=500):
    counts = Counter()
    total = 0
    for i, (x, y) in enumerate(ds):
        if isinstance(y, tf.Tensor):
            if y.ndim > 1 and y.shape[-1] > 1:
                labels = np.argmax(y.numpy(), axis=-1)
            else:
                labels = y.numpy()
        else:
            labels = np.array(y)
        counts.update(labels.flatten().tolist())
        total += labels.shape[0]
        if i >= max_batches - 1:
            break
    return counts, total

class_counts, total = get_label_counts(train_set)
class_weights = {}
total_samples = sum(class_counts.values())
for class_idx in range(4):
    count = class_counts.get(class_idx, 1)
    class_weights[class_idx] = total_samples / (4 * count) if count > 0 else 1.0

print(f"Class weights: {class_weights}")
print(f"Total training samples: {total_samples}")

# ============== RETRAIN RESNET ==============
print("\n" + "=" * 80)
print("🔄 RETRAINING RESNET50V2...")
print("=" * 80)

inputs = tf.keras.Input(shape=(224, 224, 3))
x = tf.keras.layers.Rescaling(2. / 255., offset=-1)(inputs)

base_model = tf.keras.applications.ResNet50V2(
    include_top=False,
    weights="imagenet",
    input_shape=(224, 224, 3),
    pooling='avg'
)

base_model.trainable = True
for layer in base_model.layers[:-40]:
    layer.trainable = False

x = base_model(x, training=False)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.3)(x)
output = layers.Dense(4, activation='softmax')(x)
resnet_model = tf.keras.Model(inputs=inputs, outputs=output)

resnet_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), 
             tf.keras.metrics.Recall(name='recall'), F1Score(name='f1')]
)

history_resnet = resnet_model.fit(
    train_set,
    validation_data=validation_set,
    epochs=15,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=2, min_lr=1e-7)
    ],
    class_weight=class_weights,
    verbose=1
)

resnet_model.save("./ResNet_model.keras")
resnet_model.save("./ResNet_model.h5")
print("✅ ResNet50V2 model trained and saved")

# ============== RETRAIN EFFICIENTNET ==============
print("\n" + "=" * 80)
print("🔄 RETRAINING EFFICIENTNETV2B0...")
print("=" * 80)

inputs = tf.keras.Input(shape=(224, 224, 3))
base_model = tf.keras.applications.EfficientNetV2B0(
    include_top=False,
    weights="imagenet",
    input_tensor=inputs,
    include_preprocessing=True,
    pooling='avg'
)

base_model.trainable = False
x = base_model.output
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(4, activation='softmax')(x)
effnet_model = tf.keras.Model(inputs, outputs, name="EfficientNetV2B0_Custom")

effnet_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy', F1Score(name='f1')]
)

history_effnet = effnet_model.fit(
    train_set,
    validation_data=validation_set,
    epochs=15,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2)
    ],
    class_weight=class_weights,
    verbose=1
)

effnet_model.save("./EfficientNetB0_model.keras")
effnet_model.save("./EfficientNetB0_model.h5")
print("✅ EfficientNetV2B0 model trained and saved")

# ============== RETRAIN DENSENET ==============
print("\n" + "=" * 80)
print("🔄 RETRAINING DENSENET121...")
print("=" * 80)

inputs = tf.keras.Input(shape=(224, 224, 3))
base_model = tf.keras.applications.DenseNet121(
    include_top=False,
    weights="imagenet",
    input_tensor=inputs,
    pooling='avg'
)

base_model.trainable = False
x = base_model.output
x = layers.Dense(512, activation='relu')(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(256, activation='relu')(x)
outputs = layers.Dense(4, activation='softmax')(x)
densenet_model = tf.keras.Model(inputs=inputs, outputs=outputs, name="DenseNet121_Custom")

densenet_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy', F1Score(name='f1')]
)

history_densenet = densenet_model.fit(
    train_set,
    validation_data=validation_set,
    epochs=15,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2)
    ],
    class_weight=class_weights,
    verbose=1
)

densenet_model.save("./DenseNet_model.keras")
densenet_model.save("./DenseNet_model.h5")
print("✅ DenseNet121 model trained and saved")

# ============== RETRAIN MOBILENET ==============
print("\n" + "=" * 80)
print("🔄 RETRAINING MOBILENETV3...")
print("=" * 80)

Input_shape = (224, 224, 3)
base_model = tf.keras.applications.MobileNetV3Large(
    input_shape=Input_shape,
    alpha=1.0,
    minimalistic=False,
    include_top=False,
    weights="imagenet",
    pooling='avg',
    include_preprocessing=False,
)

base_model.trainable = True
inputs = tf.keras.Input(shape=Input_shape)
x = tf.keras.layers.Rescaling(1. / 255.0)(inputs)
x = base_model(x, training=False)
outputs = tf.keras.layers.Dense(4, activation='softmax', name='predictions')(x)
mobilenet_model = tf.keras.Model(inputs, outputs)

mobilenet_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy', tf.keras.metrics.CategoricalAccuracy(name='cat_accuracy'), F1Score(name='f1')]
)

history_mobilenet = mobilenet_model.fit(
    train_set,
    validation_data=validation_set,
    epochs=15,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2)
    ],
    class_weight=class_weights,
    verbose=1
)

mobilenet_model.save("./mobileNet_model.keras")
mobilenet_model.save("./mobileNet_model.h5")
print("✅ MobileNetV3 model trained and saved")

print("\n" + "=" * 80)
print("🎉 ALL MODELS RETRAINED WITH BALANCED CLASS WEIGHTS!")
print("=" * 80)
print("\n📋 Next Steps:")
print("   1. Restart your API: python app.py")
print("   2. Test with different eye disease images")
print("   3. All 4 diseases should now be predicted!")
print("\n" + "=" * 80)
