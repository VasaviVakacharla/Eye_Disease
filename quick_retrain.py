"""
QUICK Retraining for 3 main models (faster version)
Trains: ResNet, DenseNet, EfficientNetB0
Skips: InceptionResNetV2 (uses 299x299 which is slower)
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.utils import image_dataset_from_directory
from collections import Counter

print("=" * 80)
print("⚡ QUICK RETRAIN - 3 Core Models with Balanced Class Weights")
print("=" * 80)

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

# Load datasets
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

# Calculate class weights
print("⚖️  Computing class weights...")
def get_label_counts(ds, max_batches=300):
    counts = Counter()
    for i, (x, y) in enumerate(ds):
        if y.ndim > 1 and y.shape[-1] > 1:
            labels = np.argmax(y.numpy(), axis=-1)
        else:
            labels = y.numpy()
        counts.update(labels.flatten().tolist())
        if i >= max_batches - 1:
            break
    return counts

class_counts = get_label_counts(train_set)
class_weights = {}
total = sum(class_counts.values())
for i in range(4):
    count = class_counts.get(i, 1)
    class_weights[i] = total / (4 * count) if count > 0 else 1.0
print(f"✅ Weights: {class_weights}")

# ============ RESNET ============
print("\n" + "="*80)
print("🔄 Training ResNet50V2...")
inputs = tf.keras.Input(shape=(224, 224, 3))
x = tf.keras.layers.Rescaling(2./255., offset=-1)(inputs)
base = tf.keras.applications.ResNet50V2(include_top=False, weights="imagenet", pooling='avg')
base.trainable = True
for layer in base.layers[:-40]:
    layer.trainable = False
x = base(x, training=False)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.3)(x)
output = layers.Dense(4, activation='softmax')(x)
model = tf.keras.Model(inputs, output)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss='categorical_crossentropy',
              metrics=['accuracy', tf.keras.metrics.Precision(name='precision'),
                      tf.keras.metrics.Recall(name='recall'), F1Score(name='f1')])
model.fit(train_set, validation_data=validation_set, epochs=10,
          callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)],
          class_weight=class_weights, verbose=1)
model.save("./ResNet_model.keras")
model.save("./ResNet_model.h5")
print("✅ ResNet saved!")
del model

# ============ DENSENET ============
print("\n" + "="*80)
print("🔄 Training DenseNet121...")
inputs = tf.keras.Input(shape=(224, 224, 3))
base = tf.keras.applications.DenseNet121(include_top=False, weights="imagenet", input_tensor=inputs, pooling='avg')
base.trainable = False
x = base.output
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.2)(x)
output = layers.Dense(4, activation='softmax')(x)
model = tf.keras.Model(inputs, output)
model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss='categorical_crossentropy',
              metrics=['accuracy', F1Score(name='f1')])
model.fit(train_set, validation_data=validation_set, epochs=10,
          callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)],
          class_weight=class_weights, verbose=1)
model.save("./DenseNet_model.keras")
model.save("./DenseNet_model.h5")
print("✅ DenseNet saved!")
del model

# ============ EFFICIENTNET ============
print("\n" + "="*80)
print("🔄 Training EfficientNetV2B0...")
inputs = tf.keras.Input(shape=(224, 224, 3))
base = tf.keras.applications.EfficientNetV2B0(include_top=False, weights="imagenet",
                                              input_tensor=inputs, include_preprocessing=True, pooling='avg')
base.trainable = False
x = base.output
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.2)(x)
output = layers.Dense(4, activation='softmax')(x)
model = tf.keras.Model(inputs, output)
model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss='categorical_crossentropy',
              metrics=['accuracy', F1Score(name='f1')])
model.fit(train_set, validation_data=validation_set, epochs=10,
          callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)],
          class_weight=class_weights, verbose=1)
model.save("./EfficientNetB0_model.keras")
model.save("./EfficientNetB0_model.h5")
print("✅ EfficientNet saved!")

print("\n" + "="*80)
print("🎉 ALL 3 MODELS RETRAINED!")
print("="*80)
print("Restart API: python app.py")
