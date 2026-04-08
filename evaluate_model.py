"""
STEP 5: Comprehensive Model Evaluation
Generates confusion matrix, precision/recall, and detailed metrics
"""

import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns
import json
from PIL import Image

print("=" * 80)
print("📊 DEEPEYE MODEL EVALUATION SCRIPT")
print("=" * 80)

CLASS_NAMES = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])

class ModelEvaluator:
    """Comprehensive model evaluation"""
    
    def __init__(self, model_path="./mobileNet_model.keras"):
        self.model_path = model_path
        self.model = None
        self.y_true = []
        self.y_pred = []
        self.y_pred_proba = []
    
    def load_model(self):
        """Load model with custom objects"""
        print(f"\n🤖 Loading model: {self.model_path}")
        
        if not os.path.exists(self.model_path):
            print(f"❌ Model not found: {self.model_path}")
            return False
        
        try:
            # Define F1Score metric
            class F1Score(tf.keras.metrics.Metric):
                def __init__(self, name='f1', **kwargs):
                    super().__init__(name=name, **kwargs)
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
            
            self.model = tf.keras.models.load_model(
                self.model_path,
                custom_objects={'F1Score': F1Score}
            )
            print(f"✅ Model loaded successfully")
            return True
        except Exception as e:
            print(f"❌ Error loading model: {str(e)}")
            return False
    
    def evaluate_on_validation_set(self, val_dir="./output_data/val"):
        """Evaluate on validation set"""
        print(f"\n{'='*80}")
        print("📋 EVALUATING ON VALIDATION SET")
        print(f"{'='*80}\n")
        
        if self.model is None:
            print("❌ Model not loaded")
            return
        
        if not os.path.exists(val_dir):
            print(f"❌ Validation directory not found: {val_dir}")
            return
        
        all_predictions = []
        all_true = []
        all_proba = []
        
        total_images = 0
        correct_predictions = 0
        
        # Process each class
        for class_idx, class_name in enumerate(CLASS_NAMES):
            class_dir = os.path.join(val_dir, class_name)
            
            if not os.path.exists(class_dir):
                print(f"⚠️  {class_name} directory not found")
                continue
            
            class_correct = 0
            class_total = 0
            
            print(f"Evaluating {class_name}...", end=" ")
            
            # Load and predict on each image
            for img_file in os.listdir(class_dir):
                if not img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                
                try:
                    # Load and preprocess
                    img_path = os.path.join(class_dir, img_file)
                    image = Image.open(img_path)
                    image = image.resize((224, 224), Image.Resampling.LANCZOS)
                    
                    if image.mode != 'RGB':
                        image = image.convert('RGB')
                    
                    img_array = np.array(image, dtype=np.float32)
                    img_array = img_array / 255.0
                    img_array = (img_array - IMAGENET_MEAN) / IMAGENET_STD
                    img_array = np.expand_dims(img_array, axis=0)
                    
                    # Predict
                    proba = self.model.predict(img_array, verbose=0)[0]
                    pred_idx = np.argmax(proba)
                    
                    all_true.append(class_idx)
                    all_predictions.append(pred_idx)
                    all_proba.append(proba)
                    
                    if pred_idx == class_idx:
                        correct_predictions += 1
                        class_correct += 1
                    
                    total_images += 1
                    class_total += 1
                    
                except Exception as e:
                    print(f"\n  ⚠️  Error processing {img_file}: {str(e)}")
                    continue
            
            if class_total > 0:
                class_acc = (class_correct / class_total) * 100
                print(f"✅ {class_correct}/{class_total} ({class_acc:.1f}%)")
        
        overall_accuracy = (correct_predictions / total_images * 100) if total_images > 0 else 0
        print(f"\n{'='*80}")
        print(f"Overall Accuracy: {overall_accuracy:.1f}% ({correct_predictions}/{total_images})")
        print(f"{'='*80}\n")
        
        self.y_true = np.array(all_true)
        self.y_pred = np.array(all_predictions)
        self.y_pred_proba = np.array(all_proba)
        
        return self.y_true, self.y_pred, self.y_pred_proba
    
    def generate_confusion_matrix(self, output_path="confusion_matrix.png"):
        """Generate and save confusion matrix"""
        print(f"\n{'='*80}")
        print("🔥 GENERATING CONFUSION MATRIX")
        print(f"{'='*80}\n")
        
        if len(self.y_true) == 0:
            print("❌ No predictions to analyze")
            return
        
        cm = confusion_matrix(self.y_true, self.y_pred, labels=range(len(CLASS_NAMES)))
        
        print("Confusion Matrix:")
        print("(rows: true labels, columns: predicted labels)\n")
        print(f"{'':20}", end="")
        for cls in CLASS_NAMES:
            print(f"{cls:15}", end="")
        print()
        
        for i, row in enumerate(cm):
            print(f"{CLASS_NAMES[i]:20}", end="")
            for val in row:
                print(f"{val:15}", end="")
            print()
        
        # Plot
        try:
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
            plt.title('Confusion Matrix')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.tight_layout()
            plt.savefig(output_path, dpi=100)
            print(f"\n✅ Confusion matrix saved to: {output_path}")
            plt.close()
        except Exception as e:
            print(f"⚠️  Could not save plot: {str(e)}")
    
    def generate_classification_report(self):
        """Generate detailed classification metrics"""
        print(f"\n{'='*80}")
        print("📈 DETAILED CLASSIFICATION METRICS")
        print(f"{'='*80}\n")
        
        if len(self.y_true) == 0:
            print("❌ No predictions to analyze")
            return
        
        print(classification_report(self.y_true, self.y_pred, 
                                   target_names=CLASS_NAMES, digits=4))
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            self.y_true, self.y_pred, labels=range(len(CLASS_NAMES))
        )
        
        print(f"\n{'='*80}")
        print("Per-Class Metrics:")
        print(f"{'='*80}\n")
        print(f"{'Class':<25} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
        print("-" * 70)
        
        for i, cls in enumerate(CLASS_NAMES):
            print(f"{cls:<25} {precision[i]:>10.4f} {recall[i]:>10.4f} {f1[i]:>10.4f} {support[i]:>10}")
        
        print("-" * 70)
        print(f"{'Weighted Average':<25} {np.average(precision, weights=support):>10.4f} "
              f"{np.average(recall, weights=support):>10.4f} {np.average(f1, weights=support):>10.4f} {support.sum():>10}")
    
    def detect_bias(self):
        """Detect class prediction bias"""
        print(f"\n{'='*80}")
        print("🚨 BIAS DETECTION")
        print(f"{'='*80}\n")
        
        if len(self.y_pred) == 0:
            print("❌ No predictions")
            return
        
        pred_counts = np.bincount(self.y_pred, minlength=len(CLASS_NAMES))
        true_counts = np.bincount(self.y_true, minlength=len(CLASS_NAMES))
        
        print(f"{'Class':<25} {'True':>8} {'Predicted':>12} {'Bias':>10}")
        print("-" * 60)
        
        bias_detected = False
        for i, cls in enumerate(CLASS_NAMES):
            true_cnt = true_counts[i]
            pred_cnt = pred_counts[i]
            
            if true_cnt > 0:
                bias_ratio = pred_cnt / true_cnt
                
                if bias_ratio > 1.5 or bias_ratio < 0.67:
                    print(f"{cls:<25} {true_cnt:>8} {pred_cnt:>12} {bias_ratio:>10.2f}x ⚠️")
                    bias_detected = True
                else:
                    print(f"{cls:<25} {true_cnt:>8} {pred_cnt:>12} {bias_ratio:>10.2f}x")
        
        if not bias_detected:
            print("\n✅ No significant bias detected!")
        else:
            print("\n⚠️  BIAS DETECTED!")
            print("   The model is over/under-predicting certain classes.")
            print("   Solutions:")
            print("   1. Retrain with balanced class weights")
            print("   2. Use SMOTE for data resampling")
            print("   3. Adjust confidence thresholds")
    
    def export_evaluation_report(self, output_file="evaluation_report.json"):
        """Export evaluation to JSON"""
        report = {
            "model": os.path.basename(self.model_path),
            "total_samples": len(self.y_true),
            "overall_accuracy": float(np.mean(self.y_pred == self.y_true)),
            "per_class_accuracy": {
                CLASS_NAMES[i]: float(np.mean(self.y_pred[self.y_true == i] == i))
                for i in range(len(CLASS_NAMES))
            }
        }
        
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\n✅ Evaluation report saved to: {output_file}")

# ============== MAIN ==============
print("\n")

# Find available models
available_models = []
for file in os.listdir("."):
    if file.endswith((".keras", ".h5")) and "model" in file.lower():
        available_models.append(file)

if not available_models:
    print("❌ No models found in current directory")
else:
    print(f"Available models: {available_models}\n")
    
    # Evaluate each model
    for model_file in available_models[:1]:  # Evaluate first model
        print(f"\n{'='*80}")
        print(f"Evaluating: {model_file}")
        print(f"{'='*80}")
        
        evaluator = ModelEvaluator(model_path=f"./{model_file}")
        
        if evaluator.load_model():
            evaluator.evaluate_on_validation_set()
            evaluator.generate_confusion_matrix(f"cm_{model_file.replace('.keras', '.png')}")
            evaluator.generate_classification_report()
            evaluator.detect_bias()
            evaluator.export_evaluation_report(f"eval_{model_file.replace('.keras', '.json')}")

print("\n" + "="*80)
print("✅ Evaluation complete!")
print("="*80)
