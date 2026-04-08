"""
DeepEye Diagnostic Utility
Analyzes model predictions, preprocessing, and identifies potential issues
"""

import os
import numpy as np
import tensorflow as tf
from PIL import Image
import json
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ImageNet parameters
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])
CLASS_NAMES = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]

class DeepEyeDiagnostics:
    """Diagnostic tools for DeepEye predictions"""
    
    def __init__(self):
        self.models = {}
        self.test_results = {
            "preprocessing": {},
            "predictions": {},
            "consistency": {},
            "issues": []
        }
    
    def load_models(self):
        """Load all available models"""
        model_files = [
            ("mobileNet_model.keras", "MobileNet"),
            ("InceptionResNetV2_model.keras", "ResNet"),
            ("DenseNet_model.keras", "DenseNet"),
            ("EfficientNetB0_model.keras", "EfficientNetB0"),
        ]
        
        custom_objects = {}  # Add F1Score if needed
        
        for file, name in model_files:
            if os.path.exists(f"./{file}"):
                try:
                    self.models[name] = tf.keras.models.load_model(f"./{file}", custom_objects=custom_objects)
                    print(f"✅ Loaded {name}")
                except Exception as e:
                    print(f"❌ Failed to load {name}: {str(e)}")
    
    def check_preprocessing(self, image_path):
        """Analyze preprocessing pipeline"""
        print(f"\n🔍 Checking preprocessing for: {image_path}")
        
        image = Image.open(image_path)
        print(f"  Original: {image.size} | Mode: {image.mode}")
        
        # Check normalization
        image_array = np.array(image.resize((224, 224))) / 255.0
        mean = image_array.mean(axis=(0, 1))
        std = image_array.std(axis=(0, 1))
        
        print(f"  Mean (before normalization): {mean}")
        print(f"  Std (before normalization): {std}")
        
        # Apply ImageNet normalization
        normalized = (image_array - IMAGENET_MEAN) / IMAGENET_STD
        print(f"  Range (after ImageNet normalization): [{normalized.min():.2f}, {normalized.max():.2f}]")
        
        self.test_results["preprocessing"][image_path] = {
            "original_size": image.size,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "normalized_range": [float(normalized.min()), float(normalized.max())]
        }
    
    def test_consistency(self, image_path, num_runs=5):
        """Test if model predictions are consistent"""
        print(f"\n🔄 Testing prediction consistency: {num_runs} runs")
        
        if not self.models:
            print("❌ No models loaded")
            return
        
        image = Image.open(image_path)
        predictions_all = []
        
        for model_name, model in self.models.items():
            model_predictions = []
            for run in range(num_runs):
                # Preprocess
                img_array = np.array(image.resize((224, 224))) / 255.0
                img_array = (img_array - IMAGENET_MEAN) / IMAGENET_STD
                img_array = np.expand_dims(img_array, axis=0)
                
                # Predict
                pred = model.predict(img_array, verbose=0)[0]
                model_predictions.append(pred)
            
            predictions_array = np.array(model_predictions)
            std_dev = predictions_array.std(axis=0)
            mean_pred = predictions_array.mean(axis=0)
            
            is_consistent = np.all(std_dev < 0.05)
            status = "✅ Consistent" if is_consistent else "⚠️ Inconsistent"
            
            print(f"\n  {model_name}: {status}")
            print(f"    Prediction: {mean_pred}")
            print(f"    Std Dev: {std_dev}")
            
            if not is_consistent:
                self.test_results["issues"].append(
                    f"Model {model_name} shows inconsistent predictions (std > 0.05)"
                )
            
            predictions_all.append((model_name, mean_pred, std_dev))
        
        self.test_results["consistency"][image_path] = predictions_all
    
    def analyze_class_distribution(self, data_dir="./output_data/train"):
        """Check for class imbalance"""
        print(f"\n📊 Analyzing class distribution in {data_dir}")
        
        class_counts = {cls: len(os.listdir(os.path.join(data_dir, cls))) 
                       for cls in CLASS_NAMES if os.path.exists(os.path.join(data_dir, cls))}
        
        total = sum(class_counts.values())
        print(f"  Total samples: {total}")
        
        for cls, count in class_counts.items():
            percentage = (count / total) * 100
            print(f"  {cls:25} {count:4} ({percentage:5.1f}%)")
            
            if percentage < 10 or percentage > 50:
                self.test_results["issues"].append(
                    f"Class imbalance detected: {cls} has {percentage:.1f}% of samples"
                )
    
    def test_model_agreement(self, image_path):
        """Check if models agree on predictions"""
        print(f"\n🤝 Testing model agreement")
        
        if not self.models:
            print("❌ No models loaded")
            return
        
        image = Image.open(image_path)
        img_array = np.array(image.resize((224, 224))) / 255.0
        img_array = (img_array - IMAGENET_MEAN) / IMAGENET_STD
        img_array = np.expand_dims(img_array, axis=0)
        
        predictions = {}
        for model_name, model in self.models.items():
            pred = model.predict(img_array, verbose=0)[0]
            predicted_class = CLASS_NAMES[np.argmax(pred)]
            confidence = np.max(pred) * 100
            predictions[model_name] = {
                "class": predicted_class,
                "confidence": confidence
            }
            print(f"  {model_name:20} → {predicted_class:25} ({confidence:.1f}%)")
        
        # Check agreement
        classes = [p["class"] for p in predictions.values()]
        if len(set(classes)) == 1:
            print("\n  ✅ All models agree!")
        else:
            print("\n  ⚠️ Models disagree - ensemble prediction recommended")
            self.test_results["issues"].append("Model disagreement detected")
    
    def generate_report(self, output_file="diagnostic_report.json"):
        """Generate diagnostic report"""
        print(f"\n📋 Generating diagnostic report...")
        
        with open(output_file, 'w') as f:
            json.dump(self.test_results, f, indent=2, default=str)
        
        print(f"✅ Report saved to {output_file}")
        
        # Summary
        print("\n" + "="*60)
        print("DIAGNOSTIC SUMMARY")
        print("="*60)
        
        if self.test_results["issues"]:
            print("\n🚨 Issues Found:")
            for issue in self.test_results["issues"]:
                print(f"  - {issue}")
        else:
            print("\n✅ No major issues detected!")
        
        print("="*60)

# ============== MAIN ==============
if __name__ == "__main__":
    diag = DeepEyeDiagnostics()
    
    # Load models
    diag.load_models()
    
    # Test with a sample image
    test_image = "./class/normal/sample.jpg"  # Change to your test image
    if os.path.exists(test_image):
        diag.check_preprocessing(test_image)
        diag.test_consistency(test_image, num_runs=5)
        diag.test_model_agreement(test_image)
    else:
        print(f"⚠️ Test image not found: {test_image}")
    
    # Analyze data distribution
    diag.analyze_class_distribution()
    
    # Generate report
    diag.generate_report()
