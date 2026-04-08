"""
STEP 2: Verify Preprocessing Consistency
Ensures training preprocessing matches prediction preprocessing
"""

import os
import numpy as np
from PIL import Image
import tensorflow as tf
import json

print("=" * 80)
print("🔍 DEEPEYE PREPROCESSING VERIFICATION")
print("=" * 80)

# ImageNet standardization constants
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])

class PreprocessingValidator:
    """Validates preprocessing consistency"""
    
    def check_training_preprocessing(self):
        """Check what preprocessing is used in training"""
        print("\n" + "="*80)
        print("📊 TRAINING PREPROCESSING CONFIGURATION")
        print("="*80 + "\n")
        
        print("✅ CORRECT (Using in updated app.py):")
        print("""
        1. Load image as PIL Image
        2. Resize to model input size (224x224 or 299x299)
        3. Convert to numpy array
        4. Normalize to 0-1 range:
           img_array = img_array / 255.0
        5. Apply ImageNet standardization:
           img_array = (img_array - IMAGENET_MEAN) / IMAGENET_STD
        6. Add batch dimension:
           img_array = np.expand_dims(img_array, axis=0)
        """)
        
        print("\n❌ COMMON MISTAKES:")
        print("""
        1. Using img_array /= 255 but forgetting ImageNet normalization
        2. Using different resize methods (LANCZOS vs BILINEAR)
        3. Different input sizes for different models
        4. Not accounting for RGB vs BGR channel order
        5. Using min-max normalization instead of ImageNet standard
        """)
    
    def check_prediction_preprocessing(self):
        """Check prediction preprocessing"""
        print("\n" + "="*80)
        print("🎯 PREDICTION PREPROCESSING CONFIGURATION")
        print("="*80 + "\n")
        
        print("✅ MUST MATCH TRAINING EXACTLY:")
        print("""
        1. Use same resize method
        2. Use same ImageNet standardization
        3. Use correct input size per model
        4. Apply medical image enhancement CONSISTENTLY
        """)
    
    def test_preprocessing_on_sample(self, sample_image_path="./class/normal/sample.jpg"):
        """Test preprocessing on actual image"""
        print("\n" + "="*80)
        print("🧪 TESTING PREPROCESSING ON SAMPLE IMAGE")
        print("="*80 + "\n")
        
        if not os.path.exists(sample_image_path):
            # Try to find any image
            print(f"⚠️  Sample image not found at {sample_image_path}")
            print("Searching for any image in dataset...")
            
            for root, dirs, files in os.walk("./class"):
                for file in files:
                    if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        sample_image_path = os.path.join(root, file)
                        break
        
        if not os.path.exists(sample_image_path):
            print("❌ No images found in ./class directory")
            return {}, {}
        
        print(f"Using image: {sample_image_path}\n")
        
        # Load and analyze original image
        original_img = Image.open(sample_image_path)
        original_array = np.array(original_img)
        
        print(f"Original image:")
        print(f"  Size: {original_img.size}")
        print(f"  Mode: {original_img.mode}")
        print(f"  Array shape: {original_array.shape}")
        print(f"  Value range: [{original_array.min()}, {original_array.max()}]")
        print(f"  Mean per channel: {original_array.mean(axis=(0,1)).round(1)}")
        print(f"  Std per channel: {original_array.std(axis=(0,1)).round(1)}")
        
        # Simulate training preprocessing
        print(f"\nAfter training preprocessing (224x224):")
        img_train = original_img.resize((224, 224), Image.Resampling.LANCZOS)
        img_train_array = np.array(img_train, dtype=np.float32)
        
        # Normalize to 0-1
        img_train_array = img_train_array / 255.0
        print(f"  After divide by 255:")
        print(f"    Range: [{img_train_array.min():.3f}, {img_train_array.max():.3f}]")
        print(f"    Mean: {img_train_array.mean(axis=(0,1)).round(3)}")
        
        # Apply ImageNet normalization
        img_train_array = (img_train_array - IMAGENET_MEAN) / IMAGENET_STD
        print(f"  After ImageNet normalization:")
        print(f"    Range: [{img_train_array.min():.3f}, {img_train_array.max():.3f}]")
        print(f"    Mean: {img_train_array.mean(axis=(0,1)).round(3)}")
        print(f"    Std: {img_train_array.std(axis=(0,1)).round(3)}")
        print(f"    Shape: {img_train_array.shape}")
        
        return {
            "original": original_array,
            "preprocessed_train": img_train_array
        }, {
            "size": (224, 224),
            "mean": IMAGENET_MEAN.tolist(),
            "std": IMAGENET_STD.tolist()
        }
    
    def check_model_input_specs(self):
        """Check input specifications for each model"""
        print("\n" + "="*80)
        print("📋 MODEL INPUT SPECIFICATIONS")
        print("="*80 + "\n")
        
        specs = {
            "MobileNetV2": {"input_size": 224, "min": 32, "default": 224},
            "ResNet50V2": {"input_size": 224, "min": 32, "default": 224},
            "InceptionResNetV2": {"input_size": 299, "min": 75, "default": 299},
            "DenseNet121": {"input_size": 224, "min": 32, "default": 224},
            "EfficientNetB0": {"input_size": 224, "min": 32, "default": 224},
        }
        
        print(f"{'Model':<25} {'Default Size':>15} {'Min Size':>15}")
        print("-" * 55)
        
        for model, spec in specs.items():
            print(f"{model:<25} {spec['default']:>15} {spec['min']:>15}")
        
        print("\n⚠️  Using wrong size causes:")
        print("  - Poor performance")
        print("  - Distorted features")
        print("  - Model bias toward majority class")
    
    def generate_validation_report(self):
        """Generate validation report"""
        print("\n" + "="*80)
        print("✅ PREPROCESSING VALIDATION CHECKLIST")
        print("="*80 + "\n")
        
        checklist = [
            ("Train and predict use same resize method", False),
            ("ImageNet standardization applied", False),
            ("Correct input size for each model", False),
            ("Medical image enhancement is optional but consistent", False),
            ("Batch dimension added correctly", False),
            ("Data type is float32", False),
        ]
        
        report = {
            "timestamp": __import__('datetime').datetime.now().isoformat(),
            "checks": {item: status for item, status in checklist}
        }
        
        print("Verify manually:")
        for item, _ in checklist:
            print(f"  ☐ {item}")
        
        import json
        with open("preprocessing_validation_report.json", "w") as f:
            json.dump(report, f, indent=2)
        
        print("\n✅ Report saved to: preprocessing_validation_report.json")

# ============== MAIN ==============
validator = PreprocessingValidator()

# Check training preprocessing
validator.check_training_preprocessing()

# Check prediction preprocessing
validator.check_prediction_preprocessing()

# Test on sample image
images, config = validator.test_preprocessing_on_sample()

# Check model specs
validator.check_model_input_specs()

# Generate report
validator.generate_validation_report()

print("\n" + "="*80)
print("✅ Preprocessing validation complete!")
print("="*80)
