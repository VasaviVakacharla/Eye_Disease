"""
STEP 3: Debug Prediction Logic
Checks class label mapping, argmax logic, and prediction correctness
"""

import os
import numpy as np
from PIL import Image
import tensorflow as tf
import json

print("=" * 80)
print("🔧 DEEPEYE PREDICTION DEBUGGING TOOL")
print("=" * 80)

CLASS_NAMES = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])

class PredictionDebugger:
    """Debug prediction pipeline"""
    
    def __init__(self):
        self.models = {}
        self.test_results = {}
    
    def check_class_mapping(self):
        """Verify class name to index mapping"""
        print("\n" + "="*80)
        print("📋 CLASS LABEL MAPPING")
        print("="*80 + "\n")
        
        print("Class index to name mapping:")
        print("-" * 40)
        for idx, class_name in enumerate(CLASS_NAMES):
            print(f"  {idx} → {class_name}")
        
        print("\n✅ CORRECT CLASS MAPPING:")
        print("""
        predictions = [0.1, 0.7, 0.1, 0.1]  # Shape: (4,) for 4 classes
        predicted_idx = np.argmax(predictions)  # Returns: 1
        predicted_class = CLASS_NAMES[predicted_idx]  # Returns: 'diabetic_retinopathy'
        """)
        
        print("\n❌ COMMON MISTAKES:")
        print("""
        1. Using wrong CLASS_NAMES order
        2. One-hot encoding not decoded properly
        3. Batch dimension not removed (predictions[0] vs predictions)
        4. Using np.argmax on wrong axis
        """)
    
    def load_sample_model(self, model_path="./mobileNet_model.keras"):
        """Try to load a sample model"""
        print("\n" + "="*80)
        print("🤖 LOADING SAMPLE MODEL")
        print("="*80 + "\n")
        
        if not os.path.exists(model_path):
            print(f"⚠️  Model not found at {model_path}")
            print("Available models:")
            for file in os.listdir("."):
                if file.endswith((".keras", ".h5")):
                    print(f"  - {file}")
            return None
        
        try:
            print(f"Loading {os.path.basename(model_path)}...")
            
            # Define custom F1Score metric if needed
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
            
            custom_objects = {'F1Score': F1Score}
            model = tf.keras.models.load_model(model_path, custom_objects=custom_objects)
            
            print(f"✅ Model loaded successfully")
            print(f"   Input shape: {model.input_shape}")
            print(f"   Output shape: {model.output_shape}")
            print(f"   Total parameters: {model.count_params():,}")
            
            return model
        except Exception as e:
            print(f"❌ Error loading model: {str(e)}")
            return None
    
    def test_prediction_logic(self, model, sample_predictions=None):
        """Test and debug prediction logic"""
        print("\n" + "="*80)
        print("🧪 TESTING PREDICTION LOGIC")
        print("="*80 + "\n")
        
        if sample_predictions is None:
            sample_predictions = np.array([0.1, 0.65, 0.15, 0.1])  # Cataract bias case
        
        print(f"Sample predictions: {sample_predictions}")
        print(f"Sum (should be ~1.0): {sample_predictions.sum():.3f}")
        print()
        
        # Test argmax
        predicted_idx = np.argmax(sample_predictions)
        predicted_class = CLASS_NAMES[predicted_idx]
        confidence = sample_predictions[predicted_idx] * 100
        
        print(f"✅ Argmax logic:")
        print(f"   Predicted index: {predicted_idx}")
        print(f"   Predicted class: {predicted_class}")
        print(f"   Confidence: {confidence:.1f}%")
        print(f"   All predictions:")
        for idx, (cls, prob) in enumerate(zip(CLASS_NAMES, sample_predictions)):
            bar = "█" * int(prob * 50)
            print(f"     {idx}. {cls:25} {prob:.3f} ({prob*100:5.1f}%) {bar}")
        
        # Test with batch
        print(f"\n✅ Batch dimension handling:")
        batch_predictions = np.array([sample_predictions])  # Shape: (1, 4)
        print(f"   Batch shape: {batch_predictions.shape}")
        print(f"   batch_predictions[0] shape: {batch_predictions[0].shape}")
        print(f"   Argmax of batch_predictions[0]: {np.argmax(batch_predictions[0])}")
        
        # Detect bias
        print(f"\n🚨 BIAS DETECTION:")
        most_common = CLASS_NAMES[np.argmax(sample_predictions)]
        max_prob = np.max(sample_predictions)
        avg_prob = np.mean(sample_predictions)
        bias_score = max_prob / avg_prob
        
        print(f"   Most predicted class: {most_common}")
        print(f"   Max probability: {max_prob:.3f}")
        print(f"   Average probability: {avg_prob:.3f}")
        print(f"   Bias score: {bias_score:.2f}x")
        
        if bias_score > 2.0:
            print(f"   ⚠️  SEVERE BIAS DETECTED!")
            print(f"   Model is over-confident about {most_common}")
        elif bias_score > 1.5:
            print(f"   ⚠️  MODERATE BIAS DETECTED")
        else:
            print(f"   ✅ Balanced predictions")
        
        return {
            "predicted_index": int(predicted_idx),
            "predicted_class": predicted_class,
            "confidence": float(confidence),
            "all_predictions": sample_predictions.tolist(),
            "bias_score": float(bias_score)
        }
    
    def test_on_sample_image(self, model, sample_image_path="./class/normal/sample.jpg"):
        """Test prediction on actual sample image"""
        print("\n" + "="*80)
        print("📷 TESTING PREDICTION ON SAMPLE IMAGE")
        print("="*80 + "\n")
        
        if model is None:
            print("❌ No model loaded")
            return {}
        
        if not os.path.exists(sample_image_path):
            print(f"Searching for sample image...")
            for root, dirs, files in os.walk("./class"):
                for file in files:
                    if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        sample_image_path = os.path.join(root, file)
                        break
        
        if not os.path.exists(sample_image_path):
            print("❌ No sample image found")
            return {}
        
        print(f"Using image: {sample_image_path}\n")
        
        try:
            # Preprocess
            image = Image.open(sample_image_path)
            image = image.resize((224, 224), Image.Resampling.LANCZOS)
            img_array = np.array(image, dtype=np.float32)
            img_array = img_array / 255.0
            img_array = (img_array - IMAGENET_MEAN) / IMAGENET_STD
            img_array = np.expand_dims(img_array, axis=0)
            
            print(f"Preprocessed shape: {img_array.shape}")
            
            # Predict
            predictions = model.predict(img_array, verbose=0)
            print(f"Raw model output shape: {predictions.shape}")
            print(f"Raw predictions: {predictions[0]}")
            
            # Decode
            result = self.test_prediction_logic(model, predictions[0])
            
            return result
        except Exception as e:
            print(f"❌ Error during prediction: {str(e)}")
            return {}
    
    def detect_cataract_bias(self):
        """Specifically check for cataract prediction bias"""
        print("\n" + "="*80)
        print("🚨 DETECTING CATARACT PREDICTION BIAS")
        print("="*80 + "\n")
        
        print("Possible causes of 'always predicts cataract' problem:")
        print()
        print("1. ⚠️  CLASS IMBALANCE")
        print("   - Training data has way more cataract samples")
        print("   - Model learns cataract is most common")
        print("   - Solution: Use class weights")
        print()
        print("2. ⚠️  PREPROCESSING MISMATCH")
        print("   - Training used different preprocessing than prediction")
        print("   - Model receives unexpected input distribution")
        print("   - Solution: Use consistent ImageNet normalization")
        print()
        print("3. ⚠️  WRONG CLASS WEIGHTS")
        print("   - Class weights not applied during training")
        print("   - Model weights are skewed toward majority")
        print("   - Solution: Use class_weight='balanced'")
        print()
        print("4. ⚠️  POOR MODEL INITIALIZATION")
        print("   - Transfer learning base not properly loaded")
        print("   - Weights corrupted after save/load")
        print("   - Solution: Retrain with fresh weights")
        print()
        print("5. ⚠️  CONFIDENCE CALIBRATION ISSUES")
        print("   - Model not properly calibrated on validation set")
        print("   - Overconfident predictions")
        print("   - Solution: Use temperature scaling")
        print()
        
        print("RUN diagnostic_utils.py to identify the specific cause!")

# ============== MAIN ==============
debugger = PredictionDebugger()

# Check class mapping
debugger.check_class_mapping()

# Load sample model
model = debugger.load_sample_model()

# Test prediction logic with sample
if model:
    debugger.test_prediction_logic(model)
    
    # Test on actual image
    debugger.test_on_sample_image(model)

# Detect bias
debugger.detect_cataract_bias()

print("\n" + "="*80)
print("✅ Prediction debugging complete!")
print("="*80)
