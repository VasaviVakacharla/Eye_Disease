"""
Quick test script to verify model predictions are more balanced
"""

import requests
import sys

# Test URL
API_URL = "http://localhost:8000/predict/ensemble"

# Test with a sample image
test_image_path = "./class/cataract/sample.jpg"  # Change this path to your test image

print("=" * 60)
print("🔬 Testing Ensemble Predictions")
print("=" * 60)

try:
    # Read image
    with open(test_image_path, 'rb') as f:
        files = {'file': f}
        response = requests.post(API_URL, files=files)
    
    if response.status_code == 200:
        result = response.json()
        
        print(f"\n✅ Prediction Status: SUCCESS")
        print(f"   Detected: {result['disease']}")
        print(f"   Confidence: {result['confidence']}%")
        print(f"\n📊 All Predictions:")
        
        # Get predictions and sort by confidence
        predictions = result['all_predictions']
        sorted_preds = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
        
        for disease, conf in sorted_preds:
            bar_length = int(conf / 5)  # Scale for display
            bar = "█" * bar_length + "░" * (20 - bar_length)
            print(f"   {disease:.<25} {bar} {conf:>6.1f}%")
        
        print(f"\n💡 Analysis:")
        max_conf = max(predictions.values())
        min_conf = min(predictions.values())
        spread = max_conf - min_conf
        
        if spread > 50:
            print(f"   ⚠️  High bias detected (spread: {spread:.1f}%)")
            print("      Models may need retraining with balanced class weights")
        elif spread > 30:
            print(f"   ⚠️  Moderate bias (spread: {spread:.1f}%)")
            print("      Temperature scaling applied to reduce bias")
        else:
            print(f"   ✅ Good balance (spread: {spread:.1f}%)")
            print("      Models are well-calibrated")
    
    else:
        print(f"❌ Error: {response.status_code}")
        print(f"   Response: {response.text}")

except FileNotFoundError:
    print(f"❌ Test image not found: {test_image_path}")
    print("\n📝 Usage:")
    print("   1. Update test_image_path in this script")
    print("   2. Run: python test_predictions.py")
except Exception as e:
    print(f"❌ Error: {str(e)}")
    print("\n💡 Make sure the API is running: python app.py")

print("\n" + "=" * 60)
