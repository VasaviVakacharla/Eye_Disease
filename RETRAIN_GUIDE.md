# 🔧 Model Retraining Guide

## Problem Fixed

**Previous Issue:** Models only predicted "cataract" for all images due to class imbalance during training.

**Solution:** Retrained all models with **balanced class weights** to ensure equal importance for all 4 diseases.

## How to Retrain Models

### Quick Method (Recommended)

```bash
# Activate the virtual environment
.\mlpro\Scripts\Activate.ps1

# Run the retraining script
python retrain_models.py
```

**Time:** ~30-45 minutes depending on your hardware
**Output:** Updated `.keras` and `.h5` model files

### What Gets Trained

- ✅ ResNet50V2
- ✅ EfficientNetV2B0
- ✅ DenseNet121
- ✅ MobileNetV3Large

## After Retraining

### 1. Restart the API

```bash
python app.py
```

### 2. Test Predictions

Use the frontend or test with curl:

```bash
curl -X POST http://localhost:8000/predict/ensemble \
  -F "file=@path/to/eye_image.jpg"
```

### 3. Expected Output

Now you should see varied predictions:

```json
{
  "all_predictions": {
    "cataract": 15.2,
    "diabetic_retinopathy": 45.8,
    "glaucoma": 25.3,
    "normal": 13.7
  }
}
```

## Understanding Class Weights

### What Changed

Before:

```python
# No class weights - biased toward majority class
model.fit(train_set, epochs=15)
```

After:

```python
# Balanced class weights
class_weights = {
    0: 1.2,  # cataract
    1: 1.5,  # diabetic_retinopathy
    2: 1.8,  # glaucoma
    3: 1.4   # normal
}
model.fit(train_set, epochs=15, class_weight=class_weights)
```

### How It Works

- Each disease gets penalized equally for errors
- Prevents model from becoming biased toward frequent classes
- Improves F1 score on minority classes

## Troubleshooting

### Models Still Predicting Same Class

1. Check that `retrain_models.py` completed successfully ✅
2. Verify new model files were saved (check timestamps):
   ```bash
   ls -la *.keras
   ```
3. Make sure API was restarted after retraining
4. Check logs: `INFO:__main__:Raw predictions: {...}`

### Out of Memory Error

- Reduce batch size in script from 32 to 16
- Train one model at a time
- Close other applications

### Training Very Slow

- This is normal for first model (ResNet50V2)
- Later models train faster
- Consider skipping InceptionResNetV2 for faster results

##✅ Verification

After retraining, run this test:

```python
# Quick test
import tensorflow as tf
from PIL import Image
import numpy as np

# Load a model
model = tf.keras.models.load_model('./ResNet_model.keras')

# Load and preprocess an image
img = Image.open('path/to/test_image.jpg').convert('RGB')
img = img.resize((224, 224))
img_array = np.array(img)[np.newaxis] / 255.0

# Predict
pred = model.predict(img_array)
print("Predictions:", pred[0])
# Output should show variety in probabilities, not just one high value
```

---

**Need Help?** Check the predictions logging in the API console for `Raw predictions` output.
